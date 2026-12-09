"""CIFAR-10 frozen-feature transfer learning with sequential model queries.

Quick mode uses reduced data. It is not the full proposed study.
Cached outputs train the controller. Live inference queries only selected models.
"""
from pathlib import Path
import argparse
import json
import platform
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models
import importlib.util

_spec = importlib.util.spec_from_file_location('_cifar_policy_core', Path(__file__).with_name('experiment.py'))
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

NAMES = ['MobileNetV3-Small', 'ResNet18', 'EfficientNet-B0']
core.N = 3


def make_splits(train_y, test_y, quick, seed=42):
    base, rest = train_test_split(np.arange(len(train_y)), test_size=10000, random_state=seed, stratify=train_y)
    controller, validation = train_test_split(rest, test_size=5000, random_state=seed+1, stratify=train_y[rest])
    splits = dict(base=base, controller=controller, validation=validation, test=np.arange(len(test_y)))
    if quick:
        for key, size in dict(base=2000, controller=800, validation=400, test=800).items():
            ix = splits[key]
            labels = test_y if key == 'test' else train_y
            splits[key], _ = train_test_split(ix, train_size=size, random_state=seed+2, stratify=labels[ix])
    joined = np.concatenate([splits[k] for k in ['base', 'controller', 'validation']])
    assert len(joined) == len(np.unique(joined))
    return splits


class Images(Dataset):
    def __init__(self, data, ids, transform):
        self.data, self.ids, self.transform = data, ids, transform
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        image, label = self.data[int(self.ids[i])]
        return self.transform(image), label


def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize()


def build_models(device):
    specs = [(models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
             (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
             (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1)]
    result = []
    for name, (builder, weights) in zip(NAMES, specs):
        net = builder(weights=weights)
        if name == 'ResNet18': net.fc = nn.Identity()
        else: net.classifier = nn.Identity()
        net.requires_grad_(False).eval().to(device)
        result.append(dict(name=name, net=net, transform=weights.transforms(), weights=str(weights)))
    return result


@torch.inference_mode()
def features(model, data, ids, device, batch_size):
    loader = DataLoader(Images(data, ids, model['transform']), batch_size=batch_size,
                        shuffle=False, num_workers=2, pin_memory=device.type == 'cuda')
    return torch.cat([model['net'](x.to(device)).cpu() for x, _ in loader])


def fit_head(x, y, device, seed, epochs):
    torch.manual_seed(seed)
    x = x.to(device).clone()
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    head = nn.Linear(x.shape[1], 10).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.02, weight_decay=.01)
    for _ in range(epochs):
        for ix in torch.randperm(len(x), device=device).split(512):
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(head(x[ix]), labels[ix]).backward()
            optimizer.step()
    return head.eval()


def fit_policy(prob, labels, lam, seed, costs, steps):
    rng = np.random.default_rng(seed)
    policy = core.Policy(seed)
    baseline = -1.
    for _ in range(steps):
        ix = rng.integers(0, len(labels), 128)
        p, mask, traces, _ = core.rollout(policy, prob[ix], rng, sample=True)
        reward = np.log(np.clip(p[np.arange(len(ix)), labels[ix]], 1e-8, 1)) - lam*(mask@costs)/costs.sum()
        advantage = reward-baseline
        baseline = .95*baseline+.05*reward.mean()
        grads = [np.zeros_like(w) for w in policy.w]
        for ids, x, h, q, actions in traces:
            delta = -q.copy(); delta[np.arange(len(ids)), actions] += 1
            delta *= advantage[ids, None]
            delta += .005*(-q*(np.log(np.clip(q, 1e-12, 1))+core.entropy(q)[:, None]))
            delta /= len(ix)
            grads[2] += h.T@delta; grads[3] += delta.sum(0)
            dh = (delta@policy.w[2].T)*(1-h*h)
            grads[0] += x.T@dh; grads[1] += dh.sum(0)
        policy.update(grads)
    return policy


def confidence(prob, threshold):
    mask = np.zeros(prob.shape[:2]); mask[:, 0] = 1
    output = prob[:, 0].copy()
    for model in range(1, core.N):
        mask[output.max(1) < threshold, model] = 1
        output = (prob*mask[:, :, None]).sum(1)/mask.sum(1)[:, None]
    return output, mask


def metric(name, prob, y, mask, costs):
    row = core.metrics(name, prob, y, mask.sum(1))
    row['estimated_model_ms'] = float(np.mean(mask@costs))
    row['cost_fraction'] = row['estimated_model_ms']/float(costs.sum())
    return row


@torch.inference_mode()
def model_prediction(model, image, device):
    x = model['transform'](image).unsqueeze(0).to(device)
    return model['head'](model['net'](x)).softmax(1).cpu().numpy()[0]


def lazy_predict(bundle, policy, image, device):
    observed = np.zeros((1, core.N, 10)); mask = np.zeros((1, core.N))
    observed[0, 0] = model_prediction(bundle[0], image, device); mask[0, 0] = 1
    for _ in range(core.N-1):
        _, q = policy.forward(core.state(observed, mask), mask)
        action = int(q.argmax(1)[0])
        if action == 0: break
        assert not mask[0, action]
        observed[0, action] = model_prediction(bundle[action], image, device)
        mask[0, action] = 1
    return observed.sum(1)[0]/mask.sum(), mask[0]


def choose(rows, reference):
    eligible = [i for i, r in enumerate(rows) if r['accuracy'] >= reference-.01]
    if eligible: return min(eligible, key=lambda i: (rows[i]['cost_fraction'], rows[i]['nll']))
    return min(range(len(rows)), key=lambda i: (-rows[i]['accuracy'], rows[i]['cost_fraction']))


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('cifar_results'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    options = parser.parse_args(args)
    started = time.time()
    torch.set_num_threads(2)
    np.random.seed(options.seed); torch.manual_seed(options.seed)
    device = torch.device(options.device)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    options.output.mkdir(parents=True, exist_ok=True)
    train = datasets.CIFAR10(options.data, train=True, download=True)
    test = datasets.CIFAR10(options.data, train=False, download=True)
    train_y, test_y = np.asarray(train.targets), np.asarray(test.targets)
    splits = make_splits(train_y, test_y, options.quick, options.seed)
    np.savez(options.output/'split_indices.npz', **splits)
    labels = {k: (test_y if k == 'test' else train_y)[ix] for k, ix in splits.items()}
    bundle = build_models(device)
    probabilities = {k: [] for k in splits if k != 'base'}
    costs = []
    for j, model in enumerate(bundle):
        before = time.time()
        print('Extracting frozen features:', model['name'], flush=True)
        base_features = features(model, train, splits['base'], device, options.batch_size)
        model['head'] = fit_head(base_features, labels['base'], device, options.seed+j, 35 if options.quick else 80)
        torch.save(model['head'].cpu().state_dict(), options.output/('head_'+str(j)+'.pt'))
        model['head'].to(device)
        for key in probabilities:
            feat = features(model, test if key == 'test' else train, splits[key], device, options.batch_size)
            with torch.inference_mode():
                probabilities[key].append(model['head'](feat.to(device)).softmax(1).cpu().numpy())
        image = train[int(splits['base'][0])][0]
        for _ in range(3): model_prediction(model, image, device)
        measurements = []
        for _ in range(10):
            sync(device); t = time.perf_counter(); model_prediction(model, image, device); sync(device)
            measurements.append(1000*(time.perf_counter()-t))
        costs.append(float(np.median(measurements)))
        print('Completed', model['name'], 'seconds', round(time.time()-before, 2), flush=True)
    costs = np.asarray(costs)
    probabilities = {k: np.stack(v, axis=1).astype(float) for k, v in probabilities.items()}
    cp, vp, tp = [probabilities[k] for k in ['controller', 'validation', 'test']]
    vy, ty = labels['validation'], labels['test']
    reference = float(np.mean(vp.mean(1).argmax(1) == vy))
    candidates, policies = [], []
    for lam in [0., .1, .3]:
        for seed in ([7] if options.quick else [7, 19, 31]):
            policy = fit_policy(cp, labels['controller'], lam, seed, costs, 400 if options.quick else 1500)
            pred, mask, _, _ = core.rollout(policy, vp)
            row = metric('RL', pred, vy, mask, costs); row.update({'lambda': lam, 'seed': seed})
            candidates.append(row); policies.append(policy)
    selected = choose(candidates, reference); policy = policies[selected]
    np.savez(options.output/'policy_weights.npz', **{f'w{i}': w for i, w in enumerate(policy.w)})
    threshold_rows = []
    for threshold in np.linspace(.5, .99, 30):
        pred, mask = confidence(vp, threshold)
        row = metric('Confidence', pred, vy, mask, costs); row['threshold'] = float(threshold)
        threshold_rows.append(row)
    threshold = threshold_rows[choose(threshold_rows, reference)]['threshold']
    validation_single = [float(np.mean(vp[:, j].argmax(1) == vy)) for j in range(core.N)]
    best_single = max(range(core.N), key=lambda j: (validation_single[j], -costs[j]))
    rows = []
    for j, name in enumerate(NAMES):
        mask = np.zeros(tp.shape[:2]); mask[:, j] = 1
        rows.append(metric(name, tp[:, j], ty, mask, costs))
    rows.append(metric('Uniform ensemble', tp.mean(1), ty, np.ones(tp.shape[:2]), costs))
    rp, rm, _, orders = core.rollout(policy, tp)
    hp, hm = confidence(tp, threshold)
    rows += [metric('RL controller', rp, ty, rm, costs), metric('Confidence rule', hp, ty, hm, costs)]
    latency = {'RL controller': [], 'Uniform ensemble': [], 'Validation-selected single': []}
    for i in range(min(16, len(ty))):
        image = test[int(splits['test'][i])][0]
        sync(device); t = time.perf_counter(); actual, mask = lazy_predict(bundle, policy, image, device); sync(device)
        latency['RL controller'].append((time.perf_counter()-t)*1000)
        assert np.allclose(actual, rp[i], atol=2e-5), 'Lazy and batched predictions differ'
        assert np.array_equal(mask, rm[i])
        sync(device); t = time.perf_counter()
        np.mean([model_prediction(m, image, device) for m in bundle], axis=0); sync(device)
        latency['Uniform ensemble'].append((time.perf_counter()-t)*1000)
        sync(device); t = time.perf_counter(); model_prediction(bundle[best_single], image, device); sync(device)
        latency['Validation-selected single'].append((time.perf_counter()-t)*1000)
    timing = {k: dict(median_ms=float(np.median(v)), p95_ms=float(np.quantile(v, .95)), n=len(v)) for k, v in latency.items()}
    pd.DataFrame(rows).to_csv(options.output/'test_metrics.csv', index=False)
    pd.DataFrame(candidates).to_csv(options.output/'validation_candidates.csv', index=False)
    pd.DataFrame(dict(test_index=splits['test'], label=ty, rl_prediction=rp.argmax(1),
                      full_prediction=tp.mean(1).argmax(1), calls=rm.sum(1),
                      models=[';'.join(NAMES[j] for j in o) for o in orders])).to_csv(options.output/'test_predictions.csv', index=False)
    np.savez_compressed(options.output/'test_probabilities.npz', probabilities=tp, labels=ty, rl=rp, mask=rm)
    summary = dict(dataset='CIFAR-10', mode='quick reduced-data pilot' if options.quick else 'full data study',
                   training='ImageNet backbones frozen; linear 10-class heads trained only on base split',
                   splits={k: len(v) for k, v in splits.items()}, seed=options.seed,
                   models=[dict(name=m['name'], weights=m['weights'], transform=str(m['transform'])) for m in bundle],
                   cost_model='Per-model median single-image wall time including transform, host/device transfer, backbone and head; fixed during policy training',
                   model_cost_ms=costs.tolist(), controller_reward='log p(true label) - lambda * queried model cost / full model cost',
                   first_model=NAMES[0], selected_policy=candidates[selected], confidence_threshold=threshold,
                   selection='Validation accuracy within 1 percentage point of full ensemble, then minimum estimated cost, then NLL; otherwise highest validation accuracy',
                   validation_selected_single=NAMES[best_single], test=rows, live_timing=timing,
                   timing_limits='16 images, one ordered pass, no confidence interval; cost proxy excludes controller overhead; live timing includes controller overhead',
                   device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                   torch=torch.__version__, platform=platform.platform(), seconds=time.time()-started,
                   checks=['Training splits disjoint', 'Official test split stays separate', 'Live lazy predictions match cached simulator on 16 test images'],
                   limitations=['One data split; quick mode uses one controller seed', 'Frozen-feature transfer learning, not backbone fine-tuning', 'No claim of a superior accuracy-cost frontier', 'Costs depend on this hardware'])
    (options.output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1): main()
