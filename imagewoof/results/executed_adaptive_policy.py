"""Observed-only aggregation and sequential selection for Imagewoof.

The original dense gate remains the full-query predictor. A separately trained
masked gate combines two queried experts. No unqueried output reaches a state,
an aggregation weight, or a live decision. Validation fixes every selection
before either historical or fresh test labels are evaluated.
"""
from __future__ import annotations

from pathlib import Path
import copy
import csv
import itertools
import json
import math
import time

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

N, C, EPS = 3, 10, 1e-10
MASKS = np.asarray([[bool(code & (1 << j)) for j in range(N)]
                    for code in range(8)], dtype=float)
SELECTION_RULE = {
    'target_cost_fraction': 0.63,
    'accuracy_tolerance': 0.01,
    'reference': 'Dense UQ gate validation accuracy',
    'eligible_order': 'highest accuracy, then lowest NLL, then lowest cost',
    'fallback': 'within accuracy floor: lowest cost then highest accuracy then NLL; '
                'otherwise highest accuracy then lowest NLL then lowest cost',
    'selection_split': 'valid',
}
RL_SETTINGS = {'lambdas': [0.0, 0.03, 0.10, 0.30], 'seeds': [7, 19, 31],
               'initial_experts': [0, 1, 2], 'steps': 1500, 'batch_size': 128,
               'hidden': 32, 'learning_rate': 0.002, 'entropy_bonus': 0.005}
CONFIDENCE_THRESHOLDS = [0.0] + np.linspace(0.35, 0.99, 21).tolist() + [1.01]


def normalize(p):
    p = np.asarray(p, dtype=float)
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError('Observed probabilities must be finite and nonnegative')
    total = p.sum(-1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError('Observed probability rows must have positive mass')
    return p / total


def entropy(p):
    return -(p * np.log(np.clip(p, EPS, None))).sum(-1)


def observed_features(probabilities, mask, include_mask=True):
    """Return 42 UQ features, optionally followed by the three query flags."""
    p = np.asarray(probabilities, dtype=float)
    mask = np.asarray(mask, dtype=float)
    if p.shape != (len(mask), N, C) or mask.shape != (len(p), N):
        raise ValueError('Expected [batch,3,10] probabilities and [batch,3] masks')
    if np.any((mask != 0) & (mask != 1)) or np.any(mask.sum(1) < 1):
        raise ValueError('Each mask must contain at least one queried expert')
    # np.where, rather than multiplication, also hides nonfinite absent entries.
    p = np.where(mask[:, :, None].astype(bool), p, 0.0)
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError('A queried probability is invalid')
    totals = p.sum(-1, keepdims=True)
    if np.any((totals[:, :, 0] <= 0) & mask.astype(bool)):
        raise ValueError('A queried probability has no mass')
    p = p / np.maximum(totals, EPS)
    h = entropy(p) / np.log(C)
    confidence = p.max(-1)
    top2 = np.sort(p, axis=-1)[:, :, -2:]
    margin = top2[:, :, 1] - top2[:, :, 0]
    disagreement = np.zeros_like(mask)
    for j in range(N):
        for k in range(N):
            if j == k:
                continue
            mid = (p[:, j] + p[:, k]) / 2
            js = (entropy(mid) - (entropy(p[:, j]) + entropy(p[:, k])) / 2) / np.log(2)
            disagreement[:, j] += js * mask[:, j] * mask[:, k]
    disagreement /= np.maximum(mask.sum(1, keepdims=True) - 1, 1)
    parts = [p.reshape(len(p), N*C), h, disagreement, confidence, margin]
    if include_mask:
        parts.append(mask)
    return np.concatenate(parts, axis=1)


def softmax(x):
    ex = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return ex / ex.sum(-1, keepdims=True)


class NumpyGate:
    """Frozen inference copy of the notebook's three linear layers."""
    def __init__(self, weights):
        self.weights = [np.asarray(w, dtype=float) for w in weights]

    @classmethod
    def from_torch(cls, module):
        parameters = module.state_dict()
        weights = []
        for index in (0, 2, 4):
            weights.extend([parameters[f'net.{index}.weight'].detach().cpu().numpy().T,
                            parameters[f'net.{index}.bias'].detach().cpu().numpy()])
        return cls(weights)

    def logits(self, features):
        w = self.weights
        hidden = np.maximum(0, features @ w[0] + w[1])
        hidden = np.maximum(0, hidden @ w[2] + w[3])
        return hidden @ w[4] + w[5]

    def __call__(self, features):
        return softmax(self.logits(features))


class Aggregator:
    def __init__(self, dense_gate, masked_gate):
        self.dense = dense_gate
        self.masked = masked_gate

    def predict(self, probabilities, mask):
        features = observed_features(probabilities, mask, include_mask=True)
        observed = features[:, :N*C].reshape(-1, N, C)
        count = mask.sum(1)
        output = observed.sum(1)
        pair = count == 2
        if pair.any():
            logits = self.masked.logits(features[pair])
            logits[np.asarray(mask[pair], bool) == 0] = -np.inf
            weights = softmax(logits)
            output[pair] = (observed[pair] * weights[:, :, None]).sum(1)
        full = count == N
        if full.any():
            weights = self.dense(features[full, :42])
            output[full] = (observed[full] * weights[:, :, None]).sum(1)
        return normalize(output)


def train_masked_gate(probabilities, labels, dense, output_dir):
    """Random nonempty masks; full and single masks use fixed predictors."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(2026)
    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(45, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
        def forward(self, x):
            return self.net(x)

    gate = Gate().cpu()
    optimizer = torch.optim.Adam(gate.parameters(), lr=0.002, weight_decay=1e-4)
    dataset = {}
    for split in ('train', 'valid'):
        p = np.asarray(probabilities[split], float)
        feature = np.stack([observed_features(p, np.tile(MASKS[code], (len(p), 1)))
                            for code in range(1, 8)], axis=1)
        dense_prob = (p * dense(feature[:, 6, :42])[:, :, None]).sum(1)
        dataset[split] = (torch.tensor(feature, dtype=torch.float32),
                          torch.tensor(p, dtype=torch.float32),
                          torch.tensor(labels[split], dtype=torch.long),
                          torch.tensor(dense_prob, dtype=torch.float32))
    masks = torch.tensor(MASKS, dtype=torch.float32)

    def prediction(feature, p, code, full):
        m = masks[code]
        logits = gate(feature).masked_fill(m == 0, -1e9)
        weights = logits.softmax(-1)
        pred = (p * weights[:, :, None]).sum(1)
        return torch.where((code == 7)[:, None], full, pred)

    best, best_state, best_epoch, stale = float('inf'), None, 0, 0
    history = []
    ftr, ptr, ytr, dtr = dataset['train']
    fv, pv, yv, dv = dataset['valid']
    for epoch in range(1, 151):
        gate.train()
        train_losses = []
        for ids in torch.randperm(len(ytr)).split(128):
            codes = torch.randint(1, 8, (len(ids),))
            pred = prediction(ftr[ids, codes-1], ptr[ids], codes, dtr[ids])
            loss = F.nll_loss(pred.clamp_min(EPS).log(), ytr[ids])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            train_losses.append(float(loss.detach()))
        gate.eval()
        with torch.no_grad():
            losses = []
            for code in range(1, 8):
                codes = torch.full((len(yv),), code)
                pred = prediction(fv[:, code-1], pv, codes, dv)
                losses.append(float(F.nll_loss(pred.clamp_min(EPS).log(), yv)))
            valid_loss = float(np.mean(losses))
        history.append({'epoch': epoch, 'train_nll': float(np.mean(train_losses)),
                        'validation_mean_subset_nll': valid_loss})
        if valid_loss < best - 1e-6:
            best, best_epoch, stale = valid_loss, epoch, 0
            best_state = copy.deepcopy(gate.state_dict())
        else:
            stale += 1
            if stale >= 20:
                break
    gate.load_state_dict(best_state); gate.eval()
    torch.save(best_state, Path(output_dir)/'masked_gate.pt')
    configuration = {'seed': 2026, 'max_epochs': 150, 'patience': 20,
                     'batch_size': 128, 'learning_rate': 0.002, 'weight_decay': 1e-4,
                     'feature_dim': 45, 'hidden_layers': [64, 64],
                     'training_mask_sampling': 'uniform over seven nonempty masks',
                     'validation': 'mean CE over all seven subsets',
                     'single_mask': 'exact queried expert', 'full_mask': 'frozen original dense UQ gate',
                     'best_epoch': best_epoch, 'best_validation_nll': best,
                     'history': history}
    return NumpyGate.from_torch(gate), configuration


def policy_state(probabilities, mask, aggregate, costs):
    features = observed_features(probabilities, mask)
    cost = np.asarray(costs, float) / np.sum(costs)
    return np.concatenate([features, aggregate, entropy(aggregate)[:, None]/np.log(C),
                           (mask @ cost)[:, None], np.tile(cost, (len(mask), 1)),
                           mask.sum(1, keepdims=True)/N], axis=1)


class SubsetCache:
    """All simulator states are cached; a rollout reveals only its visited state."""
    def __init__(self, probabilities, aggregator, costs):
        self.probabilities = normalize(probabilities)
        self.outputs = np.zeros((len(probabilities), 8, C))
        states = []
        for code in range(1, 8):
            mask = np.tile(MASKS[code], (len(probabilities), 1))
            output = aggregator.predict(probabilities, mask)
            self.outputs[:, code] = output
            states.append(policy_state(probabilities, mask, output, costs))
        self.states = np.zeros((len(probabilities), 8, states[0].shape[-1]))
        self.states[:, 1:] = np.stack(states, axis=1)
    def __len__(self):
        return len(self.probabilities)


class Policy:
    def __init__(self, dimension=61, seed=7, hidden=32):
        rng = np.random.default_rng(seed)
        self.w = [rng.normal(0, .12, (dimension, hidden)), np.zeros(hidden),
                  rng.normal(0, .06, (hidden, N+1)), np.zeros(N+1)]
        self.m = [np.zeros_like(w) for w in self.w]
        self.v = [np.zeros_like(w) for w in self.w]
        self.step = 0

    def forward(self, state, mask):
        hidden = np.tanh(state @ self.w[0] + self.w[1])
        logits = hidden @ self.w[2] + self.w[3]
        logits[:, 1:][mask.astype(bool)] = -1e9
        return hidden, softmax(logits)

    def update(self, gradients):
        self.step += 1
        norm = np.sqrt(sum((g*g).sum() for g in gradients))
        for i, grad in enumerate(gradients):
            grad *= min(1.0, 5.0/(norm+1e-12))
            self.m[i] = .9*self.m[i] + .1*grad
            self.v[i] = .999*self.v[i] + .001*grad*grad
            self.w[i] += RL_SETTINGS['learning_rate'] * (self.m[i]/(1-.9**self.step)) / (
                np.sqrt(self.v[i]/(1-.999**self.step)) + 1e-8)


def rollout(policy, cache, initial, indices=None, rng=None, sample=False, traces=False):
    indices = np.arange(len(cache)) if indices is None else np.asarray(indices)
    codes = np.full(len(indices), 1 << initial, dtype=int)
    active = np.ones(len(indices), dtype=bool)
    orders = [[int(initial)] for _ in indices]
    history = []
    for _ in range(N-1):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        state = cache.states[indices[ids], codes[ids]]
        hidden, probabilities = policy.forward(state, MASKS[codes[ids]])
        if sample:
            actions = np.minimum(N, (rng.random((len(ids), 1)) >
                                     np.cumsum(probabilities, axis=1)).sum(1))
        else:
            actions = probabilities.argmax(1)
        if traces:
            history.append((ids, state, hidden, probabilities, actions))
        stop = actions == 0
        active[ids[stop]] = False
        for row, action in zip(ids[~stop], actions[~stop]):
            model = int(action-1)
            if codes[row] & (1 << model):
                raise AssertionError('A policy tried to query a used expert')
            codes[row] |= 1 << model
            orders[row].append(model)
    output = cache.outputs[indices, codes]
    return output, MASKS[codes].copy(), orders, history


def confidence_rollout(cache, order, threshold):
    codes = np.full(len(cache), 1 << order[0], dtype=int)
    orders = [[int(order[0])] for _ in range(len(cache))]
    for next_model in order[1:]:
        output = cache.outputs[np.arange(len(cache)), codes]
        rows = np.flatnonzero(output.max(1) < threshold)
        codes[rows] |= 1 << next_model
        for row in rows:
            orders[row].append(int(next_model))
    return cache.outputs[np.arange(len(cache)), codes], MASKS[codes].copy(), orders


def fit_policy(cache, labels, costs, initial, lam, seed):
    rng = np.random.default_rng(seed)
    policy = Policy(cache.states.shape[-1], seed=seed, hidden=RL_SETTINGS['hidden'])
    baseline, history = -1.0, []
    normalized_cost = costs / costs.sum()
    for step in range(RL_SETTINGS['steps']):
        indices = rng.integers(0, len(labels), RL_SETTINGS['batch_size'])
        output, mask, _, traces = rollout(policy, cache, initial, indices, rng, True, True)
        reward = np.log(np.clip(output[np.arange(len(indices)), labels[indices]], 1e-8, 1))
        reward -= lam*(mask @ normalized_cost)
        advantage = reward - baseline
        baseline = .95*baseline + .05*reward.mean()
        gradients = [np.zeros_like(w) for w in policy.w]
        for rows, state, hidden, q, actions in traces:
            delta = -q.copy(); delta[np.arange(len(rows)), actions] += 1
            delta *= advantage[rows, None]
            delta += RL_SETTINGS['entropy_bonus'] * (-q*(np.log(np.clip(q, 1e-12, 1))
                                                         + entropy(q)[:, None]))
            delta /= len(indices)
            gradients[2] += hidden.T @ delta; gradients[3] += delta.sum(0)
            dh = (delta @ policy.w[2].T)*(1-hidden*hidden)
            gradients[0] += state.T @ dh; gradients[1] += dh.sum(0)
        policy.update(gradients)
        if step % 300 == 0 or step+1 == RL_SETTINGS['steps']:
            history.append({'step': step+1, 'mean_reward': float(reward.mean()),
                            'mean_calls': float(mask.sum(1).mean())})
    return policy, history


def metric(probabilities, labels, mask, costs, model_flops=None):
    p = normalize(probabilities); y = np.asarray(labels)
    pred = p.argmax(1); correct = pred == y; conf = p.max(1)
    nll = -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean()
    brier = np.mean(np.sum((p-np.eye(C)[y])**2, axis=1))
    calibration = 0.0
    edges = np.linspace(0, 1, 16)
    for k in range(15):
        use = ((conf >= edges[k]) if k == 0 else (conf > edges[k])) & (conf <= edges[k+1])
        if use.any():
            calibration += use.mean() * abs(conf[use].mean()-correct[use].mean())
    order = np.argsort(-conf, kind='stable')
    risk = np.cumsum(~correct[order]) / np.arange(1, len(y)+1)
    auroc = float(roc_auc_score(~correct, 1-conf)) if len(np.unique(correct)) == 2 else None
    calls = mask.sum(1)
    model_ms = mask @ costs
    result = {'count': int(len(y)), 'accuracy': float(correct.mean()),
              'correct_count': int(correct.sum()), 'nll': float(nll), 'brier': float(brier),
              'ece': float(calibration), 'ece_bins': 15, 'error_auroc': auroc,
              'aurc': float(risk.mean()), 'risk_at_80': float(risk[math.ceil(.8*len(y))-1]),
              'calls': float(calls.mean()), 'estimated_model_ms': float(model_ms.mean()),
              'cost_fraction': float(model_ms.mean()/costs.sum()),
              'model_cost_reduction': float(1-model_ms.mean()/costs.sum()),
              'call_counts': {str(k): int(np.sum(calls == k)) for k in range(1, 4)}}
    if model_flops is not None:
        values = mask @ model_flops
        result.update(counted_model_flops=float(values.mean()),
                      counted_flop_fraction=float(values.mean()/np.sum(model_flops)))
    return result


def choose_validation(rows, dense_accuracy):
    floor = dense_accuracy - SELECTION_RULE['accuracy_tolerance']
    feasible = [i for i,r in enumerate(rows) if r['accuracy'] >= floor
                and r['cost_fraction'] <= SELECTION_RULE['target_cost_fraction']]
    if feasible:
        selected = min(feasible, key=lambda i: (-rows[i]['accuracy'], rows[i]['nll'], rows[i]['cost_fraction']))
        mode = 'budget_and_accuracy_targets_met_on_validation'
    else:
        acceptable = [i for i,r in enumerate(rows) if r['accuracy'] >= floor]
        if acceptable:
            selected = min(acceptable, key=lambda i: (rows[i]['cost_fraction'], -rows[i]['accuracy'], rows[i]['nll']))
            mode = 'fallback_accuracy_floor_only_budget_not_met'
        else:
            selected = min(range(len(rows)), key=lambda i: (-rows[i]['accuracy'], rows[i]['nll'], rows[i]['cost_fraction']))
            mode = 'fallback_highest_accuracy_accuracy_floor_not_met'
    return selected, {'mode': mode, 'target_met_validation': bool(feasible),
                      'reference_accuracy': float(dense_accuracy), 'accuracy_floor': float(floor),
                      'eligible_candidates': len(feasible), 'selected': rows[selected]}


class Runtime:
    def __init__(self, aggregator, policy, choices, costs, model_names):
        self.aggregator, self.policy, self.choices = aggregator, policy, choices
        self.costs, self.model_names = np.asarray(costs, float), list(model_names)

    @property
    def methods(self):
        return ['Adaptive RL', 'Confidence cascade', 'Static subset',
                'Dense UQ gate', 'Uniform ensemble'] + ['Single '+n for n in self.model_names]

    def predict_cached(self, method, probabilities):
        single = not isinstance(probabilities, SubsetCache) and np.asarray(probabilities).ndim == 2
        if single:
            p, mask, orders = self.predict_cached(method, np.asarray(probabilities)[None, ...])
            return p[0], mask[0], orders[0]
        cache = probabilities if isinstance(probabilities, SubsetCache) else SubsetCache(probabilities, self.aggregator, self.costs)
        if method == 'Adaptive RL':
            output, mask, orders, _ = rollout(self.policy, cache, self.choices['rl']['initial'])
            return output, mask, orders
        if method == 'Confidence cascade':
            choice = self.choices['confidence']
            return confidence_rollout(cache, choice['order'], choice['threshold'])
        if method == 'Static subset':
            code = self.choices['static']['code']
        elif method in ('Dense UQ gate', 'Uniform ensemble'):
            code = 7
        elif method.startswith('Single ') and method[7:] in self.model_names:
            code = 1 << self.model_names.index(method[7:])
        else:
            raise KeyError(method)
        output = cache.probabilities.mean(1) if method == 'Uniform ensemble' else cache.outputs[:, code]
        mask = np.tile(MASKS[code], (len(cache), 1))
        order = np.flatnonzero(MASKS[code]).tolist()
        return output, mask, [order.copy() for _ in range(len(cache))]

    def predict(self, method, callback):
        """Execute callback(j) only for a requested model, once per image."""
        observed = np.zeros((1, N, C)); mask = np.zeros((1, N)); order = []
        def query(model):
            if mask[0, model]:
                raise AssertionError('Repeated live classifier query')
            observed[0, model] = normalize(np.asarray(callback(model)).reshape(1, C))[0]
            mask[0, model] = 1; order.append(int(model))
        if method == 'Adaptive RL':
            query(self.choices['rl']['initial'])
            for _ in range(N-1):
                aggregate = self.aggregator.predict(observed, mask)
                state = policy_state(observed, mask, aggregate, self.costs)
                _, q = self.policy.forward(state, mask)
                action = int(q.argmax(1)[0])
                if action == 0:
                    break
                query(action-1)
        elif method == 'Confidence cascade':
            choice = self.choices['confidence']; query(choice['order'][0])
            for model in choice['order'][1:]:
                if self.aggregator.predict(observed, mask).max() >= choice['threshold']:
                    break
                query(model)
        else:
            if method == 'Static subset':
                models = np.flatnonzero(MASKS[self.choices['static']['code']])
            elif method in ('Dense UQ gate', 'Uniform ensemble'):
                models = range(N)
            elif method.startswith('Single ') and method[7:] in self.model_names:
                models = [self.model_names.index(method[7:])]
            else:
                raise KeyError(method)
            for model in models:
                query(int(model))
        output = observed.mean(1) if method == 'Uniform ensemble' else self.aggregator.predict(observed, mask)
        return normalize(output)[0], mask[0].copy(), order


def load_runtime(output_dir, dense_gate=None):
    output_dir = Path(output_dir)
    stored = np.load(output_dir/'adaptive_runtime.npz')
    dense = NumpyGate([stored[f'dense_{i}'] for i in range(6)])
    masked = NumpyGate([stored[f'masked_{i}'] for i in range(6)])
    policy = Policy(stored['policy_0'].shape[0])
    policy.w = [stored[f'policy_{i}'].copy() for i in range(4)]
    meta = json.loads((output_dir/'selection.json').read_text())
    if dense_gate is not None:
        supplied = NumpyGate.from_torch(dense_gate)
        for actual,expected in zip(supplied.weights, dense.weights):
            np.testing.assert_allclose(actual, expected, atol=0, rtol=0)
    return Runtime(Aggregator(dense, masked), policy, meta['choices'], meta['model_cost_ms'], meta['model_names'])


def temperature_transform(p, temperature):
    return softmax(np.log(np.clip(p, EPS, 1)) / temperature)


def fit_temperature(p, labels):
    def objective(log_temperature):
        calibrated = temperature_transform(p, float(np.exp(log_temperature)))
        return -np.log(np.clip(calibrated[np.arange(len(labels)), labels], EPS, 1)).mean()
    result = minimize_scalar(objective, bounds=(np.log(.05), np.log(20)), method='bounded',
                             options={'xatol': 1e-8})
    if not result.success:
        raise RuntimeError('Temperature fitting did not converge')
    return float(np.exp(result.x))


def conformal_threshold(p, labels, alpha):
    scores = 1-p[np.arange(len(labels)), labels]
    rank = math.ceil((len(labels)+1)*(1-alpha))
    return float('inf') if rank > len(labels) else float(np.sort(scores)[rank-1])


def conformal_metric(p, labels, threshold):
    included = (1-p) <= threshold; size = included.sum(1)
    return {'coverage': float(included[np.arange(len(labels)), labels].mean()),
            'mean_set_size': float(size.mean()), 'singleton_rate': float((size == 1).mean()),
            'empty_rate': float((size == 0).mean())}


def paired_bootstrap(p, reference, labels, mask, costs, seed=20261208):
    rng = np.random.default_rng(seed)
    difference = (p.argmax(1) == labels).astype(float) - (reference.argmax(1) == labels)
    fractions = (mask @ costs)/np.sum(costs)
    accuracy, saving = [], []
    for _ in range(15):
        indices = rng.integers(0, len(labels), (200, len(labels)))
        accuracy.extend(difference[indices].mean(1)); saving.extend(1-fractions[indices].mean(1))
    return {'resamples': 3000, 'seed': seed, 'accuracy_difference': float(difference.mean()),
            'accuracy_difference_95ci': np.quantile(accuracy, [.025, .975]).tolist(),
            'model_cost_reduction': float(1-fractions.mean()),
            'model_cost_reduction_95ci': np.quantile(saving, [.025, .975]).tolist(),
            'boundary': 'Fixed trained models and test predictions; does not measure retraining variation.'}


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k,v in row.items()}
                         for row in rows)


def run_adaptive(probabilities, labels, costs, model_names, dense_gate, output_dir, model_flops=None):
    """Fit, validation-select, calibrate, then score two fixed test sets."""
    started = time.time(); output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    costs = np.asarray(costs, float)
    if costs.shape != (N,) or np.any(costs <= 0):
        raise ValueError('Each expert needs a positive measured cost')
    probabilities = {key: normalize(value) for key,value in probabilities.items()}
    labels = {key: np.asarray(value, dtype=int) for key,value in labels.items()}
    required = {'train', 'valid', 'controller', 'temp', 'conformal', 'test', 'confirm'}
    if not required.issubset(probabilities) or not required.issubset(labels):
        raise ValueError('Required disjoint split is missing')
    for split in required:
        if probabilities[split].shape != (len(labels[split]), N, C):
            raise ValueError('Invalid split shape: '+split)
    dense = NumpyGate.from_torch(dense_gate)
    masked, masked_config = train_masked_gate(probabilities, labels, dense, output_dir)
    aggregator = Aggregator(dense, masked)
    validation = SubsetCache(probabilities['valid'], aggregator, costs)
    controller = SubsetCache(probabilities['controller'], aggregator, costs)
    full_mask = np.ones((len(validation), N))
    reference = metric(validation.outputs[:, 7], labels['valid'], full_mask, costs, model_flops)
    candidates, policies, training = [], [], []
    for initial, lam, seed in itertools.product(RL_SETTINGS['initial_experts'], RL_SETTINGS['lambdas'], RL_SETTINGS['seeds']):
        policy, history = fit_policy(controller, labels['controller'], costs, initial, lam, seed)
        p, mask, _, _ = rollout(policy, validation, initial)
        row = metric(p, labels['valid'], mask, costs, model_flops)
        row.update(candidate=len(candidates), initial=initial, initial_model=model_names[initial],
                   cost_weight=lam, seed=seed)
        candidates.append(row); policies.append(policy); training.append(history)
        print('RL validation', initial, lam, seed, 'accuracy', round(row['accuracy'],4),
              'cost fraction', round(row['cost_fraction'],4), flush=True)
    best_rl, rl_selection = choose_validation(candidates, reference['accuracy'])
    policy = policies[best_rl]
    confidence_rows = []
    for order in itertools.permutations(range(N)):
        for threshold in CONFIDENCE_THRESHOLDS:
            p, mask, _ = confidence_rollout(validation, order, threshold)
            row = metric(p, labels['valid'], mask, costs, model_flops)
            row.update(order=list(order), threshold=float(threshold))
            confidence_rows.append(row)
    best_conf, conf_selection = choose_validation(confidence_rows, reference['accuracy'])
    static_rows = []
    for code in range(1, 8):
        mask = np.tile(MASKS[code], (len(validation), 1))
        row = metric(validation.outputs[:, code], labels['valid'], mask, costs, model_flops)
        row.update(code=code, models=np.flatnonzero(MASKS[code]).tolist())
        static_rows.append(row)
    best_static, static_selection = choose_validation(static_rows, reference['accuracy'])
    choices = {'rl': {'initial': candidates[best_rl]['initial'], 'candidate': best_rl,
                       'cost_weight': candidates[best_rl]['cost_weight'], 'seed': candidates[best_rl]['seed']},
               'confidence': {'order': confidence_rows[best_conf]['order'],
                              'threshold': confidence_rows[best_conf]['threshold']},
               'static': {'code': static_rows[best_static]['code']}}
    selection = {'selection_rule': SELECTION_RULE, 'choices': choices, 'model_names': list(model_names),
                 'model_cost_ms': costs.tolist(), 'model_flops': None if model_flops is None else np.asarray(model_flops).tolist(),
                 'rl': rl_selection, 'confidence': conf_selection, 'static': static_selection,
                 'dense_validation': reference, 'selected_before_test_scoring_epoch': time.time()}
    (output_dir/'selection.json').write_text(json.dumps(selection, indent=2))
    write_csv(output_dir/'rl_validation_candidates.csv', candidates)
    write_csv(output_dir/'confidence_validation_candidates.csv', confidence_rows)
    write_csv(output_dir/'static_validation_candidates.csv', static_rows)
    (output_dir/'masked_gate_training.json').write_text(json.dumps(masked_config, indent=2))
    (output_dir/'rl_training_histories.json').write_text(json.dumps(training, indent=2))
    np.savez_compressed(output_dir/'adaptive_runtime.npz',
                        **{f'dense_{i}':w for i,w in enumerate(dense.weights)},
                        **{f'masked_{i}':w for i,w in enumerate(masked.weights)},
                        **{f'policy_{i}':w for i,w in enumerate(policy.w)})
    print('Validation selection fixed:', json.dumps(choices), flush=True)
    runtime = Runtime(aggregator, policy, choices, costs, model_names)
    caches = {'valid': validation}
    # Test caches and labels enter only after the selection manifest is saved.
    for split in ('temp', 'conformal', 'test', 'confirm'):
        caches[split] = SubsetCache(probabilities[split], aggregator, costs)
    report = {'selection': selection, 'rl_configuration': RL_SETTINGS,
              'confidence_threshold_grid': CONFIDENCE_THRESHOLDS, 'masked_gate': masked_config,
              'model_names': list(model_names), 'model_cost_ms': costs.tolist(),
              'model_flops': selection['model_flops'], 'splits': {k:len(v) for k,v in labels.items()},
              'test': [], 'confirm': [], 'calibration': {},
              'metric_notes': {'cost': 'Sum of fixed per-model median elapsed times; excludes gate/controller overhead.',
                               'flops': 'Sum of supplied counted model FLOPs; excludes gate/controller work.',
                               'brier': 'Sum across classes, averaged across examples.',
                               'test': 'Historical test reused from the supplied notebook.',
                               'confirm': 'New held-out official validation images; no selection or calibration use.'}}
    saved = {split: {'labels':labels[split], 'expert_probabilities':probabilities[split]}
             for split in ('test', 'confirm')}
    for method_index, method in enumerate(runtime.methods):
        temp_p, _, _ = runtime.predict_cached(method, caches['temp'])
        conf_p, _, _ = runtime.predict_cached(method, caches['conformal'])
        temperature = fit_temperature(temp_p, labels['temp'])
        cal_conf = temperature_transform(conf_p, temperature)
        thresholds = {str(target): conformal_threshold(cal_conf, labels['conformal'], 1-target)
                      for target in (.90, .95)}
        report['calibration'][method] = {'temperature': temperature, 'thresholds': thresholds,
                                         'temperature_split': 'temp', 'conformal_split': 'conformal'}
        for split in ('test', 'confirm'):
            output, mask, orders = runtime.predict_cached(method, caches[split])
            row = metric(output, labels[split], mask, costs, model_flops)
            row['method'] = method
            row['paired_vs_dense'] = paired_bootstrap(output, caches[split].outputs[:, 7], labels[split], mask, costs)
            row['target_cost_met'] = bool(row['cost_fraction'] <= .63)
            dense_accuracy = float((caches[split].outputs[:, 7].argmax(1) == labels[split]).mean())
            row['within_one_point_dense_accuracy'] = bool(row['accuracy'] >= dense_accuracy-.01)
            row['joint_target_met'] = row['target_cost_met'] and row['within_one_point_dense_accuracy']
            calibrated = temperature_transform(output, temperature)
            row['calibrated'] = metric(calibrated, labels[split], mask, costs, model_flops)
            row['conformal'] = {target: conformal_metric(calibrated, labels[split], threshold)
                                for target,threshold in thresholds.items()}
            report[split].append(row)
            saved[split][f'p_{method_index}'] = output
            saved[split][f'mask_{method_index}'] = mask
            saved[split][f'calibrated_p_{method_index}'] = calibrated
            records = [{'index':i, 'label':int(labels[split][i]), 'prediction':int(output[i].argmax()),
                        'confidence':float(output[i].max()), 'query_order':orders[i],
                        'calls':int(mask[i].sum()), 'estimated_model_ms':float(mask[i]@costs)}
                       for i in range(len(output))]
            write_csv(output_dir/f'{split}_traces_{method_index}.csv', records)
    for split in ('test', 'confirm'):
        np.savez_compressed(output_dir/f'{split}_adaptive_predictions.npz', **saved[split])
        write_csv(output_dir/f'{split}_metrics.csv', report[split])
    report['method_indices'] = {method:i for i,method in enumerate(runtime.methods)}
    report['wall_seconds'] = time.time()-started
    (output_dir/'adaptive_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
