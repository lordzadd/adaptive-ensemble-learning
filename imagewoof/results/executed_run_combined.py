"""Combine the supplied dense Imagewoof UQ gate with adaptive expert queries.

The saved notebook is the source for the dense baseline. Selection uses validation
only. The historical test and a new confirmation sample are scored afterward.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
import time
import numpy as np
import torch
from torchvision import datasets

HERE = Path(__file__).resolve().parent


def configure_precision():
    torch.backends.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.set_num_threads(4)


def function_source(cell):
    tree = ast.parse(cell)
    keep = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))]
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


def prepare_reference(output):
    notebook = json.loads((HERE/'source_notebook.ipynb').read_text())
    cells = [''.join(c.get('source', [])) for c in notebook['cells']]
    ns = {'__name__': 'supplied_uq_reference', 'os': os}
    setup = cells[2]
    setup = setup.replace("ROOT = Path('/content/rl_ensemble_demo_v2') if Path('/content').exists() else Path('./rl_ensemble_demo_v2')",
                          "ROOT = Path(os.environ.get('COMBINED_CACHE_ROOT', '/cache/imagewoof_ieee_v1'))")
    exec(compile(setup, 'source_notebook:cell2', 'exec'), ns)
    configure_precision()
    ns['INFERENCE_BATCH_SIZE'] = 256
    exec(compile(cells[4], 'source_notebook:cell4', 'exec'), ns)
    # Keep all original splits. Draw new images only from their complements.
    def remaining_stratified(dataset, excluded, per_class, seed):
        rng = np.random.default_rng(seed)
        targets = np.asarray(dataset.targets)
        remaining = np.array([i for i in range(len(dataset)) if i not in set(excluded)])
        chosen = []
        for cls in range(10):
            ids = remaining[targets[remaining] == cls].copy()
            assert len(ids) >= per_class, (cls, len(ids), per_class)
            rng.shuffle(ids)
            chosen.extend(ids[:per_class].tolist())
        rng.shuffle(chosen)
        return chosen
    controller = remaining_stratified(ns['raw_train'], ns['indices_train']+ns['indices_valid'], 100, 4201)
    confirm = remaining_stratified(ns['raw_test'], ns['indices_test']+ns['indices_temp']+ns['indices_conformal'], 60, 4202)
    ns['SPLITS']['controller'] = ('train', controller)
    ns['SPLITS']['confirm'] = ('val', confirm)
    for split, (folder, indices) in ns['SPLITS'].items():
        ns['LABELS'][split] = torch.tensor([ns['RAW_BY_FOLDER'][folder].targets[i] for i in indices], dtype=torch.long)
    split_paths = {}
    seen = set()
    for split, (folder, indices) in ns['SPLITS'].items():
        paths = [str(Path(ns['RAW_BY_FOLDER'][folder].samples[i][0]).relative_to(ns['DATA_ROOT'])) for i in indices]
        assert seen.isdisjoint(paths), split
        seen.update(paths)
        split_paths[split] = paths
    (output/'split_paths.json').write_text(json.dumps(split_paths, indent=2))
    np.savez_compressed(output/'split_indices.npz', **{k:np.asarray(v[1]) for k,v in ns['SPLITS'].items()})
    print('Seven disjoint image splits:', {k:len(v) for k,v in split_paths.items()}, flush=True)
    extraction = cells[6].replace('num_workers=2', 'num_workers=4')
    exec(compile(extraction, 'source_notebook:cell6', 'exec'), ns)
    exec(compile(cells[8], 'source_notebook:cell8', 'exec'), ns)
    # Exact dense gates and seeds from the supplied notebook. All train on CPU.
    exec(compile(cells[10], 'source_notebook:cell10', 'exec'), ns)
    exec(compile(function_source(cells[12]), 'source_notebook:cell12-definitions', 'exec'), ns)
    exec(compile(function_source(cells[21]), 'source_notebook:cell21-definitions', 'exec'), ns)
    for name, gate in ns['GATES'].items():
        safe = name.lower().replace(' ', '_').replace('+', 'plus')
        torch.save(gate.state_dict(), output/(safe+'.pt'))
    ns['HISTORY'].to_csv(output/'dense_training_history.csv', index=False)
    return ns


def build_live_models(ns):
    models = []
    for name, (constructor, weights) in ns['MODEL_CONFIGS'].items():
        categories = {name.casefold():i for i,name in enumerate(weights.meta['categories'])}
        ids = torch.tensor([categories[name.casefold()] for name in ns['CLASS_NAMES']], device='cuda')
        model = constructor(weights=weights).eval().requires_grad_(False).cuda()
        models.append({'name':name, 'model':model, 'transform':weights.transforms(), 'ids':ids})
    return models


@torch.inference_mode()
def predict_expert(model, image):
    x = model['transform'](image).unsqueeze(0).cuda()
    p = model['model'](x).index_select(1, model['ids']).softmax(1).cpu().numpy()[0].astype(np.float64)
    return p/p.sum()


def model_measurements(ns, bundle, output):
    from PIL import Image
    training = ns['raw_train']
    ids = ns['indices_train'][:32]
    images = [Image.open(training.samples[i][0]).convert('RGB') for i in ids]
    for model in bundle:
        for _ in range(5): predict_expert(model, images[0])
    rng = np.random.default_rng(4301)
    observations = [[] for _ in bundle]
    # Interleave models and repeat, using training images only.
    for repeat in range(3):
        for image in images:
            for j in rng.permutation(3):
                torch.cuda.synchronize(); start = time.perf_counter()
                predict_expert(bundle[j], image)
                torch.cuda.synchronize()
                observations[j].append(1000*(time.perf_counter()-start))
    flops = []
    for model in bundle:
        x = model['transform'](images[0]).unsqueeze(0).cuda()
        with torch.inference_mode(), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True, with_flops=True) as prof:
            model['model'](x)
        flops.append(int(sum(event.flops for event in prof.key_averages())))
    costs = np.array([np.median(v) for v in observations])
    evidence = {'model_names':ns['MODEL_NAMES'], 'cost_median_ms':costs.tolist(),
                'cost_observations_ms':observations, 'counted_conv_linear_flops':flops,
                'scope':'Cost includes transform, transfer, CNN and probability output. Fixed model cost excludes gate/controller.',
                'flops_scope':'PyTorch profiler formula estimates for supported convolution/matrix operations, not all operations or energy.',
                'timing_images':32, 'timing_repeats':3, 'model_order':'randomized per image/repeat',
                'hardware':torch.cuda.get_device_name(0)}
    (output/'model_costs.json').write_text(json.dumps(evidence, indent=2))
    print('Fixed model costs (ms):', costs.tolist(), 'counted FLOPs:', flops, flush=True)
    return costs, np.array(flops, dtype=float)


def reference_predictions(ns, split):
    p = ns['PROBS'][split]
    results = {name:p[:,j] for j,name in enumerate(ns['MODEL_NAMES'])}
    results['Uniform average'] = p.mean(1)
    results['Inverse-entropy heuristic'] = ns['mixture'](p, ns['inverse_entropy_weights'](p))
    for name, gate in ns['GATES'].items():
        features = ns['FEATURES_PROB'] if name == 'Probability-only CE' else ns['FEATURES_UQ']
        with torch.inference_mode(): results[name] = ns['mixture'](p, gate(features[split]))
    return results


def evaluate_reference(ns, output):
    rows = {}
    for split in ['valid', 'test', 'confirm']:
        predictions = reference_predictions(ns, split)
        rows[split] = [{'method':name, **ns['metrics'](p, ns['LABELS'][split])} for name,p in predictions.items()]
        np.savez_compressed(output/f'dense_predictions_{split}.npz', labels=ns['LABELS'][split].numpy(),
                            **{name:p.numpy() for name,p in predictions.items()})
    (output/'dense_reference_results.json').write_text(json.dumps(rows, indent=2))
    return rows


def live_check(ns, bundle, runtime, probabilities, output):
    from PIL import Image
    methods = ['Adaptive RL', 'Confidence cascade', 'Dense UQ gate', 'Single EfficientNetB0']
    folder, ids = ns['SPLITS']['confirm']
    raw = ns['RAW_BY_FOLDER'][folder]
    images = [Image.open(raw.samples[index][0]).convert('RGB') for index in ids[:128]]
    records = []
    max_error = {name:0.0 for name in methods}
    # Validate actual model calls and the cached simulator before measuring time.
    for i, image in enumerate(images):
        for method in methods:
            calls = []
            def callback(j):
                assert j not in calls
                calls.append(j)
                return predict_expert(bundle[j], image)
            actual, mask, order = runtime.predict(method, callback)
            expected, expected_mask, expected_order = runtime.predict_cached(method, probabilities['confirm'][i])
            np.testing.assert_allclose(actual, expected, atol=2e-5)
            np.testing.assert_array_equal(mask, expected_mask)
            assert list(order) == list(expected_order) == calls
            max_error[method] = max(max_error[method], float(np.max(np.abs(actual-expected))))
    print('Live/cache predictions and actual queried experts match on 128 new images.', flush=True)
    rng = np.random.default_rng(4401)
    for _ in range(4):
        for method in methods: runtime.predict(method, lambda j:predict_expert(bundle[j], images[0]))
    for repeat in range(3):
        for i, image in enumerate(images):
            for method in rng.permutation(methods):
                torch.cuda.synchronize(); start = time.perf_counter()
                _, mask, _ = runtime.predict(method, lambda j:predict_expert(bundle[j], image))
                torch.cuda.synchronize()
                records.append({'method':str(method), 'repeat':repeat, 'image':i,
                                'ms':1000*(time.perf_counter()-start), 'calls':int(np.sum(mask))})
    import pandas as pd
    pd.DataFrame(records).to_csv(output/'live_timing_samples.csv', index=False)
    result = {'n_images':128, 'repeats':3, 'method_order':'randomized per image/repeat',
              'max_probability_error':max_error, 'query_masks_match':True,
              'controller_and_gate_overhead_included':True,
              'methods':{name:{'median_ms':float(np.median([r['ms'] for r in records if r['method']==name])),
                              'p95_ms':float(np.percentile([r['ms'] for r in records if r['method']==name],95)),
                              'mean_ms':float(np.mean([r['ms'] for r in records if r['method']==name]))} for name in methods}}
    (output/'live_timing.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); output=args.output; output.mkdir(parents=True, exist_ok=True)
    start = time.time(); assert torch.cuda.is_available(); configure_precision()
    ns = prepare_reference(output)
    probabilities = {k:v.numpy().astype(np.float64) for k,v in ns['PROBS'].items()}
    for p in probabilities.values(): p /= p.sum(-1, keepdims=True)
    labels = {k:v.numpy() for k,v in ns['LABELS'].items()}
    for split in probabilities: np.savez_compressed(output/f'expert_cache_{split}.npz', probabilities=probabilities[split], labels=labels[split])
    bundle = build_live_models(ns)
    costs, flops = model_measurements(ns, bundle, output)
    from adaptive_policy import run_adaptive, load_runtime
    adaptive = run_adaptive(probabilities, labels, costs, ns['MODEL_NAMES'], ns['GATES']['UQ-features + CE'], output, model_flops=flops)
    # Only now score the untouched confirmation sample and the historical dense results.
    reference = evaluate_reference(ns, output)
    runtime = load_runtime(output, ns['GATES']['UQ-features + CE'])
    live = live_check(ns, bundle, runtime, probabilities, output)
    summary = {'dataset':'Imagewoof2-160', 'model_names':ns['MODEL_NAMES'],
               'splits':{k:len(v) for k,v in labels.items()}, 'model_cost_ms':costs.tolist(),
               'model_counted_flops':flops.tolist(), 'dense_reference':reference, 'adaptive':adaptive,
               'live_timing':live, 'experiment_seconds':time.time()-start,
               'scope':'Frozen ImageNet logits; gates and sequential controller retrained. Historical test reused; confirmation sample newly reserved.',
               'source_notebook_sha256':hashlib.sha256((HERE/'source_notebook.ipynb').read_bytes()).hexdigest()}
    (output/'combined_summary.json').write_text(json.dumps(summary, indent=2))
    print('Combined study complete:', output, 'seconds', round(time.time()-start,2), flush=True)


if __name__ == '__main__': main()
