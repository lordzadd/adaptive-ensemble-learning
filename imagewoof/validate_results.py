"""Recompute delivered metrics and selections without a GPU or retraining."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from adaptive_policy import load_runtime, metric, choose_validation, conformal_metric, temperature_transform

ROOT = Path(__file__).resolve().parent


def candidates(path):
    rows = list(csv.DictReader(path.open()))
    for row in rows:
        for key in ('accuracy', 'nll', 'cost_fraction'):
            row[key] = float(row[key])
    return rows


def main():
    output = ROOT/'results'
    summary = json.loads((output/'combined_summary.json').read_text())
    manifest = json.loads((output/'execution_manifest.json').read_text())
    assert manifest['status'] == 'completed'
    for name, expected in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    paths = json.loads((output/'split_paths.json').read_text())
    flattened = [p for values in paths.values() for p in values]
    assert len(flattened) == len(set(flattened)), 'Images overlap between roles'
    assert {key:len(value) for key,value in paths.items()} == summary['splits']
    assert summary['splits']['test'] == 800 and summary['splits']['confirm'] == 600
    classes = sorted({Path(p).parts[1] for p in flattened})
    assert len(classes) == 10
    for split, records in paths.items():
        data = np.load(output/f'expert_cache_{split}.npz')
        assert data['probabilities'].shape == (len(records),3,10)
        np.testing.assert_allclose(data['probabilities'].sum(-1), 1, atol=1e-12)
        np.testing.assert_array_equal(data['labels'], [classes.index(Path(p).parts[1]) for p in records])
    adaptive = summary['adaptive']; selection = adaptive['selection']
    reference = selection['dense_validation']['accuracy']
    rl_rows = candidates(output/'rl_validation_candidates.csv')
    selected, info = choose_validation(rl_rows, reference)
    assert selected == selection['choices']['rl']['candidate']
    assert info['target_met_validation'] == selection['rl']['target_met_validation']
    conf_rows = candidates(output/'confidence_validation_candidates.csv')
    selected, _ = choose_validation(conf_rows, reference)
    assert float(conf_rows[selected]['threshold']) == selection['choices']['confidence']['threshold']
    assert json.loads(conf_rows[selected]['order']) == selection['choices']['confidence']['order']
    static_rows = candidates(output/'static_validation_candidates.csv')
    selected, _ = choose_validation(static_rows, reference)
    assert int(static_rows[selected]['code']) == selection['choices']['static']['code']
    runtime = load_runtime(output)
    costs = np.asarray(summary['model_cost_ms']); flops = np.asarray(summary['model_counted_flops'])
    for split in ('test','confirm'):
        stored = np.load(output/f'{split}_adaptive_predictions.npz')
        reference_predictions = np.load(output/f'dense_predictions_{split}.npz')
        dense_i = adaptive['method_indices']['Dense UQ gate']
        np.testing.assert_allclose(stored[f'p_{dense_i}'], reference_predictions['UQ-features + CE'], atol=2e-6)
        np.testing.assert_array_equal(stored[f'p_{dense_i}'].argmax(1), reference_predictions['UQ-features + CE'].argmax(1))
        for row in adaptive[split]:
            method = row['method']; i = adaptive['method_indices'][method]
            p, mask, _ = runtime.predict_cached(method, stored['expert_probabilities'])
            np.testing.assert_allclose(p, stored[f'p_{i}'], atol=1e-10)
            np.testing.assert_array_equal(mask, stored[f'mask_{i}'])
            recomputed = metric(p, stored['labels'], mask, costs, flops)
            for key,value in recomputed.items():
                if isinstance(value,dict): assert value == row[key]
                elif value is None: assert row[key] is None
                else: np.testing.assert_allclose(value, row[key], atol=1e-10, err_msg=method+' '+key)
            cal = adaptive['calibration'][method]
            transformed = temperature_transform(p, cal['temperature'])
            np.testing.assert_allclose(transformed, stored[f'calibrated_p_{i}'], atol=1e-10)
            for level,threshold in cal['thresholds'].items():
                cp = conformal_metric(transformed,stored['labels'],threshold)
                for key,value in cp.items(): np.testing.assert_allclose(value,row['conformal'][level][key],atol=1e-12)
    live = summary['live_timing']
    assert live['query_masks_match'] and live['n_images'] == 128 and live['repeats'] == 3
    assert all(v <= 2e-5 for v in live['max_probability_error'].values())
    result = {'status':'PASS','disjoint_images':len(flattened),'historical_test':800,'fresh_confirmation':600,
              'methods_verified':len(runtime.methods),'validation_selections_reproduced':True,
              'source_hashes_match':True,'calibration_outputs_reproduced':True,
              'dense_gate_matches_notebook_implementation':True,
              'boundary':'Saved artifacts and remote execution evidence checked. No new GPU rerun during validation.'}
    (output/'independent_artifact_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__ == '__main__': main()
