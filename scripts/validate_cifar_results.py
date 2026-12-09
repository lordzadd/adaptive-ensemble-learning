"""Validate downloaded CIFAR artifacts without importing Torch or downloading data."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=ROOT / 'cifar_results')
    args = parser.parse_args()
    folder = args.artifacts
    summary = json.loads((folder / 'summary.json').read_text())
    with np.load(folder / 'split_indices.npz') as data:
        splits = {key: data[key].copy() for key in data.files}
    require(set(splits) == {'base', 'controller', 'validation', 'test'}, 'Unexpected split names')
    training = np.concatenate([splits[k] for k in ['base', 'controller', 'validation']])
    require(len(training) == len(np.unique(training)), 'Training splits overlap')
    require(np.all((training >= 0) & (training < 50000)), 'Training index out of range')
    require(len(splits['test']) == len(np.unique(splits['test'])), 'Repeated official test indices')
    require(np.all((splits['test'] >= 0) & (splits['test'] < 10000)), 'Test index out of range')
    for name, indices in splits.items():
        require(len(indices) == summary['splits'][name], f'Wrong {name} count')
    # Test indices refer to the separate official test dataset, so numerical overlap is valid.
    with np.load(folder / 'test_probabilities.npz') as data:
        saved = {key: data[key].copy() for key in data.files}
    p, labels, output, mask = [saved[k] for k in ['probabilities', 'labels', 'rl', 'mask']]
    require(p.shape == (len(splits['test']), 3, 10), 'Wrong prediction shape')
    require(labels.shape == (len(p),), 'Wrong label shape')
    require(np.all((labels >= 0) & (labels < 10)), 'Invalid test labels')
    require(np.all(np.isfinite(p)) and np.all(p >= 0), 'Invalid probabilities')
    np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
    require(mask.shape == (len(p), 3), 'Wrong query mask shape')
    require(np.all((mask == 0) | (mask == 1)), 'Query mask is not binary')
    require(np.all(mask[:, 0] == 1), 'Mandatory first model is missing')
    np.testing.assert_allclose(output, (p * mask[:, :, None]).sum(1) / mask.sum(1)[:, None], atol=1e-10)
    costs = np.asarray(summary['model_cost_ms'])
    require(costs.shape == (3,) and np.all(np.isfinite(costs)) and np.all(costs > 0), 'Invalid measured model costs')
    rl = next(row for row in summary['test'] if row['method'] == 'RL controller')
    np.testing.assert_allclose(rl['accuracy'], np.mean(output.argmax(1) == labels), atol=1e-12)
    np.testing.assert_allclose(rl['nll'], log_loss(labels, output, labels=np.arange(10)), atol=1e-10)
    np.testing.assert_allclose(rl['calls'], mask.sum(1).mean(), atol=1e-12)
    np.testing.assert_allclose(rl['estimated_model_ms'], (mask @ costs).mean(), atol=1e-10)
    np.testing.assert_allclose(rl['cost_fraction'], (mask @ costs).mean() / costs.sum(), atol=1e-12)
    table = pd.read_csv(folder / 'test_metrics.csv')
    for row in summary['test']:
        matches = table.loc[table.method == row['method']]
        require(len(matches) == 1, 'Missing or duplicated test metrics row')
        for name in ['accuracy', 'nll', 'ece', 'calls', 'estimated_model_ms', 'cost_fraction']:
            np.testing.assert_allclose(matches.iloc[0][name], row[name], atol=1e-10)
    predictions = pd.read_csv(folder / 'test_predictions.csv')
    for column, expected in [('test_index', splits['test']), ('label', labels),
                             ('rl_prediction', output.argmax(1)), ('calls', mask.sum(1)),
                             ('full_prediction', p.mean(1).argmax(1))]:
        np.testing.assert_array_equal(predictions[column], expected)
    candidates = pd.read_csv(folder / 'validation_candidates.csv').to_dict('records')
    selected = summary['selected_policy']
    matches = [r for r in candidates if r['seed'] == selected['seed'] and r['lambda'] == selected['lambda']]
    require(len(matches) == 1, 'Selected policy is absent from validation candidates')
    for key in ['accuracy', 'nll', 'calls', 'cost_fraction']:
        np.testing.assert_allclose(matches[0][key], selected[key], atol=1e-10)
    require(all(row['count'] == len(splits['validation']) for row in candidates), 'Candidates use incorrect split counts')
    # A saved validation reference permits full reconstruction of the eligibility rule.
    reference = summary.get('full_validation_accuracy')
    if reference is None:
        reference = summary.get('validation_uniform_accuracy')
    if reference is not None:
        with np.load(folder / 'validation_probabilities.npz') as validation:
            vp, vy = validation['probabilities'], validation['labels']
        require(vp.shape == (len(splits['validation']), 3, 10), 'Wrong validation prediction shape')
        np.testing.assert_allclose(vp.sum(2), 1, atol=1e-10)
        np.testing.assert_allclose(reference, np.mean(vp.mean(1).argmax(1) == vy), atol=1e-12)
        single_accuracies = [float(np.mean(vp[:, j].argmax(1) == vy)) for j in range(3)]
        selected_single = max(range(3), key=lambda j: (single_accuracies[j], -costs[j]))
        require(summary['validation_selected_single'] == summary['models'][selected_single]['name'], 'Single classifier selection mismatch')
        eligible = [r for r in candidates if r['accuracy'] >= reference - .01]
        chosen = min(eligible, key=lambda r: (r['cost_fraction'], r['nll'])) if eligible else min(
            candidates, key=lambda r: (-r['accuracy'], r['cost_fraction']))
        require((chosen['seed'], chosen['lambda']) == (selected['seed'], selected['lambda']), 'Validation selection rule mismatch')
    spec = importlib.util.spec_from_file_location('_validation_core', ROOT / 'experiment.py')
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    core.N = 3
    policy = core.Policy(0)
    with np.load(folder / 'policy_weights.npz') as weights:
        policy.w = [weights[f'w{i}'].copy() for i in range(4)]
    computed = {'Uniform ensemble': (p.mean(1), np.ones_like(mask)),
                'RL controller': (output, mask)}
    for j, model in enumerate(summary['models']):
        single_mask = np.zeros_like(mask); single_mask[:, j] = 1
        computed[model['name']] = (p[:, j], single_mask)
    confidence_mask = np.zeros_like(mask); confidence_mask[:, 0] = 1
    confidence_output = p[:, 0].copy()
    for j in range(1, 3):
        confidence_mask[confidence_output.max(1) < summary['confidence_threshold'], j] = 1
        confidence_output = (p * confidence_mask[:, :, None]).sum(1) / confidence_mask.sum(1)[:, None]
    computed['Confidence rule'] = (confidence_output, confidence_mask)
    for row in summary['test']:
        require(row['method'] in computed, 'Unknown metric method')
        expected_p, expected_mask = computed[row['method']]
        expected = core.metrics(row['method'], expected_p, labels, expected_mask.sum(1))
        expected['estimated_model_ms'] = float((expected_mask @ costs).mean())
        expected['cost_fraction'] = expected['estimated_model_ms'] / costs.sum()
        for key in ['accuracy', 'nll', 'ece', 'calls', 'estimated_model_ms', 'cost_fraction']:
            np.testing.assert_allclose(row[key], expected[key], atol=1e-10)
    reproduced, reproduced_mask, _, orders = core.rollout(policy, p)
    np.testing.assert_allclose(reproduced, output, atol=1e-10)
    np.testing.assert_array_equal(reproduced_mask, mask)
    for order in orders:
        require(len(order) == len(set(order)), 'Repeated classifier query')
    observed_mask = np.zeros((len(p), 3)); observed_mask[:, 0] = 1
    perturbed = p.copy(); perturbed[:, 1:] = 999
    np.testing.assert_array_equal(core.state(p, observed_mask), core.state(perturbed, observed_mask))
    print(json.dumps({'status': 'PASS', 'test_samples': len(p), 'rl_accuracy': rl['accuracy'],
                      'mean_calls': rl['calls'], 'validation_selection_reference_saved': reference is not None,
                      'boundary': 'Saved artifacts validated; remote execution and data provenance require separate execution evidence.'}))
    if reference is None:
        print('LIMIT: Full validation selection eligibility cannot be reconstructed: ensemble validation accuracy was not saved.')


if __name__ == '__main__':
    main()
