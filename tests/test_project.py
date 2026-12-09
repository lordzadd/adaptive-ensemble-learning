"""Regression checks for the delivered data split and inference artifacts."""
import json
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.metrics import log_loss

from experiment import C, N, Policy, lazy_predict, rollout

ROOT = Path(__file__).resolve().parents[1]


class SavedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((ROOT / 'results/summary.json').read_text())
        with np.load(ROOT / 'results/split_indices.npz') as data:
            cls.splits = {k: data[k].copy() for k in data.files}
        with np.load(ROOT / 'results/test_probabilities.npz') as data:
            cls.outputs = {k: data[k].copy() for k in data.files}

    def test_split_partition_and_saved_labels(self):
        labels = load_digits().target
        self.assertEqual(set(self.splits), {'base', 'controller', 'validation', 'test'})
        joined = np.concatenate(list(self.splits.values()))
        np.testing.assert_array_equal(np.sort(joined), np.arange(len(labels)))
        for name, indices in self.splits.items():
            self.assertEqual(len(indices), self.summary['splits'][name])
            self.assertEqual(set(labels[indices]), set(range(C)))
        np.testing.assert_array_equal(self.outputs['labels'], labels[self.splits['test']])
        predictions = pd.read_csv(ROOT / 'results/test_predictions.csv')
        np.testing.assert_array_equal(predictions['dataset_index'], self.splits['test'])
        np.testing.assert_array_equal(predictions['label'], self.outputs['labels'])

    def test_policy_choice_uses_saved_validation_rule(self):
        candidates = pd.read_csv(ROOT / 'results/validation_candidates.csv').to_dict('records')
        eligible = [r for r in candidates
                    if r['accuracy'] >= self.summary['full_validation_accuracy'] - .01]
        if eligible:
            chosen = min(eligible, key=lambda r: (r['calls'], r['nll']))
        else:
            chosen = min(candidates, key=lambda r: (-r['accuracy'], r['calls']))
        self.assertEqual(chosen['seed'], self.summary['selected']['seed'])
        self.assertEqual(chosen['lambda'], self.summary['selected']['lambda'])
        self.assertEqual(chosen['count'], len(self.splits['validation']))

    def test_summary_matches_saved_predictions_and_costs(self):
        out = self.outputs['rl']
        mask = self.outputs['mask']
        labels = self.outputs['labels']
        row = next(r for r in self.summary['test'] if r['method'] == 'RL controller')
        np.testing.assert_allclose(out.sum(axis=1), 1)
        self.assertTrue(np.all(mask[:, 0] == 1))
        self.assertTrue(np.all((mask == 0) | (mask == 1)))
        np.testing.assert_allclose(out, (self.outputs['probabilities'] * mask[:, :, None]).sum(1)
                                   / mask.sum(1)[:, None])
        self.assertAlmostEqual(row['accuracy'], np.mean(out.argmax(1) == labels))
        self.assertAlmostEqual(row['nll'], log_loss(labels, out, labels=np.arange(C)))
        self.assertAlmostEqual(row['calls'], mask.sum(1).mean())
        for count in range(1, N + 1):
            self.assertEqual(self.summary['call_histogram'][str(count)],
                             int(np.sum(mask.sum(1) == count)))

    def test_saved_policy_reproduces_cache_and_actual_queries(self):
        policy = Policy(0)
        with np.load(ROOT / 'models/policy_weights.npz') as data:
            policy.w = [data[f'w{i}'].copy() for i in range(4)]
        prediction, mask, _, orders = rollout(policy, self.outputs['probabilities'])
        np.testing.assert_allclose(prediction, self.outputs['rl'], atol=1e-12)
        np.testing.assert_array_equal(mask, self.outputs['mask'])
        models = joblib.load(ROOT / 'models/classifiers.joblib')
        data = load_digits().data / 16.
        # Cover each observed call count and each query order, not just first rows.
        representatives = {}
        for position, order in enumerate(orders):
            representatives.setdefault(tuple(order), position)
        for order, position in representatives.items():
            calls = []
            class CountedModel:
                def __init__(self, model, index):
                    self.model, self.index = model, index
                def predict_proba(self, x):
                    calls.append(self.index)
                    return self.model.predict_proba(x)
            counted = [CountedModel(model, i) for i, model in enumerate(models)]
            actual, actual_order = lazy_predict(counted, policy, data[self.splits['test'][position]])
            self.assertEqual(actual_order, list(order))
            self.assertEqual(calls, list(order))
            self.assertEqual(len(calls), len(set(calls)))
            np.testing.assert_allclose(actual, prediction[position], atol=1e-10)


if __name__ == '__main__':
    unittest.main()
