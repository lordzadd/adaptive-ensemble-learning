"""Behavioral checks for information hiding and actual conditional execution."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptive_policy import (
    Aggregator, MASKS, NumpyGate, Policy, Runtime, choose_validation,
    conformal_metric, conformal_threshold, load_runtime, metric,
    observed_features, policy_state, temperature_transform,
)


def gate(input_dimension, seed):
    rng = np.random.default_rng(seed)
    return NumpyGate([rng.normal(0, .2, (input_dimension, 8)), np.zeros(8),
                      rng.normal(0, .2, (8, 8)), np.zeros(8),
                      rng.normal(0, .2, (8, 3)), np.zeros(3)])


class ConditionalExecutionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(82)
        self.p = rng.dirichlet(np.ones(10), size=(11, 3))
        self.costs = np.array([2.0, 3.0, 7.0])
        self.aggregator = Aggregator(gate(42, 1), gate(45, 2))
        self.policy = Policy(seed=3)
        self.policy.w = [np.zeros_like(w) for w in self.policy.w]
        self.policy.w[3] = np.array([-100., 3., 2., 1.])
        self.choices = {'rl': {'initial': 2},
                        'confidence': {'order': [2, 0, 1], 'threshold': .25},
                        'static': {'code': 5}}
        self.runtime = Runtime(self.aggregator, self.policy, self.choices, self.costs,
                               ['ResNet18', 'MobileNetV3-S', 'EfficientNetB0'])

    def test_unobserved_predictions_do_not_affect_features_aggregation_or_actions(self):
        mask = np.tile([1., 0., 1.], (len(self.p), 1))
        changed = self.p.copy(); changed[:, 1] = np.nan
        f1 = observed_features(self.p, mask); f2 = observed_features(changed, mask)
        np.testing.assert_array_equal(f1, f2)
        p1 = self.aggregator.predict(self.p, mask)
        p2 = self.aggregator.predict(changed, mask)
        np.testing.assert_array_equal(p1, p2)
        state1 = policy_state(self.p, mask, p1, self.costs)
        state2 = policy_state(changed, mask, p2, self.costs)
        np.testing.assert_array_equal(state1, state2)
        np.testing.assert_array_equal(self.policy.forward(state1, mask)[1],
                                      self.policy.forward(state2, mask)[1])

    def test_single_expert_is_returned_exactly(self):
        for initial in range(3):
            mask = np.tile(MASKS[1 << initial], (len(self.p), 1))
            np.testing.assert_allclose(self.aggregator.predict(self.p, mask),
                                       self.p[:, initial], atol=1e-14)

    def test_full_aggregation_uses_original_dense_gate(self):
        mask = np.ones((len(self.p), 3))
        features = observed_features(self.p, mask, include_mask=False)
        expected = (self.p * self.aggregator.dense(features)[:, :, None]).sum(1)
        np.testing.assert_allclose(self.aggregator.predict(self.p, mask), expected, atol=1e-14)

    def test_stop_calls_only_initial_expert_and_charges_for_it(self):
        self.policy.w[3] = np.array([100., 0., 0., 0.])
        called = []
        def callback(expert):
            called.append(expert)
            return self.p[0, expert]
        output, mask, order = self.runtime.predict('Adaptive RL', callback)
        self.assertEqual(called, [2]); self.assertEqual(order, [2])
        np.testing.assert_array_equal(mask, [0., 0., 1.])
        measured = metric(output[None], np.array([output.argmax()]), mask[None], self.costs)
        self.assertEqual(measured['estimated_model_ms'], 7.0)
        self.assertEqual(measured['cost_fraction'], 7/12)

    def test_no_query_repeats_despite_high_used_expert_logit(self):
        called = []
        def callback(expert):
            called.append(expert)
            return self.p[0, expert]
        _, mask, order = self.runtime.predict('Adaptive RL', callback)
        self.assertEqual(order, [2, 0, 1]); self.assertEqual(called, order)
        self.assertEqual(len(set(order)), 3)
        np.testing.assert_array_equal(mask, [1., 1., 1.])

    def test_every_live_method_matches_cached_inference(self):
        for method in self.runtime.methods:
            batch_p, batch_masks, batch_orders = self.runtime.predict_cached(method, self.p)
            for i, probability in enumerate(self.p):
                called = []
                def callback(expert):
                    called.append(expert)
                    return probability[expert]
                p, mask, order = self.runtime.predict(method, callback)
                expected, expected_mask, expected_order = self.runtime.predict_cached(method, probability)
                np.testing.assert_allclose(p, expected, atol=1e-14)
                np.testing.assert_allclose(p, batch_p[i], atol=1e-14)
                np.testing.assert_array_equal(mask, expected_mask)
                np.testing.assert_array_equal(mask, batch_masks[i])
                self.assertEqual(order, expected_order)
                self.assertEqual(order, batch_orders[i])
                self.assertEqual(called, order)
                self.assertEqual(len(order), int(mask.sum()))

    def test_checkpoint_round_trip_preserves_live_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            np.savez_compressed(directory/'adaptive_runtime.npz',
                                **{f'dense_{i}':w for i,w in enumerate(self.aggregator.dense.weights)},
                                **{f'masked_{i}':w for i,w in enumerate(self.aggregator.masked.weights)},
                                **{f'policy_{i}':w for i,w in enumerate(self.policy.w)})
            (directory/'selection.json').write_text(json.dumps({
                'choices':self.choices, 'model_cost_ms':self.costs.tolist(),
                'model_names':self.runtime.model_names}))
            loaded = load_runtime(directory)
            for method in self.runtime.methods:
                expected = self.runtime.predict(method, lambda j:self.p[0,j])
                actual = loaded.predict(method, lambda j:self.p[0,j])
                np.testing.assert_array_equal(actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])
                self.assertEqual(actual[2], expected[2])


class SelectionAndCalibrationTests(unittest.TestCase):
    def test_validation_selection_obeys_budget_then_quality_without_test_fields(self):
        class ValidationRow(dict):
            def __getitem__(self, key):
                if key.startswith('test') or key.startswith('confirm'):
                    raise AssertionError('Test data used to select a policy')
                return super().__getitem__(key)
        rows = [ValidationRow(accuracy=.95, nll=.20, cost_fraction=.30, test_accuracy=.99),
                ValidationRow(accuracy=.96, nll=.21, cost_fraction=.62, test_accuracy=.10),
                ValidationRow(accuracy=.99, nll=.10, cost_fraction=.64, test_accuracy=1.0),
                ValidationRow(accuracy=.92, nll=.10, cost_fraction=.20, test_accuracy=1.0)]
        index, selection = choose_validation(rows, .95)
        self.assertEqual(index, 1)
        self.assertTrue(selection['target_met_validation'])

    def test_infeasible_budget_is_reported_instead_of_hidden(self):
        rows = [dict(accuracy=.95, nll=.2, cost_fraction=.8),
                dict(accuracy=.94, nll=.3, cost_fraction=.7)]
        index, selection = choose_validation(rows, .95)
        self.assertEqual(index, 1)
        self.assertFalse(selection['target_met_validation'])
        self.assertEqual(selection['mode'], 'fallback_accuracy_floor_only_budget_not_met')

    def test_positive_temperature_preserves_predicted_class(self):
        p = np.random.default_rng(7).dirichlet(np.ones(10), 10)
        for temperature in [.2, 1., 4.]:
            transformed = temperature_transform(p, temperature)
            np.testing.assert_array_equal(transformed.argmax(1), p.argmax(1))
            np.testing.assert_allclose(transformed.sum(1), 1)

    def test_conformal_rule_can_return_empty_sets_and_uses_corrected_rank(self):
        p = np.full((10, 10), .1)
        result = conformal_metric(p, np.arange(10), .2)
        self.assertEqual(result['empty_rate'], 1.)
        self.assertEqual(result['coverage'], 0.)
        self.assertEqual(conformal_threshold(p, np.arange(10), .01), float('inf'))


if __name__ == '__main__':
    unittest.main()
