# Historical measured digits results

These figures come from the earlier local digits run. They do not describe CIFAR-10.

The full CIFAR-10 H100 run is complete. Read the [full results](FULL_RESULTS.md) for the current presentation.

| Method | Accuracy | NLL | ECE | Calls |
|---|---:|---:|---:|---:|
| Logistic | 96.67% | 0.1954 | 0.0882 | 1.000 |
| MLP 32 | 96.94% | 0.1038 | 0.0229 | 1.000 |
| MLP 64 | 97.50% | 0.0946 | 0.0159 | 1.000 |
| MLP 128-64 | 96.39% | 0.1054 | 0.0184 | 1.000 |
| Majority vote | 96.94% | 0.7175 | 0.0188 | 4.000 |
| Uniform ensemble | 97.22% | 0.1149 | 0.0387 | 4.000 |
| Learned weights | 96.39% | 0.1034 | 0.0186 | 4.000 |
| Confidence rule | 96.67% | 0.1814 | 0.0787 | 1.083 |
| RL controller | 96.94% | 0.1515 | 0.0659 | 1.261 |

## Interpretation

The RL policy makes 11 errors. The full ensemble makes 10 errors among 360 test images.

RL reduces average model calls by 68.5%, with a 0.28 percentage-point accuracy decrease.

**MLP 64 dominates the selected RL policy on this test split.** It has higher accuracy, fewer calls, and lower measured latency.

This result supports conditional execution. It does not establish superior RL performance.

The selected policy uses one model for 274 images, two models for 78 images, and three models for eight images.

## Statistical uncertainty

The RL accuracy bootstrap interval is 95.28% to 98.61%. The paired RL-minus-full interval is −0.83 to 0.00 percentage points.

These intervals use 3,000 bootstrap samples of fixed test predictions. They do not measure uncertainty from retraining or prove equivalence.

## Latency

| Method | Median | p95 |
|---|---:|---:|
| Uniform ensemble | 0.271 ms | 0.296 ms |
| RL controller | 0.122 ms | 0.259 ms |
| Confidence rule | 0.084 ms | 0.142 ms |
| MLP 64 | 0.065 ms | 0.073 ms |

Measurements use 120 test images across three repeated passes. They use single-image inference and one numerical thread.

Latency includes prediction and policy execution. It excludes loading models and uses inputs already normalized to the required format.

The fixed measurement order can introduce timing bias. These numbers are hardware-specific and do not replace deployment benchmarks.

## Corruption checks

| Condition | Full ensemble | RL |
|---|---:|---:|
| Gaussian noise (sigma=0.15) | 93.06% | 93.61% |
| Gaussian blur (sigma=0.6) | 92.78% | 93.33% |

These are two synthetic corruption settings on the same small test set. They do not establish general robustness.

## Evidence

- [Exact summary](../results/summary.json)
- [Per-image predictions and query traces](../results/test_predictions.csv)
- [Policy validation candidates](../results/validation_candidates.csv)
- [Exact split indices](../results/split_indices.npz)

The classifier outputs are cached only for offline training and evaluation. The separate lazy path executes only selected classifiers.

The delivered checks compare lazy inference with the cached simulator on 120 test images across three passes.

## Remaining work

The reduced T4 run and full H100 run are complete. Their [historical](CIFAR_RESULTS.md) and [current](FULL_RESULTS.md) reports preserve the dataset distinction. Repeated data splits, backbone fine-tuning, and stronger stopping baselines remain follow-up work.

The digits controller uses equal-cost rewards. Its latency measurements do not imply that the reward directly optimizes latency.
