# Answers to the six instructor questions

These answers address the latest supplied proposal, `_ML_proposal_-1.pdf`. They describe the corrected implementation and completed full CIFAR-10 run.

The full experiment ran on a Modal NVIDIA H100. It trains classification heads and the controller while keeping ImageNet backbones frozen.

## 1. Does the controller already pay for every classifier?

Yes, the original equations have this problem. Equations (3)-(5) require all predictions before selecting classifiers. That order cannot save base-model inference cost.

The implementation changes the order. MobileNetV3-Small runs first. The controller then chooses STOP or one unused classifier. A query runs that classifier before the next decision.

The state contains only observed predictions. Missing predictions have zero values and an explicit mask. Uncertainty and disagreement use only observed outputs.

Offline training caches predictions for speed. The training environment hides unrequested entries. Actual inference runs only selected models.

The first classifier counts toward the cost. Live predictions and query masks match the cached simulator on 128 test images. The consistency check keeps its original numerical tolerance.

## 2. Is this sequential RL, or a contextual bandit?

The original one-shot selection resembles contextual gating. Sequential RL requires decisions that change the information available for later decisions.

The corrected process has these elements:

| Element | Implementation |
|---|---|
| State | Observed probability vectors, queried-model mask, uncertainty, disagreement, and fraction of models used |
| Action | STOP, or query one unused classifier |
| Transition | Run the selected classifier and add its output to the observed state |
| Termination | STOP or exhaustion of the three classifiers |
| Final prediction | Average the probability vectors from queried classifiers |
| Training reward | Correct-class log probability minus normalized model cost |

For an image x, let S_t contain the queried models. Let O_t contain their indexed predictions.

A query j returns p_j = f_j(x). The transition sets S_(t+1) = S_t union {j} and adds (j, p_j) to O_t.

STOP returns the current average. Test labels never enter the state. Labels supply the reward during controller training only.

This is sequential information acquisition. A query can change both the final prediction and the next action. A one-shot router lacks this feedback.

RL is suitable to test, but its superiority is not established. A partially observed formulation is natural because unused model outputs remain hidden.

The experiment compares RL with a confidence rule, individual classifiers, and the full ensemble. A later audit adds validation-selected fixed subsets.

A supervised stopping baseline and matched-budget comparisons remain useful. These tests could show whether a simpler method works as well.

## 3. Does the penalty assume equal model costs?

The original model-count penalty does. The digits pilot retains that equal-cost proxy. The full CIFAR experiment uses a separate measured cost for each classifier.

The implemented reward is:

`R = log p_S(y | x) - lambda * sum(c_j for j in S) / sum(c_j for all j)`

Here p_S is the average prediction from queried classifiers. Each c_j is a median single-image time measured on the H100.

| Classifier | Fixed cost |
|---|---:|
| MobileNetV3-Small | 5.241 ms |
| ResNet18 | 3.155 ms |
| EfficientNet-B0 | 8.163 ms |

Each model measurement includes its image transform, device transfer, backbone, and head. The initial MobileNet cost also counts.

This reward uses a cost estimate. It excludes controller overhead. Separate live timings include that overhead and execute only selected classifiers.

The experiment has a soft cost penalty. It does not implement a hard deadline, remaining-budget state, or energy measurement.

## 4. How can the number of models vary if top-k is fixed?

A fixed k cannot express variable stopping. It also makes a model-count penalty constant.

The implementation replaces fixed top-k selection with STOP. After each observed prediction, the controller can stop or request an unused model.

The number of queries therefore depends on the image. Exhausting the three classifiers also ends the process.

| Number of classifiers | Test images |
|---|---:|
| One | 2,137 |
| Two | 4,552 |
| Three | 3,311 |

The mean is 2.1174 classifiers per image. These counts come from the saved traces for all 10,000 test images.

The system uses uniform averaging over queried predictions. It does not learn a separate top-k aggregation layer.

## 5. Which datasets, architectures, and splits are used?

The completed main experiment uses CIFAR-10. It assigns all 50,000 training images and all 10,000 official test images to separate roles.

| Role | Images | Use |
|---|---:|---|
| Base | 40,000 | Train classification heads |
| Controller | 5,000 | Train the selection policy |
| Validation | 5,000 | Select settings and baselines |
| Test | 10,000 | Measure final performance |

The classifiers are TorchVision MobileNetV3-Small, ResNet18, and EfficientNet-B0. All use pinned `IMAGENET1K_V1` weights and their matching transforms.

The image transforms produce 224-by-224 inputs. The model metadata records each resize, interpolation, and normalization setting.

The backbones stay frozen. Linear ten-class heads train for 80 epochs. This is frozen-feature transfer learning, not end-to-end fine-tuning.

REINFORCE trains a controller with 32 hidden units for 1,500 steps. Cost weights are 0, 0.1, and 0.3. Each uses seeds 7, 19, and 31.

Validation chooses an eligible policy within one percentage point of ensemble accuracy. It then minimizes estimated cost, followed by negative log likelihood.

If no candidate qualifies, selection uses the highest validation accuracy. The chosen policy uses cost weight 0.1 and seed 31.

Validation also selects EfficientNet-B0 as the single-model baseline and tunes the confidence threshold. Main-run choices precede final test scoring.

The later static-subset audit uses the saved validation predictions to choose its subset. The test results do not choose that subset.

The earlier digits and reduced CIFAR runs remain separate historical evidence. No result uses the unrelated DoorDash repository.

## 6. How do we evaluate the accuracy-cost trade-off?

The report includes accuracy-cost points, individual classifiers, the full ensemble, a confidence rule, and a fixed-subset baseline.

It also includes negative log likelihood, calibration error, model-count distributions, and median and p95 live latency. Nine controller settings provide sensitivity results.

| Method | Test accuracy | Estimated model time |
|---|---:|---:|
| Full ensemble | 91.93% | 16.559 ms |
| RL controller | 91.79% | 10.425 ms |
| Selected single model | 89.50% | 8.163 ms |
| Confidence rule | 90.72% | 6.916 ms |
| Selected static subset | 91.17% | 11.318 ms |

RL reduces estimated model cost by 37.0% against the full ensemble. Accuracy falls by 0.14 percentage points, or 14 additional errors.

The paired 95% bootstrap interval for RL minus ensemble accuracy is -0.25 to -0.03 percentage points. It uses 3,000 resamples of fixed predictions.

This interval does not prove equal accuracy. It also does not measure uncertainty from retraining or new data splits.

RL gains 2.29 percentage points over EfficientNet-B0 at higher estimated cost. The confidence rule is cheaper than RL, with lower accuracy.

The static subset uses ResNet18 and EfficientNet-B0. RL improves its accuracy by 0.62 percentage points and lowers estimated cost by about 7.9%.

That subset comparison is an additional analysis after the main run. Validation alone selects among seven nonempty subsets. No live subset timing was collected.

Live median latency is 9.217 ms for RL and 16.950 ms for the ensemble. The p95 values are 18.065 ms and 19.000 ms.

These timings use one ordered pass on 128 images. They include controller work, but cannot establish a reliable deployment speed ranking.

The supported conclusion is that sequential execution reduces estimated model work with a small measured accuracy loss. It improves on some simpler comparisons.

The study does not establish that RL gives the best possible trade-off. Repeated splits, matched budgets, stronger stopping rules, and repeated timing remain useful.

## Evidence and sources

- [Full results and limits](FULL_RESULTS.md)
- [Exact full-run summary](../cifar_full_results/summary.json)
- [Per-image predictions and query traces](../cifar_full_results/test_predictions.csv)
- [Static-subset audit](../cifar_full_results/static_subset_analysis.json)
- [Remote execution manifest](../cifar_full_results/execution_manifest.json)
- [H100 precision repair](H100_PRECISION_FIX.md)
- [Latest supplied proposal](../proposal/_ML_proposal_-1.pdf)
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [TorchVision model documentation](https://docs.pytorch.org/vision/stable/models.html)
- [REINFORCE: Williams, 1992](https://doi.org/10.1007/BF00992696)
