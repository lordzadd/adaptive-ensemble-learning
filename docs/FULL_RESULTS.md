# Full CIFAR-10 results

RL reaches 91.79% accuracy, versus 91.93% for the three-model ensemble. Estimated model cost falls by 37.0%. The observed accuracy loss is 0.14 percentage points.

RL gains 2.29 percentage points over the validation-selected single classifier, at higher estimated cost. The confidence rule offers a cheaper operating point with lower accuracy. An additional validation-selected static subset has lower accuracy and higher estimated cost than RL.

Hardware: NVIDIA H100 80GB HBM3. Split: 40,000 head-training images, 5,000 controller images, 5,000 validation images, and all 10,000 official test images.

The backbones remain frozen. This run trains linear CIFAR heads and the controller. It does not fine-tune all backbone weights.

| Method | Accuracy | Calls | Estimated ms | NLL | ECE |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 87.30% | 1.000 | 5.241 | 0.398 | 3.95% |
| ResNet18 | 83.11% | 1.000 | 3.155 | 0.574 | 7.51% |
| EfficientNet-B0 | 89.50% | 1.000 | 8.163 | 0.697 | 8.03% |
| Uniform ensemble | 91.93% | 3.000 | 16.559 | 0.273 | 4.37% |
| RL controller | 91.79% | 2.117 | 10.425 | 0.280 | 3.25% |
| Confidence rule | 90.72% | 1.310 | 6.916 | 0.342 | 3.66% |
| Static subset | 91.17% | 2.000 | 11.318 | 0.331 | 4.44% |

The paired 95% bootstrap interval for RL minus ensemble accuracy is -0.25 to -0.03 percentage points. This interval uses fixed test predictions. It does not establish accuracy equivalence or variation across retraining. Costs sum fixed model medians and exclude controller overhead. Live timing includes the controller but uses one ordered pass on 128 images.

## Reproducibility

The successful run took 115.7 seconds inside the warmed Modal function, including checkpoint inference. Cold setup and the failed diagnostic run are additional time.
Validation selected lambda 0.1 and controller seed 31. Each lambda has three controller seeds.
The saved validation probabilities reproduce policy and single-model selection. Saved test probabilities reproduce every reported metric.
Remote source hashes match the checked-in experiment and inference code. Actual lazy predictions and masks match the cached simulator on 128 test images.
The first H100 attempt failed the original consistency assertion. Explicit IEEE precision fixes the cause. The successful run retains the original tolerance.

## Additional static-subset audit

After the main run, the analysis evaluates all seven nonempty fixed subsets. Validation alone chooses the subset under the same accuracy-tolerance rule. Its test result appears above as Static subset. No live timing was collected for this additional baseline.

## Evidence

- [Raw summary](../cifar_full_results/summary.json)
- [Execution manifest](../cifar_full_results/execution_manifest.json)
- [Static-subset analysis](../cifar_full_results/static_subset_analysis.json)
- [Precision repair](H100_PRECISION_FIX.md)
- [LLM connections](LLM_CONNECTIONS.md)
