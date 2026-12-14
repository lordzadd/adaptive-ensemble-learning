# Combined Imagewoof results

The run meets the 37% estimated model-time target on both fixed evaluation sets.

The confidence cascade preserves the dense gate's reliability more closely. RL saves more model time, but several reliability scores worsen.

EfficientNet alone remains a strong baseline. These results do not establish a clear advantage over that single model.

## New confirmation: 600 images

| Method | Accuracy | Estimated model time saved | Classifiers per image |
|---|---:|---:|---:|
| Adaptive RL | 94.67% | 53.42% | 1.368 |
| Confidence cascade | 94.50% | 44.95% | 1.383 |
| Static subset | 94.50% | 55.61% | 1.000 |
| Dense UQ gate | 94.50% | 0.00% | 3.000 |
| Uniform ensemble | 92.00% | 0.00% | 3.000 |
| Single ResNet18 | 89.00% | 76.09% | 1.000 |
| Single MobileNetV3-S | 89.00% | 68.30% | 1.000 |
| Single EfficientNetB0 | 94.50% | 55.61% | 1.000 |

## Historical test: 800 images

| Method | Accuracy | Estimated model time saved | Classifiers per image |
|---|---:|---:|---:|
| Adaptive RL | 94.62% | 54.06% | 1.353 |
| Confidence cascade | 94.75% | 45.00% | 1.381 |
| Static subset | 94.50% | 55.61% | 1.000 |
| Dense UQ gate | 94.75% | 0.00% | 3.000 |
| Uniform ensemble | 93.50% | 0.00% | 3.000 |
| Single ResNet18 | 90.12% | 76.09% | 1.000 |
| Single MobileNetV3-S | 88.25% | 68.30% | 1.000 |
| Single EfficientNetB0 | 94.50% | 55.61% | 1.000 |

## New confirmation reliability

These scores use the same 600 images. Smaller NLL, ECE, and AURC values are better.

| Method | NLL | Calibrated ECE | AURC | Coverage at nominal 95% | Empty sets |
|---|---:|---:|---:|---:|---:|
| Adaptive RL | 0.1715 | 0.0276 | 0.00836 | 93.00% | 2.33% |
| Confidence cascade | 0.1545 | 0.0256 | 0.00612 | 94.83% | 0.33% |
| Dense UQ gate | 0.1552 | 0.0223 | 0.00619 | 94.83% | 0.33% |
| Single EfficientNetB0 | 0.1652 | 0.0274 | 0.00696 | 94.67% | 0.33% |

NLL measures the probability assigned to the correct answer. ECE compares confidence with observed accuracy. AURC measures errors when retaining the most confident predictions.

The 95% label names the target coverage. It does not mean that every finite test sample reaches 95%.

## Measured live running time

The measurement uses 128 confirmation images, three repetitions, and one H100. It includes controller and weighting overhead.

| Method | Mean | Median | 95th percentile | Mean time saved |
|---|---:|---:|---:|---:|
| Adaptive RL | 6.475 ms | 4.812 ms | 11.645 ms | 47.98% |
| Confidence cascade | 7.292 ms | 6.076 ms | 13.393 ms | 41.42% |
| Dense UQ gate | 12.447 ms | 12.448 ms | 13.038 ms | 0.00% |
| Single EfficientNetB0 | 5.814 ms | 5.794 ms | 6.242 ms | 53.29% |

## Uncertainty and limits

The paired 95% interval for RL's accuracy difference against the dense gate is -0.33 to 0.83 percentage points. It includes no difference.

The paired interval for RL's estimated model-time saving is 51.57% to 55.25%.

These intervals hold the trained models fixed. They do not measure variation across new training runs.

The selected RL policy uses MobileNet first. It uses one, two, or three classifiers on 418, 143, and 39 confirmation images.

The confidence cascade starts with EfficientNet. Its fixed confidence threshold is 0.894. Both decisions come from validation data.

The earlier CIFAR result remains separate. All percentages above come from the new Imagewoof run.

See `results/combined_summary.json`, `results/execution_manifest.json`, and `results/independent_artifact_validation.json` for the evidence.
