# Adaptive Ensemble Learning

Sequential classifier selection with reinforcement learning and an explicit **STOP** action.

The controller observes only classifiers that it has already queried. It can request another classifier or return the current prediction. This fixes the circular inference dependency in the supplied proposal.

**Status:** the digits pilot and a reduced CIFAR-10 experiment are trained and measured. The CIFAR run completed on a Colab Tesla T4. The full CIFAR study remains unrun. The original presentation reports the verified digits snapshot.

**New GPU result:** the CIFAR controller reaches 87.00% accuracy on 800 held-out images, using 1.524 classifiers on average. The full ensemble reaches 87.50%. Estimated model cost falls by 45.2%. EfficientNet alone also reaches 87.00% with lower estimated cost. This is evidence for conditional execution, not general superiority.

- [Executed GPU notebook](notebooks/CIFAR10_Executed.ipynb)
- [CIFAR results and limitations](docs/CIFAR_RESULTS.md)
- [GPU execution evidence](docs/EXECUTION.md)

## Start here

- [Presentation with speaker notes](presentation/Adaptive_Ensemble_Presentation_Final.pptx)
- [Presentation PDF](presentation/Adaptive_Ensemble_Presentation_Final.pdf)
- [Ten-minute script](presentation/Speaker_Script.pdf)
- [Answers to the six instructor questions](docs/REVIEWER_RESPONSES.md)
- [Method and mathematical formulation](docs/METHOD.md)
- [Measured results and limitations](docs/RESULTS.md)

## Main result

| Method | Test accuracy | Mean classifier calls | Median latency |
|---|---:|---:|---:|
| Uniform ensemble | 97.22% | 4.000 | 0.271 ms |
| Sequential RL | 96.94% | 1.261 | 0.122 ms |
| MLP with 64 hidden units | **97.50%** | **1.000** | **0.065 ms** |

RL uses **68.5% fewer calls** than the full ensemble. It makes one additional error among 360 test images.

**The best individual model outperforms RL on this split.** The experiment demonstrates conditional execution. It does not establish that RL gives the best accuracy-cost trade-off.

Latency comes from the local Mac experiment. Model-call count is an equal-cost proxy. It is not a direct FLOP or energy measure.

## Run the delivered digits pilot

Use Python 3.12 or newer for the pinned environment. Create an isolated environment before installing dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_controller.py
python -m unittest discover -s tests -v
python demo.py --index 25
python demo.py --index 187
```

The saved models support both demos without retraining. The first example stops after one classifier. The second queries another classifier.

To reproduce the experiment:

```bash
python experiment.py
```

**This command replaces the generated digits results and model files.** Preserve the delivered snapshot before retraining. The delivered run takes about 15 seconds after installation on the tested Mac. Runtime varies by machine.

The dataset ships with scikit-learn. No external dataset download is required for this pilot.

## Run the CIFAR-10 extension

Open [the self-contained Colab notebook](notebooks/CIFAR10_Colab.ipynb) to use a GPU. Its source cells include the project code. It needs no GitHub token.

Install the additional dependencies in a compatible PyTorch environment. Colab with a GPU is recommended for this experiment.

```bash
python -m pip install -r requirements-cifar.txt
python cifar_experiment.py --quick --output cifar_results
```

The quick run is a reduced experiment for checking the complete workflow. Use the full run for the specified split sizes:

```bash
python cifar_experiment.py --output cifar_results_full
```

The extension uses ImageNet-pretrained MobileNetV3-Small, ResNet-18, and EfficientNet-B0. Their feature extractors remain frozen. Linear classification heads train on the base-model split. This is frozen-feature transfer learning, not end-to-end fine-tuning.

The full protocol uses 40,000 base-model examples, 5,000 controller examples, and 5,000 validation examples. Evaluation uses the 10,000 official test images. The quick mode uses smaller disjoint subsets. Read its generated metadata for the actual sizes and settings.

After training, run actual conditional inference from saved heads and controller weights:

```bash
python cifar_demo.py --artifacts cifar_results --index 0
python cifar_demo.py --artifacts cifar_results --image example.jpg --device cpu
```

Validate downloaded results without a GPU:

```bash
python scripts/validate_cifar_results.py --artifacts cifar_results
```

Downloads, model loading, and feature extraction add runtime. A quick run does not establish full-dataset performance. An unexecuted notebook or allocated GPU does not establish training success.

## Repository map

| Path | Purpose |
|---|---|
| `experiment.py` | Digits training, policy selection, baselines, timing, and evaluation |
| `cifar_experiment.py` | CIFAR-10 frozen-feature training and sequential selection |
| `demo.py` | Actual lazy inference with the saved digits models |
| `test_controller.py`, `tests/` | Behavioral and integrity checks |
| `Analysis_Notebook.ipynb` | Digits results and reproduction commands |
| `results/` | Delivered digits measurements and data split indices |
| `models/` | Delivered digits classifiers and controller parameters |
| `docs/` | Method, results, and response to instructor feedback |
| `presentation/` | Slides, script, and supporting documents |
| `proposal/` | Latest supplied proposal |

Only load serialized model files from a trusted source. The supplied joblib file comes from this project run.

## Reproducibility

The digits split uses random states 42, 43, and 44. Its sizes are 898 base, 359 controller, 180 validation, and 360 test examples.

The experiment trains each base classifier before freezing it. It tests four cost penalties: 0, 0.05, 0.15, and 0.30. Each penalty uses controller seeds 7, 19, and 31.

Validation selects a policy within one percentage point of the full ensemble accuracy. It then minimizes mean calls, followed by negative log likelihood. The delivered policy uses penalty 0.30 and seed 7.

The final test set does not select the policy. The reported best test classifier is a descriptive comparison, not a test-selected deployment recommendation.

Exact evidence is in [summary.json](results/summary.json), [test metrics](results/test_metrics.csv), and [validation candidates](results/validation_candidates.csv). The saved split indices support independent leakage checks.

## Scope and limits

- The digits pilot uses one image split, not a writer-disjoint split.
- The reward charges equal model-call units. Separate latency measurements include the controller.
- The implemented aggregation is uniform averaging over queried classifiers.
- Offline training caches predictions. Actual lazy inference never computes skipped classifiers.
- Bootstrap intervals cover fixed test predictions, not uncertainty from retraining.
- The CIFAR quick run is verified. Full-dataset performance remains unverified.
- The larger proposal still needs repeated seeds, cost-aware ablations, and stronger stopping baselines.

Team: Khiem Tran, Ram Iyer, Anubhab LNU, and Ritvik Sharma.

## References

- [Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [REINFORCE: Williams, 1992](https://doi.org/10.1007/BF00992696)
- [Deep ensembles, 2017](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)
- [Early-exit ensembles: Xia and Bouganis, 2023](https://arxiv.org/abs/2303.08010)
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [TorchVision models](https://docs.pytorch.org/vision/stable/models.html)
