# Adaptive Ensemble Learning

Can we keep the accuracy of three image classifiers while running fewer of them? We study two decisions: when to ask another classifier and how much to trust each answer.

**[Team paper](imagewoof/deliverables/Combined_UQ_Adaptive_Report.pdf)** · [Slides (PDF)](imagewoof/deliverables/Simple_Presentation.pdf) · [PowerPoint with notes](imagewoof/deliverables/Simple_Presentation.pptx) · [Speaking script](imagewoof/deliverables/Simple_Speaker_Script.pdf) · [One-page overview](imagewoof/deliverables/Read_This_First.md)

1. On Imagewoof, we use uncertainty to weight the predictions of three classifiers.
2. On CIFAR-10, we test whether a controller can skip classifiers. This experiment averages the available predictions.
3. Back on Imagewoof, we train the weighting network to work with missing predictions and combine it with the controller.

On 600 additional Imagewoof photos, the controller saves **53.42% of estimated model time** versus running all three classifiers. Accuracy is 94.67% versus 94.50%, a difference of one correct prediction. Confidence estimates worsen. EfficientNet-B0 alone costs less and reaches 94.50%.

[Imagewoof code and reproduction steps](imagewoof/) · [Results and live timing](imagewoof/RESULTS.md) · [Experiment protocol](imagewoof/PROTOCOL.md)

## CIFAR-10 experiment

The full CIFAR-10 experiment is complete on a **Modal NVIDIA H100**. The controller decides whether to stop or run another image classifier.

It sees only predictions from classifiers that have already run. This removes the circular cost problem in the original proposal.

**Main result:** RL reaches **91.79%** accuracy on all **10,000** official test images. Running all three classifiers reaches **91.93%**. RL reduces estimated model cost by **37.0%**, with a **0.14 percentage-point** accuracy loss.

All 60,000 CIFAR-10 images have defined training, validation, or test roles. The ImageNet backbones stay frozen. We train the classification heads and controller.

### CIFAR-10 materials

- [Final presentation with speaker notes](presentation/Adaptive_Ensemble_CIFAR_Full_Final.pptx)
- [Final presentation PDF](presentation/Adaptive_Ensemble_CIFAR_Full_Final.pdf)
- [Ten-minute script PDF](presentation/Speaker_Script_CIFAR_Full.pdf)
- [Editable ten-minute script](presentation/Speaker_Script_CIFAR_Full.md)
- [Answers to all six instructor questions](docs/REVIEWER_RESPONSES.md)
- [Full results and limitations](docs/FULL_RESULTS.md)
- [Connection to LLM cascades and mixture of experts](docs/LLM_CONNECTIONS.md)
- [Method and mathematical formulation](docs/METHOD.md)

## Full CIFAR-10 result

| Method | Test accuracy | Mean model calls | Estimated model time |
|---|---:|---:|---:|
| Three-model ensemble | 91.93% | 3.000 | 16.559 ms |
| Sequential RL | 91.79% | 2.117 | 10.425 ms |
| Validation-selected single: EfficientNet-B0 | 89.50% | 1.000 | 8.163 ms |
| Confidence stopping rule | 90.72% | 1.310 | 6.916 ms |
| Validation-selected static subset | 91.17% | 2.000 | 11.318 ms |

RL gains 2.29 percentage points over EfficientNet-B0, at higher estimated cost. The confidence rule offers lower cost and lower accuracy.

The static subset uses ResNet18 and EfficientNet-B0. This additional audit ran after the main experiment. Validation alone selected the subset. It has no live timing measurement.

Estimated cost sums fixed model times and excludes controller overhead. Separate live measurements include the controller. Those measurements cover 128 images in one ordered pass.

The paired 95% interval for RL minus ensemble accuracy is **-0.25 to -0.03 percentage points**. It uses fixed test predictions. It does not prove accuracy equivalence or capture variation across retraining.

## Reproduce the full GPU experiment

Use the existing Modal profile, or configure your own profile. Install the runner in an isolated Python environment.

```bash
python -m pip install -r requirements-modal.txt
modal run modal_full.py::main --output-directory cifar_reproduction
```

The runner builds the pinned remote environment and downloads the public dataset and model weights. It uses an H100 GPU. It does not send local API keys into the container.

The runner refuses to replace existing output folders or `../output/Modal_Full_CIFAR_Artifacts.zip`. Preserve existing artifacts before a new run.

The verified run took 115.7 seconds inside the warmed Modal function, including checkpoint inference. Cold setup and the earlier diagnostic run add time.

The full protocol uses 40,000 images for head training, 5,000 for controller training, and 5,000 for validation. Testing uses all 10,000 official test images.

The classifiers use pinned ImageNet MobileNetV3-Small, ResNet18, and EfficientNet-B0 weights. Their feature extractors remain frozen. Each linear classification head trains for 80 epochs.

REINFORCE trains a 32-unit controller for 1,500 steps. Cost weights are 0, 0.1, and 0.3, with seeds 7, 19, and 31.

Validation chooses a policy within one percentage point of ensemble accuracy. It then minimizes estimated cost, followed by negative log likelihood. The selected policy uses cost weight 0.1 and seed 31.

Read the [execution manifest](cifar_full_results/execution_manifest.json) for software versions, hardware, commands, and source hashes. The [precision repair](docs/H100_PRECISION_FIX.md) explains the H100 consistency failure and verified fix.

## Run saved inference or validate artifacts

Install the inference dependencies in a compatible PyTorch environment:

```bash
python -m pip install -r requirements-cifar.txt
python cifar_demo.py --artifacts cifar_full_results --index 0
python cifar_demo.py --artifacts cifar_full_results --image example.jpg --device cpu
```

TorchVision downloads the pinned backbone weights. The repository supplies the trained heads and controller weights.

Run the artifact checks without a GPU:

```bash
python -m pip install -r tests/requirements.txt
python -m unittest discover -v
python scripts/validate_cifar_results.py --artifacts cifar_results
python scripts/validate_cifar_results.py --artifacts cifar_full_results
```

To run the full experiment on your own GPU:

```bash
python cifar_experiment.py --output cifar_reproduction
```

This command writes generated files into the output folder. Use a new folder to preserve the delivered results.

## Earlier experiments

The [digits results](docs/RESULTS.md) and [reduced CIFAR results](docs/CIFAR_RESULTS.md) remain separate historical evidence. The original digits slides are also retained.

The [executed Colab notebook](notebooks/CIFAR10_Executed.ipynb) records the reduced T4 run. The [Colab starter notebook](notebooks/CIFAR10_Colab.ipynb) contains its own source snapshot.

To run the saved digits demonstration:

```bash
python -m pip install -r requirements.txt
python demo.py --index 25
python demo.py --index 187
```

To retrain the digits pilot, run `python experiment.py`. This replaces its generated results and models.

## Repository map

| Path | Purpose |
|---|---|
| `cifar_experiment.py`, `cifar_demo.py` | Full CIFAR training and actual conditional inference |
| `modal_full.py` | H100 execution and artifact retrieval |
| `cifar_full_results/` | Full metrics, trained heads, policy, splits, and execution evidence |
| `cifar_results/` | Historical reduced CIFAR artifacts |
| `experiment.py`, `demo.py`, `results/`, `models/` | Historical digits pilot |
| `scripts/`, `tests/`, `test_controller.py` | Analysis, artifact checks, and behavioral tests |
| `docs/` | Method, results, and instructor responses |
| `presentation/` | Final slides, script, reports, and historical presentations |
| `proposal/` | Latest supplied proposal |

## Scope and limits

- The completed full run uses frozen features, not backbone fine-tuning.
- The study uses one data split and three controller seeds per cost weight.
- The reward charges unequal measured model costs. It excludes controller overhead.
- Live timing includes the controller, but uses only one ordered pass on 128 images.
- The controller averages queried predictions. It has no hard latency budget.
- Cached predictions support training. Actual inference skips unselected models.
- The static-subset comparison is an additional analysis after the main run.
- Repeated splits, matched-budget comparisons, and stronger stopping baselines remain useful follow-up work.
- The project measures image classification. It measures no LLM speedup.

Only load serialized model files from a trusted source.

Team: Khiem Tran, Ram Iyer, Anubhab LNU, and Ritvik Sharma.

## References

- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [TorchVision models](https://docs.pytorch.org/vision/stable/models.html)
- [REINFORCE: Williams, 1992](https://doi.org/10.1007/BF00992696)
- [Deep ensembles, 2017](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)
- [LLM connections and primary sources](docs/LLM_CONNECTIONS.md)
