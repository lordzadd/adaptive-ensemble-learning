# Historical reduced CIFAR-10 GPU run

**Historical scope: reduced-data frozen-feature experiment on the T4.**

The later full-data H100 run is complete. Read the [full results](FULL_RESULTS.md) for the current conclusion.

GPU: Tesla T4. PyTorch: 2.14.1+cu130. Experiment time: 187.6 seconds.

Split sizes: {'base': 2000, 'controller': 800, 'validation': 400, 'test': 800}.

| Method | Test accuracy | Mean calls | Estimated model cost fraction |
|---|---:|---:|---:|
| MobileNetV3-Small | 81.00% | 1.000 | 0.325 |
| ResNet18 | 82.50% | 1.000 | 0.200 |
| EfficientNet-B0 | 87.00% | 1.000 | 0.475 |
| Uniform ensemble | 87.50% | 3.000 | 1.000 |
| RL controller | 87.00% | 1.524 | 0.548 |
| Confidence rule | 84.50% | 1.326 | 0.428 |

![Measured CIFAR quality-cost comparison](../figures/cifar_tradeoff.png)

Costs use model timing on this GPU. They are hardware dependent. The cost estimate excludes policy overhead.
The separate live timing includes the controller. Its sample has only 16 images and one ordered pass.

The validation-selected classifier is EfficientNet-B0.
The selected controller uses lambda 0.3 and seed 7.

The saved notebook contains the exact executed source and output. Local CLI code also fixes a CPU-only tensor issue.
This notebook run does not establish full-dataset performance or superiority over every simpler baseline.

## Run saved inference

```bash
python cifar_demo.py --artifacts cifar_results --index 0
```

## Evidence

- [Summary](../cifar_results/summary.json)
- [Test metrics](../cifar_results/test_metrics.csv)
- [Executed notebook](../notebooks/CIFAR10_Executed.ipynb)

Backbone weights are downloaded by TorchVision. The archive stores trained heads and policy weights.
The result archive omits full-ensemble validation accuracy. Full policy eligibility cannot be independently replayed from that archive alone.
