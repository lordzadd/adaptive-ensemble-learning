# Is this a mixture of experts?

**The shared idea is conditional computation: the input helps decide which work runs. The closest LLM analogy is a model cascade.** Our controller routes an entire image between separate classifiers. A sparse mixture-of-experts (MoE) language model usually routes a token’s hidden state between blocks inside one model.

## What the controller decides

MobileNetV3-Small runs first on every image. From the predictions available so far, the controller chooses `STOP` or queries an unused classifier: ResNet18 or EfficientNet-B0. It gives each queried classifier equal weight when averaging their class probabilities. The three classifiers have frozen ImageNet backbones and separately trained CIFAR-10 heads. The controller learns afterward, with a reward that trades off the true class’s log probability against estimated model cost. See the [live prediction path and reward](../cifar_experiment.py).

## Where the LLM analogy holds

- **Model cascades and routing — closest match.** [FrugalGPT](https://arxiv.org/abs/2305.05176) scores an LLM’s answer before deciding whether to call the next model. Our controller also sees an answer before spending more. It can choose which classifier to query next and combine the predictions. [RouteLLM](https://arxiv.org/abs/2406.18665) illustrates a different decision: it chooses one of two LLMs from the prompt, before either answers.
- **Sparse MoE — which expert?** In [Mixtral](https://arxiv.org/abs/2401.04088), each layer selects two of eight feed-forward experts for each token and combines their outputs. The expert identities vary, but their count stays at two. Our `STOP` action also varies the **number** of whole classifiers that run: one, two, or three.
- **Early exit — how much work is enough?** [Confident Adaptive Language Modeling (CALM)](https://arxiv.org/abs/2207.07061) can predict the next token from an intermediate layer and skip deeper layers for that token. Our stopping decision comes between complete classifiers. It skips another pass over the image.
- **Speculative decoding — who checks the answer?** In [Leviathan et al.](https://arxiv.org/abs/2211.17192), a drafter proposes several tokens. The target model checks them together; the acceptance and correction rule preserves the target distribution. Our controller can stop without consulting another model. Its final class can differ from the full ensemble’s class.

**A current example (December 8, 2026).** The December 1 [SpecRouter preprint](https://arxiv.org/abs/2612.00644v1) combines routing with speculative decoding. It chooses a drafter by its predicted cost per token the target will commit. That distinction matters: the router chooses *how to propose tokens*, while the target still verifies them. Our router chooses *whose predictions determine the answer*.

## What the full CIFAR-10 run shows

On [10,000 official test images](../cifar_full_results/summary.json), the controller averages **2.117 calls** and reaches **91.79% accuracy**. The full ensemble reaches **91.93%** with three calls.

Estimated model time falls **37.0%**, from 16.559 to 10.425 ms per image. Accuracy falls **0.14 percentage points**. EfficientNet-B0 reaches **89.50%** at **8.163 ms** estimated.

The estimate excludes controller overhead. Separate live timing includes the controller, but covers only 128 images in one ordered pass. The backbones remain frozen.

The [full report](FULL_RESULTS.md) includes uncertainty and the additional static-subset audit. The [reduced T4 run](CIFAR_RESULTS.md) remains historical evidence. We measure no LLM speedup.

## 60-second speaking script

“Think of an image where MobileNet gives the airplane class a high probability. Our controller can stop there. On another image, it might ask a second classifier and average their predictions. That makes it most like an LLM cascade: see one answer, then decide whether another opinion is worth the cost.

“Mixtral makes a different decision. Inside each layer, it picks two experts for each token. We pick whole classifiers and can change how many run. Speculative decoding is different again: a target model checks the draft. We can stop without a check.

“In the full CIFAR run, we used 37% less estimated model time than running all three classifiers. Accuracy fell by 0.14 percentage points. Our controller was more accurate than the best single model, but cost more. These are image results, not measured LLM speedups.”
