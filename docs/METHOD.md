# Method

The main experiment is the completed [full CIFAR-10 run](FULL_RESULTS.md). Sections marked digits describe the earlier pilot.

## Problem

A full ensemble executes every classifier for every image. An adaptive ensemble can stop when further predictions do not justify their cost.

The original proposal constructs its controller input from all classifier outputs. That input already incurs the full inference cost. The corrected method exposes only observed outputs.

## Sequential formulation

Let `x` be an image, `y` its training label, and `S_t` the set of queried classifiers. Let `O_t` contain their indexed probability vectors.

The environment contains the fixed image and all latent classifier outputs. The controller observes `O_t`, a query mask, and optional cost information.

The episode starts by executing the designated initial classifier. Its cost always counts. At each later step, the action is one of:

1. `STOP`: return the current aggregate and end the episode.
2. An unused classifier `j`: execute it and observe `p_j = f_j(x)`.

A query updates `S_(t+1) = S_t ∪ {j}` and adds `(j, p_j)` to `O_t`. A remaining budget, when implemented, decreases by `c_j`. A budget constraint must mask unaffordable actions.

Both implementations use a finite model-count horizon. Neither implements a hard latency budget. Exhausting the available classifiers ends the episode.

## Observations and aggregation

Both implementations use a state that includes the observed probability vectors, query mask, observed entropies, aggregate probabilities, aggregate entropy, disagreement, and call fraction.

Unqueried probability slots remain zero. The mask distinguishes missing predictions from observed values. Neither labels nor unqueried predictions enter the policy.

The aggregate is the uniform mean of queried probability vectors. The implementation does not learn image-specific mixture weights.

The complete observation history is sufficient for this finite sequential acquisition problem. A compressed summary alone is not automatically Markov. A partially observed formulation is appropriate because unqueried outputs remain hidden.

## Reward and training

The digits terminal reward is:

`R = log(p_S[y]) - lambda * |S| / M`

Here `M = 4`. This explicitly treats each classifier call as one equal-cost unit.

A two-layer neural policy uses a 32-unit tanh hidden layer. REINFORCE uses a moving reward baseline, Adam updates, gradient clipping, and a small entropy bonus.

The policy trains for 1,000 minibatches of 192 sampled controller examples. It evaluates four penalty values and three random seeds.

Frozen classifier predictions can be cached for training. The environment still hides every unqueried output. Deployment must use actual lazy execution to realize savings.

For a deployment objective that charges all inference work, the intended reward is:

`R = log(p_S[y]) - lambda * C_total / C_full`

`C_total` includes queried models, shared preprocessing, and controller overhead. The cost convention must match the deployment device and batch size.

## Data separation

The digits dataset has 1,797 images. Pixels divide by 16 before model training.

| Split | Images | Allowed use |
|---|---:|---|
| Base | 898 | Fit classifiers |
| Controller | 359 | Fit policy and static aggregation weights |
| Validation | 180 | Select policy settings and confidence threshold |
| Test | 360 | Final evaluation only |

The split sequence is stratified with random states 42, 43, and 44. Base models are logistic regression and three MLPs: 32, 64, and 128–64 units.

## Selection and baselines

Validation first requires accuracy within one percentage point of the uniform ensemble. It then minimizes model calls and negative log likelihood.

Baselines include all individual classifiers, uniform averaging, majority voting, learned static weights, and a confidence cascade. Majority voting breaks ties using the smallest class index.

A single initial decision that selects a fixed subset is contextual gating. Sequential RL becomes relevant when observed predictions change subsequent query and stopping decisions.

RL is a candidate method. A strong cascade or single classifier can perform better. The delivered digits results show this limitation.

## Completed full CIFAR-10 experiment

The extension uses frozen ImageNet-pretrained feature extractors with trained ten-class linear heads. Its architectures are MobileNetV3-Small, ResNet-18, and EfficientNet-B0.

This implementation differs from the earlier proposed end-to-end fine-tuning plan. It reduces training time while preserving heterogeneous classifiers and a sequential acquisition task.

Full mode assigns 40,000 training images to base heads, 5,000 to the controller, and 5,000 to validation. The official test set remains separate. Quick mode uses smaller disjoint subsets.

Report the actual mode, split sizes, device, transformations, pretrained weight versions, and measured costs from each completed run. Do not combine CIFAR metrics with the digits snapshot.

The CIFAR reward uses `C_total = sum(c_j for queried j)` and `C_full = sum(c_j for all j)`. Each fixed cost includes that model's transform, device transfer, backbone, and head. This estimate excludes controller overhead. Separate live timing includes the controller.

The full run trains heads for 80 epochs and the controller for 1,500 steps. Cost weights are 0, 0.1, and 0.3. Each uses three controller seeds.

Validation minimizes estimated model cost among policies within one percentage point of full-ensemble accuracy. Negative log likelihood breaks cost ties. The chosen policy uses weight 0.1 and seed 31.

Main comparisons include each single model, the full ensemble, and a confidence stopping rule. A later audit selects a static subset from validation predictions. It does not use test accuracy for selection.

The full experiment retains frozen backbones and one data split. It does not establish an optimal accuracy-cost frontier.
