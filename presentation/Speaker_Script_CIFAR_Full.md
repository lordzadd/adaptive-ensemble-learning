# Ten-minute speaker script: plain-language version

Use slides 1-12. Planned time: 10 minutes. Spoken words: 1082.

Read the main paragraphs aloud. Delivery cues are not spoken. Pause when pointing to a chart.

Use the timing windows as rehearsal targets. The exact duration depends on your speaking pace.

## 1. Adaptive Ensemble Learning (0:00–0:35)

*Delivery cue: Open conversationally.*

Does every image need three models to identify it? Our project asks whether we can use less computation without losing too much accuracy.

Think of asking one expert, then asking another only if their opinion seems useful. An ensemble is a group of models whose predictions we combine. Instead of always asking everyone, our system decides when to stop. We test that idea on images.

## 2. Selection must happen before execution (0:35–1:20)

*Delivery cue: Stress choosing before running.*

The first problem is simple: you cannot save work by choosing experts after everyone has already answered. Their time has already been spent.

Our system chooses whether to request another model before that model runs. During training, we save model results in advance to make experiments practical. But these saved results are revealed to the controller, the decision-making program, only when it requests them.

When actually predicting an image, unused models do not run. That distinction is essential to our savings claim.

## 3. Each query changes the next decision (1:20–2:15)

*Delivery cue: Use the expert analogy again if needed.*

We use three whole image classifiers: MobileNetV3-Small, ResNet18, and EfficientNet-B0. Each predicts which category an image belongs to. We always start with MobileNet.

The controller sees requested predictions, which models have run, and summaries of uncertainty and disagreement. It can request another unused classifier or choose STOP. After another answer arrives, it decides again. We average only the requested predictions, giving each equal weight.

It never sees unrequested predictions or true test labels. Reinforcement learning, or RL, learns decisions through rewards. Sequential RL fits because each new answer can change the next decision. But simpler stopping rules remain serious competitors.

## 4. The reward charges unequal model costs (2:15–3:00)

*Delivery cue: Explain the idea; do not read equations.*

How do we teach the controller when another opinion is worth getting? During training, the controller earns rewards for correct, confident predictions and pays a penalty for model time. Training labels help calculate that reward; they are not controller inputs.

The models have unequal measured costs, including image preparation and execution. We charge for MobileNet too, even though it always runs first.

STOP allows one, two, or three calls, rather than a fixed number. The penalty encourages saving work, but it does not enforce a hard deadline.

## 5. CIFAR-10 uses separate training and test roles (3:00–3:50)

*Delivery cue: Pause between the four data roles.*

We use all sixty thousand images in CIFAR-10, a dataset with ten image categories. Forty thousand train the final classification parts, five thousand train the controller, and five thousand provide validation: separate examples for choosing settings. The official ten-thousand-image test set stays separate.

Our models already learned to read images through training on ImageNet, a larger image dataset. We keep those pretrained image-reading parts unchanged. That is what frozen backbones means. We train only new final classification parts.

So full data means using every image in its assigned role, not retraining every model part.

## 6. Validation chooses the policy and baselines (3:50–4:40)

*Delivery cue: Emphasize that choices precede test scoring.*

We train nine controllers: three cost-penalty weights, with three random training starts for each weight. The weights are zero, point one, and point three.

Validation first looks for controllers within one percentage point of the full ensemble's accuracy. Among those, it prefers lower estimated cost, then better prediction probabilities to break ties. If none qualify, it chooses the most accurate.

Validation also chooses the confidence rule's stopping threshold and the strongest single model. These settings are chosen before test scoring, so test answers do not guide our choices.

## 7. RL reduces work relative to the ensemble (4:40–5:40)

*Delivery cue: Separate the accuracy result from the cost result.*

On the full test set, RL reaches 91.79 percent accuracy. The full ensemble reaches 91.93 percent. That means fourteen extra errors in ten thousand images, not equal accuracy.

RL averages 2.12 models per image and has 37.0 percent lower estimated model cost. That is not a claim of being thirty-seven percent faster: this estimate excludes controller overhead.

An extra audit, added after the main run, chose a fixed group of models using validation only. It reached 91.17 percent accuracy at 11.32 estimated milliseconds, versus RL's 10.42. RL did better on both measures against that comparison. But that does not make it universally best.

## 8. The strongest single model changes the comparison (5:40–6:35)

*Delivery cue: Point to accuracy and cost separately.*

The accuracy-cost plot shows why the comparison matters. EfficientNet alone reaches 89.50 percent accuracy and costs less than RL. RL gains 2.29 percentage points, but pays for that gain with extra computation.

The simpler confidence rule stops when a prediction is confident enough. It reaches 90.72 percent and is also cheaper than RL.

So the choice depends on what the application needs. Is extra accuracy worth extra work? Beating the full ensemble's cost does not settle that question. We need the single-model and simpler-rule comparisons too. And accuracy is not the only way to judge predictions.

## 9. Latency and probability quality are separate checks (6:35–7:20)

*Delivery cue: Clearly distinguish the small timing check from full-test quality measures.*

We checked actual elapsed time on 128 test images. This includes the controller's overhead and runs only the requested models. But it was one ordered pass, so it cannot establish a reliable deployment speed ranking.

Separately, we report probability-quality measures over all ten thousand test images. These ask whether models assign good chances to the correct answers, and whether their confidence matches how often they are wrong.

A model can sound very sure and still make mistakes. Accuracy alone misses that distinction.

## 10. STOP makes computation depend on the image (7:20–8:05)

*Delivery cue: Point across the three call-count groups.*

The call counts show that stopping really changes the work. There were 2,137 images using one model, 4,552 using two, and 3,311 using all three.

So this is not always asking the same number of experts. Some images stop after MobileNet; others receive more opinions.

On the 128-image execution check, live predictions and model choices matched the saved-results simulation within numerical tolerance. That connects our training setup to a working system that actually skips unused models. It does not remove the limits of our timing evidence.

## 11. The closest LLM analogy is a model cascade (8:05–9:15)

*Delivery cue: Pause between the three different mechanisms.*

How does this connect to large language models, or LLMs? The closest analogy is a whole-model cascade: ask one model, inspect its answer, then decide whether another is useful.

A sparse mixture of experts works differently. It selects internal expert components for tokens, the pieces of text a model processes. We select whole classifiers for whole images.

Speculative decoding is different again. A draft model proposes text, and a target model checks that draft.

SpecRouter, a December first, 2026 preprint, selects a drafter using expected useful output and cost. That connects to our question: is another model's contribution worth its cost? But these systems have different jobs and checks. Our experiment measures image classification, not any LLM speedup.

## 12. Conditional execution saves model work (9:15–10:00)

*Delivery cue: Finish with the trade-off, not a speed claim.*

The takeaway is: ask one expert, then ask another only if useful. Our system chooses before running another model and updates its decision after seeing the answer.

On this test, RL reduced estimated model cost by 37.0 percent against the ensemble, with fourteen extra errors. Against EfficientNet alone, it bought higher accuracy with more computation.

That supports conditional execution, not universal superiority. Stronger conclusions need matched-budget comparisons, repeated data splits, and more reliable timing. Costs also depend on hardware. Thank you.
