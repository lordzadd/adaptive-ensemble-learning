# Answers to the six feedback questions

Response to feedback on the latest supplied proposal, _ML_proposal_-1.pdf.

The feedback identifies valid gaps. The corrected formulation below resolves the inference-order and stopping issues. The delivered code implements a measured digits pilot.

Large pretrained-model experiments, heterogeneous-cost training, and broader ablations remain future work. No result below comes from the unrelated DoorDash repository.

## 1. Does the original controller already pay the full cost?

Yes. Equations (3)-(5) require all model probabilities before the selection decision. That formulation cannot save base-model inference cost. Sparse weights only reduce the final combination step.

The revised controller observes only predictions from queried models. Unqueried probability slots contain zeros and have an explicit missing-model mask. Entropy uses observed probabilities. Disagreement compares only observed classifiers.

The episode begins with one designated classifier. Its cost counts toward the total. A later query executes one unused model. STOP returns the current aggregate.

Offline training can cache frozen-model predictions. The environment still hides unqueried cache entries. At inference, the lazy execution path computes only the selected models.

Implemented evidence: a unit test changes every hidden prediction and confirms that the state stays identical. Another test makes skipped models raise an error. Early stopping never calls them. The actual lazy path matches the cached simulator on 120 test images across three runs.

## 2. Is this sequential RL, or a contextual bandit?

The original formulation is a single decision from complete model outputs. It more closely describes stochastic aggregation or contextual gating. Sequential RL needs explicit actions, observations, transitions, and termination.

Let x be the fixed image. Let S_t contain the models already queried. Let O_t contain their indexed probability vectors. Let b_t be the remaining budget.

The environment state is z_t = (x, S_t, O_t, b_t). The controller observes h_t = (S_t, O_t, b_t). It does not observe unqueried outputs.

The action set contains STOP and each unused classifier j whose cost fits the remaining budget. A query returns p_j = f_j(x). The transition adds j to S_t, adds (j, p_j) to O_t, and subtracts c_j from b_t. STOP enters an absorbing terminal state.

The final distribution averages the queried probabilities in the implemented pilot. A future learned aggregation head must use only O_t. Labels enter the training reward, never the policy input.

This is a finite-horizon sequential information-acquisition problem. The hidden image and unseen outputs make a partially observed formulation natural. An arbitrary compressed state is not automatically Markov. The pilot keeps each observed vector and its mask, plus summary features.

RL is plausible when a query changes the information used to choose the next action. It is not necessarily the best method. A confidence cascade, supervised stopping rule, or a small fixed subset may perform better. The pilot compares a confidence rule and individual classifiers. Its best individual MLP exceeds the selected RL policy.

## 3. Do all classifiers have equal cost?

The proposal uses |S| / N. This is a model-call penalty and treats each classifier as one equal-cost unit. The pilot keeps this proxy explicitly. It does not claim that all architectures have equal latency.

For heterogeneous models, use the objective R = log p_S(y | x) - lambda * C_total / C_full.

Here C_total = sum of c_j over queried models + controller cost + shared preprocessing cost. C_full uses the same device, precision, batch size, and preprocessing convention.

An equivalent sequential reward charges -lambda * c_j / C_full after each query. STOP supplies log p_S(y | x). The initial classifier and all controller work must also count.

Use measured latency or energy for the deployment objective. FLOPs can provide a device-independent secondary measure. Model-call count alone cannot compare architectures fairly.

The delivered experiment measures actual end-to-end prediction latency separately, including the controller. It does not yet train with heterogeneous latency penalties or an explicit remaining-budget feature.

## 4. How can the number of selected models vary?

A fixed k does not vary with the image. Moreover, |S| = k makes the original count penalty constant. The revised sequential policy removes fixed top-k from the stopping mechanism.

The policy chooses STOP after any observed prediction. Otherwise, it selects an unused classifier. Exhausting the model set or the budget forces termination. The selected count becomes K(x) = |S_T(x)|.

If top-k remains in a future aggregation head, it selects weights among already queried models. It cannot serve as evidence of saved inference.

The selected policy uses one classifier for 274 test images, two for 78, and three for eight. Its mean is 1.261 calls. The validation demo shows both an early stop and a second-model query.

## 5. Which datasets, architectures, and data splits?

Repository update: the reduced CIFAR-10 extension completed on a Colab Tesla T4. It trains linear heads on frozen ImageNet features. This differs from the full fine-tuning plan below. The run uses 2,000 base, 800 controller, 400 validation, and 800 test images. It reaches 87.00% RL accuracy and 87.50% full-ensemble accuracy. See [verified results](CIFAR_RESULTS.md) and [execution evidence](EXECUTION.md). The full-data study remains unrun.

Completed pilot: scikit-learn digits, with 1,797 grayscale 8-by-8 images and ten classes. The classifiers are logistic regression and three MLPs: 32 hidden units, 64 hidden units, and 128 then 64 hidden units.

The base classifiers train on 898 images and then remain frozen. The policy trains on 359 different images. Validation uses 180 images. The final test uses 360 images. All splits are stratified and disjoint.

The pilot uses REINFORCE with a 32-unit hidden layer. It tests lambda values 0, 0.05, 0.15, and 0.30, with seeds 7, 19, and 31. Validation selects settings before final testing.

These classifiers are pretrained relative to the controller, but they are not externally pretrained large vision models. The slides label every result as a digits pilot.

Specified follow-up, not executed: CIFAR-10, which has 50,000 training images and 10,000 official test images. Split the training images into 40,000 base-model examples, 5,000 policy examples, and 5,000 validation examples.

Use TorchVision MobileNetV3-Small, ResNet-18, and EfficientNet-B0 with explicit, pinned ImageNet weight versions. Replace their heads with ten-class heads. Fine-tune only on the base-model split. Then freeze the models before policy training.

Follow each weight version's documented preprocessing. Include preprocessing in cost measurements. Record image resolution and model-specific transforms. Keep the official test set untouched until all settings are fixed. Repeat training with several seeds.

## 6. How should we evaluate the quality-cost trade-off?

Report accuracy versus measured cost over a sweep of lambda or hard budgets. Include all individual models and simple cascades on the same plot. Identify nondominated points rather than declaring one method best from a single average.

Compare accuracy at matched cost. Compare cost at a fixed, prespecified accuracy tolerance. Report negative log likelihood and calibration error. Include median and p95 latency, controller overhead, and the distribution of selected model counts.

Report confidence intervals and results across training seeds. Separate random training variation from test-set sampling uncertainty. The current paired bootstrap interval covers the fixed test predictions only.

Test corruptions and report model selections by class and difficulty. Remove state features or fix the query order in ablations. Add a supervised stopping baseline before claiming that reinforcement learning is necessary.

Completed evidence: the selected RL policy obtains 96.94% accuracy with 1.26 calls. Uniform averaging obtains 97.22% with four calls. Call count falls by 68.5%, while accuracy falls by 0.28 percentage points.

The paired bootstrap interval for the accuracy difference is -0.83 to 0.00 percentage points. The test has only 360 images. This interval does not prove equivalence or general superiority.

The 64-unit MLP obtains 97.50% accuracy with one call and lower measured latency. It dominates the selected RL policy on this split. The correct conclusion is that sequential execution works, while a superior RL trade-off remains unproven.

## Sources

Supplied proposal: _ML_proposal_-1.pdf, pages 1-2. Team: Khiem Tran, Ram Iyer, Anubhab LNU, Ritvik Sharma.

Digits data and documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

REINFORCE: Williams (1992), https://doi.org/10.1007/BF00992696

Deep ensembles: Lakshminarayanan, Pritzel, and Blundell (2017), https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html

Related early-exit work: Xia and Bouganis (ICCV 2023), https://arxiv.org/abs/2303.08010

CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html

Pretrained models: https://docs.pytorch.org/vision/stable/models.html

All pilot figures: adaptive_ensemble/results/summary.json and test_metrics.csv.
