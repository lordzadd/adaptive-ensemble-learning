# Combined uncertainty-aware aggregation and adaptive execution

This protocol is written before the new results are available.

## Question

Can sequential execution reduce estimated model time by at least 37% against the dense UQ gate, while retaining useful accuracy and reliability?

The earlier CIFAR result is separate evidence. Its 37.0% saving does not transfer automatically to Imagewoof.

## Reused and changed parts

The three frozen ImageNet classifiers and ten Imagewoof logits remain unchanged. The original supervised dense gates are reproduced from the supplied notebook. A new masked weighting gate learns to combine only queried predictions. A sequential controller decides whether to stop or request another expert. It cannot see unqueried predictions.

The first model also costs time. If all models run, the system uses the original dense UQ-feature CE gate. There is no claimed saving from merely assigning a model zero weight after executing it.

## Data roles

- Original gate training: 1,000 images from the official training portion.
- Original validation: 300 images from the official training portion.
- New controller training: 1,000 other images from the official training portion.
- Original temperature fitting: 300 images from the official validation portion.
- Original conformal calibration: 500 different images from the official validation portion.
- Historical test: 800 images already reported by the team.
- New confirmation sample: 600 unused images from the official validation portion.

The original split algorithm and seeds remain fixed. New controller and confirmation sampling use seeds 4201 and 4202. Every image path must belong to exactly one role. Imagewoof still comes from ImageNet. New confirmation images do not establish transfer to an unrelated source.

## Selection rule

Train candidate sequential policies with cost penalties 0, 0.03, 0.1, and 0.3, three random starts, and each possible initial expert. Also evaluate confidence cascades and static subsets.

A candidate meets the validation target when its estimated model-cost fraction is at most 0.63 and its accuracy is within one percentage point of the dense UQ-feature CE gate. Among eligible candidates, choose highest validation accuracy, then lowest NLL, then lowest estimated cost. Choose RL and confidence baselines separately.

If none qualifies, label the target unmet and use the stated fallback rule. Do not change thresholds after reading test results. A validation accuracy tolerance is not proof of test equivalence.

## Measurements

Measure separate single-image costs for all models on the same H100. Interleave the order across 32 training images and three repetitions. Estimated model time sums the medians for the models actually queried. This excludes controller overhead.

Also report supported convolution/matrix FLOP estimates from the PyTorch profiler. These counts omit unsupported operations and do not measure energy.

Check actual conditional execution against cached predictions on 128 new confirmation images, with probability tolerance 2e-5 and exact query-mask/order matching. Measure end-to-end latency over three repetitions, randomizing method order. These timings include the gate and controller. They remain limited to one device and a small image sample.

Report accuracy, NLL, multiclass Brier, ECE, error-detection AUROC, AURC, risk at 80% coverage, query counts, estimated model time, and FLOP estimates. Calibrate each selected method with the existing separate temperature and conformal splits. Report empirical coverage, set size, and empty sets. Use paired bootstrap intervals for fixed-test comparisons.

Keep the strongest single expert visible. A controller that meets the cost target but is no better than that expert is not evidence of a superior method.

## Evidence sources

- Supplied UQ report and executed notebook outputs.
- Existing CIFAR project, kept separate from the new Imagewoof results.
- https://github.com/fastai/imagenette
- https://docs.pytorch.org/docs/2.14/profiler.html

## Feasibility correction before training

The first attempt stops during split construction: English foxhound has only 64 unused validation images after the original roles. No expert extraction, gate training, policy selection, or test scoring occurs. The confirmation sample is therefore fixed at 60 images per class (600 total), retaining seed 4202. This correction uses class availability, not prediction outcomes.
