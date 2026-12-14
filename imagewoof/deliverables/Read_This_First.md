# Read this first

## The whole project in one sentence

We first learned how much to trust three models on each photo, then added a controller to skip unnecessary models and cut compute.

## Stage 1 — Uncertainty-aware weighting (Imagewoof)

Three frozen models (ResNet-18 90.1%, MobileNetV3-Small 88.3%, EfficientNet-B0 94.5%) look at 10 dog breeds. Our learned gate uses 4 uncertainty clues (confidence, entropy, top-2 margin, disagreement) to weight them. On 800 test photos, it beat equal voting (94.75% vs 93.50%, NLL down 28% to 0.152, and 79.1% vs 70.0% on the 110 hard disagreement photos). Adding an extra UQ loss did NOT beat standard training.

## The waste that motivated Stage 2

Our Stage 1 gate gave 85.70% weight to EfficientNet-B0, 14.24% to ResNet-18, and only 0.06% to MobileNetV3-Small—yet all three models still ran on every photo.

## Stage 2 — Adaptive model selection (CIFAR-10)

We built a reinforcement-learning controller that asks one model first, then decides to stop or ask another (never peeking at unrun models). On 10,000 CIFAR-10 images (using simple averaging), it cut estimated model time by 37% with a tiny accuracy dip (91.79% vs 91.93%).

## Stage 3 — Putting both together on Imagewoof

Our controller chooses which models run; our retrained masked UQ gate weights only the models that actually ran. On 600 fresh dog photos, it matched dense accuracy (568 vs 567 / 600) while cutting estimated model time by 53%—and 48% in a live H100 GPU timing check (6.48 ms vs 12.45 ms).

## Two honest tradeoffs to state clearly

(1) RL made confidence less reliable (NLL 0.171 vs 0.155), whereas a simple confidence-threshold rule saved 45% estimated time while keeping NLL at 0.155. (2) EfficientNet-B0 alone gets 567/600 in 5.81 ms (NLL 0.165), so ensembles help most when models fix each other’s mistakes (as on CIFAR-10).
