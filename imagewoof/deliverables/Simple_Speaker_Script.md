# Simple speaking script

Planned length: 10 minutes, including pauses. Present slides 1–13. Keep slides 14–17 for Q&A.

Read the spoken paragraphs. Do not read the delivery cues.

## 1. Uncertainty-aware ensembles, with less work

**0:00-0:30 | 30 seconds**

*Cue: Start calmly. Outline our three linked stages as one unified team project.*

Hello everyone. Today we will share our project on combining image models reliably while doing less work. Using several models together can improve predictions, but running every model on every photo takes time. Our project progresses in three linked stages. First, we built an uncertainty-aware gate that learns how much to trust three models on dog photos. Second, we added a controller that skips models when they are not needed and tested it on a broader dataset. Third, we combined both pieces and evaluated the real tradeoffs.

## 2. Stage 1: three experts and a learned gate

**0:30-1:20 | 50 seconds**

*Cue: Point to the three named models on the left, then the gate in the middle, then the final answer.*

We start with Stage 1 on Imagewoof, a dataset of ten dog breeds. We use three frozen pretrained image models: ResNet-18, MobileNetV3-Small, and EfficientNet-B0. A simple average gives all three models equal votes on every photo. Instead, our system adds a small combining program called a gate. For each photo, the gate reads four clues from the models' answers: confidence, entropy or spread across guesses, the gap between the top two breeds, and disagreement between models. Using those clues, it picks custom trust weights for that photo. Stage 1 focused on prediction reliability, not speed.

## 3. Stage 1 results: uncertainty clues beat equal voting

**1:20-2:15 | 55 seconds**

*Cue: Point to the shorter bars (lower penalty is better), then highlight the jump on the 110 disagreement photos.*

Here is what Stage 1 found on eight hundred test dog photos. The chart shows negative log-likelihood, or NLL, which penalizes confident mistakes. Lower is better. Equal voting gets 93.50 percent accuracy and an NLL of 0.210. Adding a gate that sees only probabilities improves accuracy to 94.50 percent. Adding our four uncertainty clues reaches 94.75 percent and cuts NLL by about 28 percent to 0.152. Where do the gains come from? On the 110 photos where the three models disagree, equal voting gets 70 percent right, while our uncertainty gate jumps to 79.1 percent. One surprise: adding an extra uncertainty training loss did not beat standard training overall. We also verified post-training calibration and prediction sets, which hit about 95.6 percent coverage at a 95 percent target.

## 4. The catch: our gate ignores one model, yet runs all three

**2:15-3:00 | 45 seconds**

*Cue: Point to EfficientNet at 85.70% and MobileNet at 0.06%. Pause before the orange bottom line.*

Looking inside our trained gate reveals a big inefficiency. On average across the test photos, the gate puts 85.70 percent of its trust in EfficientNet-B0, 14.24 percent in ResNet-18, and almost zero—just 0.06 percent—in MobileNetV3-Small. Yet because the dense gate runs every model before assigning weights, all three models still run on every single photo. Even on easy photos where one model is already sure, we still pay for all three. That observation directly motivated Stage 2.

## 5. Stage 2: stop or ask another model

**3:00-3:50 | 50 seconds**

*Cue: Trace the flow from left to right. Pause at the choice to stop.*

In Stage 2, we added a small decision program called a controller. Instead of running all three models at once, it starts by running just one model and reads that answer. Then it chooses: stop now and return the answer, or ask another model and look again. Crucially, it cannot peek at models it has not run, so unused models genuinely stay off. During training, good predictions earn a reward while extra model time adds a penalty. This training method is called reinforcement learning, and it lets our system finish after one, two, or three models depending on how hard the photo looks.

## 6. Testing adaptive selection beyond dog breeds

**3:50-4:30 | 40 seconds**

*Cue: Contrast the two benchmarks briefly. Clarify that CIFAR-10 uses simple averaging.*

Stage 1 focused only on ten dog breeds. In Stage 2, we tested whether sequential model selection also helps on CIFAR-10, a broader benchmark covering ten everyday categories like cars, ships, birds, and cats. We kept the same three frozen image backbones, trained small final layers for CIFAR-10, and trained our controller on separate splits before testing on ten thousand images. Here, we simply averaged whichever models ran. This checks whether adaptive model skipping works on another task before we combine it with our uncertainty gate.

## 7. CIFAR-10: 37% less estimated model time

**4:30-5:20 | 50 seconds**

*Cue: Compare the two bars first, then read the three accuracy numbers below.*

Here is our CIFAR-10 result on ten thousand test images. If running all three models costs 100 units of estimated model time, our controller uses about 63 units—a 37 percent saving. Accuracy moves from 91.93 percent to 91.79 percent, which is 14 fewer correct photos out of ten thousand. That drop is tiny, though real in our saved results, so we do not call them identical. Notice also that the strongest single model here gets 89.50 percent, so combining models clearly helps on CIFAR-10. Keep in mind that 37 percent is estimated model time and excludes controller overhead.

## 8. Stage 3: putting both pieces together on Imagewoof

**5:20-6:05 | 45 seconds**

*Cue: Point to the two boxes and emphasize that the masked gate cannot peek at unrun models.*

In Stage 3, we brought both pieces together on the Imagewoof dog dataset. Our adaptive controller decides which models should run. Our uncertainty gate decides how much to trust the answers we actually collected. If only one model runs, we use its answer. If two run, a newly trained masked gate combines just those two answers. If all three run, we use our original full gate. We retrained the two-model gate with unrun models hidden so there is zero peeking.

## 9. Combined system: 53% less estimated model time

**6:05-6:55 | 50 seconds**

*Cue: Stress that 567 vs 568 is just one photo—do not claim higher accuracy.*

We tested our combined system on 600 fresh dog photos kept completely separate from all training and tuning. Running all three models with our dense UQ gate gets 567 out of 600 right. Our combined controller gets 568 right. One extra photo does not prove higher accuracy—the real story is the computation saving. Our controller cuts estimated model time by about 53 percent. Most photos stop after one model, some use two, and only a small share need all three. These numbers come from Imagewoof and stay separate from the CIFAR-10 test.

## 10. It also ran 48% faster in a live GPU check

**6:55-7:35 | 40 seconds**

*Cue: Explain that this measures actual execution time, overhead included.*

Estimates are helpful, so we also timed our real system running live on a GPU across 128 confirmation photos, repeated three times. Running all three models with the full gate took 12.45 milliseconds per photo on average. Our combined controller took 6.48 milliseconds, including all controller and gate overhead. That is a 48 percent drop in actual mean running time. This confirms real savings on our test GPU, though exact speedups depend on hardware.

## 11. Tradeoff 1: RL's confidence became less reliable

**7:35-8:25 | 50 seconds**

*Cue: Point to the orange bar being higher (worse), then point to the teal bar for the simple rule.*

Now let us be honest about two important tradeoffs. First, saving time with reinforcement learning made confidence scores less reliable. On the 600 fresh photos, NLL worsened from 0.155 for the full gate to 0.171 for the RL controller, meaning confident mistakes became more common. We also tested a simpler rule: run models in a fixed order and stop when confidence is high enough. That simple rule still saved about 45 percent of estimated model time—41 percent live—while keeping NLL right at 0.155, matching our full gate.

## 12. Tradeoff 2: one strong model is hard to beat

**8:25-9:10 | 45 seconds**

*Cue: Compare the two rows calmly. Point out why CIFAR-10 was different.*

The second tradeoff is comparing against a single strong model. On the 600 fresh dog photos, EfficientNet-B0 alone gets 567 correct, versus 568 for our controller. Yet EfficientNet-B0 runs faster at 5.81 milliseconds and has a better NLL score of 0.165. So on Imagewoof, where one model already dominates, adding a controller is not automatically better than picking the best single model. On CIFAR-10, where models fixed each other's mistakes more often, combining models added over two full percentage points.

## 13. Three takeaways and one clear next step

**9:10-10:00 | 50 seconds**

*Cue: Deliver the three takeaways steadily, pause, and invite questions.*

To wrap up, our project delivers three clear findings. First, in Stage 1, explicit uncertainty clues helped a small gate beat equal voting, especially when models disagreed—while an extra uncertainty loss did not help overall. Second, adding adaptive selection cut estimated model time by 37 percent on CIFAR-10 and by 53 percent—or 48 percent live—when combined with our masked gate on Imagewoof. Third, honesty matters: RL hurt confidence quality, a simpler stopping rule stayed better calibrated, and a single strong model remains a tough baseline on Imagewoof. Our next step is testing the full combined uncertainty gate on CIFAR-10. Thank you, and we are happy to take questions.
