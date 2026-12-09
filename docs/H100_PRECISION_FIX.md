# H100 prediction consistency

The first full-data run stopped at the existing lazy-versus-batched probability assertion. No result from that failed run is a final experiment result.

The diagnostic uses the saved heads and the same 128 test inputs. The default H100 convolution precision produced a maximum per-model probability error of 0.029202. With explicit IEEE float32, the largest per-model error fell to 0.000004461. The ensemble maximum fell from 0.009862 to 0.000001492. Both settings selected the same masks on these inputs.

The IEEE diagnostic passes the original 2e-5 absolute tolerance. The repair keeps both the probability and mask assertions. Cached and live paths also use identical float64 probability normalization. The full run restarts from head fitting with consistent precision and remeasures all costs.

The original quick experiment uses a T4. It remains separate evidence.

See the [measured diagnostic](../evidence/h100_precision_diagnostic.json). PyTorch documents batch-dependent arithmetic and precision controls in its [CUDA notes](https://docs.pytorch.org/docs/2.14/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices).
