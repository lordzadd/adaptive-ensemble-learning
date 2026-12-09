# Historical Colab GPU execution evidence

Date: 8 December 2026, Pacific time.

This page records the earlier reduced T4 run. The completed full H100 run has a separate [report](FULL_RESULTS.md) and [execution manifest](../cifar_full_results/execution_manifest.json).

- Backend: colabctl API, standard T4 GPU.
- GPU: Tesla T4. PyTorch: 2.14.1+cu130.
- Notebook: 5 total cells, 4 code cells, 4 executed code cells, zero error outputs.
- Execution counts: 2, 3, 4, 5. Count 1 is the GPU diagnostic.
- Experiment wall time: 187.61 seconds, including dataset/model downloads.
- The exported notebook JSON exactly matches the completed working notebook.
- Trained heads, policy, splits, and metrics were recovered before cleanup through embedded notebook output.
- The API reports zero active runtimes after cleanup.
- Eight pilot regression tests pass locally. The saved CIFAR artifacts pass independent validation.
- GitHub CI passed for the first two project commits. Later CI status appears in Actions.
- Remote Drive persistence was not requested or claimed. The executed notebook is stored in this repository.

Notebook SHA-256: `b25dbb2f827ab233be269b701d291f0f4f79ac0c9d4479feb7b833f0780edc1c`

## Boundaries

This quick run uses 2,000 base, 800 controller, 400 validation, and 800 test examples. Backbones stay frozen. It does not run the full dataset or end-to-end backbone fine-tuning.

The exact executed source remains embedded in the notebook. The local CLI additionally clones CPU feature tensors to support CPU head training. This change does not affect the verified CUDA path.

Float32 softmax sums can differ from one by small rounding errors. The validator checks sums within 1e-6; scikit-learn may emit a precision warning. No notebook cell has an error output.

The saved summary lacks the full-ensemble validation accuracy. The selected row matches the validation table, but eligibility cannot be fully reconstructed from saved artifacts alone.
