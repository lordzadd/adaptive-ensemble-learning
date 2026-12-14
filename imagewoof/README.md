# Uncertainty-aware adaptive ensembles

This folder combines the team's Imagewoof study with a controller that can skip classifiers.
The original report, notebook, presentation, and CIFAR project remain separate.

## What the system does

1. Run one classifier on an image.
2. Read its answer and confidence.
3. Stop, or run another classifier.
4. Combine only the answers that exist.
5. Apply the selected method's fitted calibration.

The team provides uncertainty features, supervised weighting, and reliability measurements.
The extension adds partial-input weighting, sequential decisions, unequal costs, and actual conditional execution.
No neural-network backbone is trained again. The weighting networks and controller are trained again.

## The target

The target is at least 37% lower **estimated model time** than the dense UQ gate.
Validation accuracy must stay within one percentage point of that gate.
The selection rule is fixed in `PROTOCOL.md` and `adaptive_policy.py`.

Estimated model time excludes controller overhead. Separate live timings include that overhead.
Supported convolution and matrix-operation counts provide another measure. They are not an energy measurement.
The earlier CIFAR result does not establish an Imagewoof saving.

## Read the results

- `deliverables/`: the combined report, presentation, and speaking materials.
- `results/combined_summary.json`: all new results and measurement definitions.
- `results/execution_manifest.json`: the remote execution record and source hashes.
- `results/independent_artifact_validation.json`: checks of saved predictions, selections, and metrics.
- `results/selection.json`: decisions fixed before test scoring.
- `results/*_validation_candidates.csv`: every candidate evaluated for selection.
- `results/live_timing_samples.csv`: individual live measurements.
- `results/*_adaptive_predictions.npz`: probabilities and actual query masks.
- `results/split_paths.json`: image membership for every data role.

The historical test has 800 images. The new confirmation sample has 600 different images.
The new sample contains 60 images from each breed. Its size reflects the available unused images.
Both sets come from Imagewoof, which derives from ImageNet. Neither proves transfer to an unrelated source.

## Check saved results locally

Use Python with NumPy, SciPy, and scikit-learn installed.

```sh
python -m unittest test_adaptive_policy.py -v
python validate_results.py
```

The second command needs the completed `results` folder. It does not train models or use a GPU.

Replay one saved decision in plain text:

```sh
python demo_cached.py --split confirm --index 0 --method 'Adaptive RL'
```

This replay shows only the answers the policy requests. It does not measure live latency.

## Run the experiment on Modal

Use a Python environment with Modal installed and authenticated.
The Modal image specifies the core package versions in `modal_combined.py`.
The app uses one H100 and the existing `adaptive-ensemble-cifar-cache` volume.
Only new paths under that volume store this experiment.

```sh
modal run modal_combined.py --run-id combined-your-unique-run-id
```

Use a new folder for each local rerun. The launcher refuses to replace an existing `results` folder.
It also refuses to reuse an existing remote run ID.
The script downloads the public dataset and official classifier weights when needed.
The output archive contains the executed source, selected weights, predictions, and measurements.

The original notebook is included as `source_notebook.ipynb` for precise baseline reproduction.
`run_combined.py` extracts the relevant definitions without executing the notebook's test-reporting cells early.

## Limits

The study evaluates one dataset, one backbone set, and one masked-gate training seed.
Policy selection tests several seeds and settings against a small validation set.
Bootstrap intervals describe these fixed test samples. They do not cover model-training uncertainty.
Live latency uses 128 images, three repetitions, one H100, and batch size one.
Read the strongest single-classifier baseline before claiming that the controller adds value.

## Evidence sources

- Dataset: https://github.com/fastai/imagenette
- Profiler scope: https://docs.pytorch.org/docs/2.14/profiler.html
- Team inputs: the supplied UQ report and notebook.
- New method: `adaptive_policy.py`, `run_combined.py`, and `PROTOCOL.md`.
