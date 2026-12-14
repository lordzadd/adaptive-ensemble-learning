"""Describe paired live latency without changing model selection."""
from pathlib import Path
import csv
import json
import numpy as np
ROOT = Path(__file__).resolve().parent
samples = list(csv.DictReader((ROOT/'results/live_timing_samples.csv').open()))
methods = sorted({r['method'] for r in samples})
values = {}
for method in methods:
    matrix = np.full((128,3), np.nan)
    for row in samples:
        if row['method'] == method:
            i, repeat = int(row['image']), int(row['repeat'])
            assert np.isnan(matrix[i,repeat]), 'Duplicate live measurement'
            matrix[i,repeat] = float(row['ms'])
    assert np.isfinite(matrix).all() and np.all(matrix > 0)
    values[method] = matrix.mean(1)
rng = np.random.default_rng(20261208)
indices = rng.integers(0,128,(3000,128))
reference = values['Dense UQ gate']
result = {'n_images':128,'repeats_per_image':3,'resamples':3000,'seed':20261208,
          'definition':'One minus ratio of arithmetic mean elapsed times.',
          'bootstrap':'Paired resampling of images after averaging their three repeats.',
          'boundary':'One device and one execution session. Intervals do not cover hardware or session variation.',
          'methods':{}}
for method, array in values.items():
    draws = 1-array[indices].mean(1)/reference[indices].mean(1)
    result['methods'][method] = {'mean_ms':float(array.mean()),
                               'reduction_vs_dense':float(1-array.mean()/reference.mean()),
                               'paired_image_bootstrap_95ci':np.quantile(draws,[.025,.975]).tolist()}
(ROOT/'results/latency_comparison.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
