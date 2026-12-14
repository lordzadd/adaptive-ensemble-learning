"""Show one saved decision trace. This is a replay, not a latency benchmark."""
from pathlib import Path
import argparse
import json
import numpy as np
from adaptive_policy import load_runtime

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--split', choices=['test', 'confirm'], default='confirm')
parser.add_argument('--index', type=int, default=0)
parser.add_argument('--method', default='Adaptive RL')
args = parser.parse_args()
runtime = load_runtime(ROOT/'results')
if args.method not in runtime.methods:
    parser.error('Choose a method from: '+', '.join(runtime.methods))
cache = np.load(ROOT/'results'/f'expert_cache_{args.split}.npz')
if not 0 <= args.index < len(cache['labels']):
    parser.error('The index is outside this split.')
names = json.loads((ROOT/'results'/'combined_summary.json').read_text())['model_names']
print('Saved prediction replay. This does not measure live running time.')
print(f'Image {args.index} from {args.split}; method: {args.method}')

def callback(j):
    answer = cache['probabilities'][args.index, j]
    print(f'Run {names[j]}: class {answer.argmax()}, confidence {answer.max():.1%}')
    return answer

p, mask, order = runtime.predict(args.method, callback)
print(f'Stop after {len(order)} classifier(s).')
print(f'Final class: {p.argmax()}; true class: {cache["labels"][args.index]}')
print(f'Final confidence before calibration: {p.max():.1%}')
print('Skipped: '+(', '.join(name for j,name in enumerate(names) if not mask[j]) or 'none'))
