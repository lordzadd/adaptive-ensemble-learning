"""Write a concise report from measured CIFAR output; never fill missing results."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
s = json.loads((root/'cifar_results'/'summary.json').read_text())
rows = s['test']
fig, ax = plt.subplots(figsize=(8, 4.5))
for r in rows:
    ax.scatter(r['cost_fraction'], r['accuracy']*100, s=65)
    offset = {'RL controller': (5, -16), 'EfficientNet-B0': (-40, 9), 'Uniform ensemble': (-85, 9)}.get(r['method'], (5, 6))
    ax.annotate(r['method'], (r['cost_fraction'], r['accuracy']*100), xytext=offset, textcoords='offset points', fontsize=9)
ax.set_xlim(.15, 1.08)
ax.set_ylim(80.5, 88.1)
ax.set(xlabel='Estimated model cost / full ensemble cost', ylabel='Test accuracy (%)', title='CIFAR-10: measured quick experiment')
ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(root/'figures'/'cifar_tradeoff.png', dpi=170, bbox_inches='tight')
lines = ['# CIFAR-10 GPU run', '', '**Scope: reduced-data frozen-feature experiment. The full dataset study remains unrun.**', '',
         f"GPU: {s['gpu']}. PyTorch: {s['torch']}. Experiment time: {s['seconds']:.1f} seconds.", '',
         f"Split sizes: {s['splits']}.", '',
         '| Method | Test accuracy | Mean calls | Estimated model cost fraction |', '|---|---:|---:|---:|']
for r in rows:
    lines.append(f"| {r['method']} | {100*r['accuracy']:.2f}% | {r['calls']:.3f} | {r['cost_fraction']:.3f} |")
lines += ['', '![Measured CIFAR quality-cost comparison](../figures/cifar_tradeoff.png)', '',
          'Costs use model timing on this GPU. They are hardware dependent. The cost estimate excludes policy overhead.',
          'The separate live timing includes the controller. Its sample has only 16 images and one ordered pass.', '',
          f"The validation-selected classifier is {s['validation_selected_single']}.",
          f"The selected controller uses lambda {s['selected_policy']['lambda']} and seed {s['selected_policy']['seed']}.", '',
          'The saved notebook contains the exact executed source and output. Local CLI code also fixes a CPU-only tensor issue.',
          'This notebook run does not establish full-dataset performance or superiority over every simpler baseline.', '',
          '## Run saved inference', '', '```bash', 'python cifar_demo.py --artifacts cifar_results --index 0', '```', '',
          '## Evidence', '', '- [Summary](../cifar_results/summary.json)', '- [Test metrics](../cifar_results/test_metrics.csv)',
          '- [Executed notebook](../notebooks/CIFAR10_Executed.ipynb)', '',
          'Backbone weights are downloaded by TorchVision. The archive stores trained heads and policy weights.',
          'The result archive omits full-ensemble validation accuracy. Full policy eligibility cannot be independently replayed from that archive alone.', '']
(root/'docs'/'CIFAR_RESULTS.md').write_text('\n'.join(lines))
print(root/'docs'/'CIFAR_RESULTS.md')
