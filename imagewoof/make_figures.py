"""Export research figures from the verified predictions."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
s=json.loads((ROOT/'results/combined_summary.json').read_text())
assert json.loads((ROOT/'results/independent_artifact_validation.json').read_text())['status']=='PASS'
out=ROOT/'figures';out.mkdir(exist_ok=True)
names=['Adaptive RL','Confidence cascade','Dense UQ gate','Single EfficientNetB0']
labels=['RL controller','Confidence cascade','Dense UQ gate','EfficientNet alone']
colors=['#0f766e','#d97706','#315dcc','#8344bd']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
for ax,split,title in zip(axes,['test','confirm'],['Historical test (800 images)','New confirmation (600 images)']):
 rows={r['method']:r for r in s['adaptive'][split]}
 ax.axvline(63,color='#6b7280',ls='--',lw=1,label='37% saving target')
 for name,label,color in zip(names,labels,colors):
  r=rows[name];ax.scatter(100*r['cost_fraction'],100*r['accuracy'],s=85,color=color,label=label,zorder=3)
 ax.set(xlim=(35,105),ylim=(93.9,95.1),xlabel='Estimated model time (% of dense)',title=title)
 ax.grid(alpha=.18)
axes[0].set_ylabel('Accuracy (%)')
handles,legends=axes[1].get_legend_handles_labels()
fig.legend(handles,legends,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.03))
fig.subplots_adjust(bottom=.26,left=.08,right=.98,top=.88,wspace=.12)
for suffix in ['png','pdf']:fig.savefig(out/f'accuracy_cost.{suffix}',bbox_inches='tight')
plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.6))
pred=np.load(ROOT/'results/confirm_adaptive_predictions.npz');y=pred['labels'];coverage=np.arange(1,len(y)+1)/len(y)
for name,label,color in zip(names,labels,colors):
 idx=s['adaptive']['method_indices'][name];p=pred[f'p_{idx}'];order=np.argsort(-p.max(1),kind='stable');wrong=p.argmax(1)!=y
 risk=np.cumsum(wrong[order])/np.arange(1,len(y)+1)
 ax.plot(coverage*100,risk*100,color=color,label=label,lw=1.7)
ax.set(xlim=(0,100),ylim=(0,6),xlabel='Predictions retained, from most confident (%)',ylabel='Errors among retained predictions (%)',title='Reliability on 600 new confirmation images')
ax.grid(alpha=.18);ax.legend(frameon=False,loc='upper left');fig.tight_layout()
for suffix in ['png','pdf']:fig.savefig(out/f'risk_coverage.{suffix}',bbox_inches='tight')
plt.close(fig)
print('Exported four figure files to',out)
