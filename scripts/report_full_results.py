"""Create the full-run report from retrieved Modal evidence."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

root=Path(__file__).resolve().parents[1];folder=root/'cifar_full_results'
s=json.loads((folder/'summary.json').read_text());m=json.loads((folder/'execution_manifest.json').read_text())
sub=json.loads((folder/'static_subset_analysis.json').read_text())
rows=s['test']+[sub['selected_test']];r={x['method']:x for x in rows}
rl,full,single=r['RL controller'],r['Uniform ensemble'],r[s['validation_selected_single']]
ci=s['rl_minus_full_accuracy_bootstrap_95ci']
conclusion=(f"RL reaches {rl['accuracy']*100:.2f}% accuracy, versus {full['accuracy']*100:.2f}% for the three-model ensemble. "
 f"Estimated model cost falls by {100*(1-rl['cost_fraction']):.1f}%. The observed accuracy loss is {100*(full['accuracy']-rl['accuracy']):.2f} percentage points.")
tradeoff=(f"RL gains {100*(rl['accuracy']-single['accuracy']):.2f} percentage points over the validation-selected single classifier, at higher estimated cost. "
 "The confidence rule offers a cheaper operating point with lower accuracy. An additional validation-selected static subset has lower accuracy and higher estimated cost than RL.")
limits=(f"The paired 95% bootstrap interval for RL minus ensemble accuracy is {100*ci[0]:.2f} to {100*ci[1]:.2f} percentage points. "
 "This interval uses fixed test predictions. It does not establish accuracy equivalence or variation across retraining. "
 "Costs sum fixed model medians and exclude controller overhead. Live timing includes the controller but uses one ordered pass on 128 images.")
lines=['# Full CIFAR-10 results','',conclusion,'',tradeoff,'',
 f"Hardware: {s['gpu']}. Split: 40,000 head-training images, 5,000 controller images, 5,000 validation images, and all 10,000 official test images.",
 '', 'The backbones remain frozen. This run trains linear CIFAR heads and the controller. It does not fine-tune all backbone weights.', '',
 '| Method | Accuracy | Calls | Estimated ms | NLL | ECE |','|---|---:|---:|---:|---:|---:|']
for x in rows:lines.append(f"| {x['method']} | {100*x['accuracy']:.2f}% | {x['calls']:.3f} | {x['estimated_model_ms']:.3f} | {x['nll']:.3f} | {100*x['ece']:.2f}% |")
lines += ['',limits,'','## Reproducibility','',
 f"The successful run took {m['wall_seconds']:.1f} seconds inside the warmed Modal function, including checkpoint inference. Cold setup and the failed diagnostic run are additional time.",
 f"Validation selected lambda {s['selected_policy']['lambda']} and controller seed {s['selected_policy']['seed']}. Each lambda has three controller seeds.",
 'The saved validation probabilities reproduce policy and single-model selection. Saved test probabilities reproduce every reported metric.',
 'Remote source hashes match the checked-in experiment and inference code. Actual lazy predictions and masks match the cached simulator on 128 test images.',
 'The first H100 attempt failed the original consistency assertion. Explicit IEEE precision fixes the cause. The successful run retains the original tolerance.',
 '', '## Additional static-subset audit','',
 'After the main run, the analysis evaluates all seven nonempty fixed subsets. Validation alone chooses the subset under the same accuracy-tolerance rule. Its test result appears above as Static subset. No live timing was collected for this additional baseline.',
 '', '## Evidence','',
 '- [Raw summary](../cifar_full_results/summary.json)',
 '- [Execution manifest](../cifar_full_results/execution_manifest.json)',
 '- [Static-subset analysis](../cifar_full_results/static_subset_analysis.json)',
 '- [Precision repair](H100_PRECISION_FIX.md)',
 '- [LLM connections](LLM_CONNECTIONS.md)', '']
(root/'docs/FULL_RESULTS.md').write_text('\n'.join(lines))
fig,ax=plt.subplots(figsize=(8,4.2));offset={'Uniform ensemble':(-100,8),'RL controller':(-25,10),'Static subset':(5,-15),'EfficientNet-B0':(5,-15),'Confidence rule':(-35,10)}
for x in rows:
 ax.scatter(x['estimated_model_ms'],100*x['accuracy'],s=65)
 ax.annotate(x['method'],(x['estimated_model_ms'],100*x['accuracy']),xytext=offset.get(x['method'],(5,7)),textcoords='offset points',fontsize=8)
ax.set(xlabel='Estimated model time per image (ms)',ylabel='Test accuracy (%)',title='Full CIFAR-10: 10,000 test images',xlim=(2,18),ylim=(82,93.1));ax.grid(alpha=.2);fig.tight_layout()
fig.savefig(root/'figures/cifar_full_tradeoff.png',dpi=170,bbox_inches='tight')
styles=getSampleStyleSheet();story=[Paragraph('Full CIFAR-10: final results',styles['Title']),Paragraph(escape(conclusion),styles['BodyText']),Spacer(1,10)]
values=[['Method','Accuracy','Calls','Est. ms','NLL']]+[[x['method'],f"{100*x['accuracy']:.2f}%",f"{x['calls']:.2f}",f"{x['estimated_model_ms']:.2f}",f"{x['nll']:.3f}"] for x in rows]
t=Table(values,colWidths=[190,80,65,80,65]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17293f')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,-1),.3,colors.lightgrey)]))
story += [t,Spacer(1,10),Image(str(root/'figures/cifar_full_tradeoff.png'),width=490,height=257),Spacer(1,8),Paragraph(escape(tradeoff),styles['BodyText']),Spacer(1,8),Paragraph(escape(limits),styles['BodyText'])]
SimpleDocTemplate(str(root/'presentation/Full_CIFAR_Results.pdf'),pagesize=(612,792),topMargin=30,bottomMargin=30,leftMargin=45,rightMargin=45).build(story)
print(root/'docs/FULL_RESULTS.md')
