"""Additional baseline audit using saved validation and test predictions."""
from pathlib import Path
import argparse, importlib.util, itertools, json
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--artifacts',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('_subset_metrics',root/'experiment.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
s=json.loads((a.artifacts/'summary.json').read_text());cost=np.array(s['model_cost_ms'])
v=np.load(a.artifacts/'validation_probabilities.npz');t=np.load(a.artifacts/'test_probabilities.npz')
candidates=[]
for count in [1,2,3]:
 for ids in itertools.combinations(range(3),count):
  pred=v['probabilities'][:,ids,:].mean(1)
  row=core.metrics('Fixed subset',pred,v['labels'],count)
  row.update(models=list(ids),estimated_model_ms=float(cost[list(ids)].sum()),cost_fraction=float(cost[list(ids)].sum()/cost.sum()))
  candidates.append(row)
eligible=[r for r in candidates if r['accuracy']>=s['full_validation_accuracy']-.01]
selected=min(eligible,key=lambda r:(r['estimated_model_ms'],r['nll'])) if eligible else min(candidates,key=lambda r:(-r['accuracy'],r['estimated_model_ms']))
test_rows=[]
for candidate in candidates:
 ids=candidate['models'];pred=t['probabilities'][:,ids,:].mean(1)
 row=core.metrics('Static subset' if ids==selected['models'] else 'Fixed subset',pred,t['labels'],len(ids))
 row.update(models=ids,estimated_model_ms=candidate['estimated_model_ms'],cost_fraction=candidate['cost_fraction'])
 test_rows.append(row)
result={'scope':'Additional analysis after the main run; subset choice uses validation only. No live subset timing was measured.',
        'selection_rule':s['selection'],'selected_validation':selected,'selected_test':next(r for r in test_rows if r['method']=='Static subset'),
        'validation_candidates':candidates,'all_test_subsets':test_rows}
target=a.artifacts/'static_subset_analysis.json'
if target.exists():raise SystemExit('Refusing to overwrite an existing subset report.')
target.write_text(json.dumps(result,indent=2));print(json.dumps(result['selected_test']))
