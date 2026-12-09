"""Run a saved policy on a validation image without evaluating unused models."""
import argparse, json
import joblib
import numpy as np
from sklearn.datasets import load_digits
from experiment import ROOT, Policy, NAMES, lazy_predict

parser=argparse.ArgumentParser()
parser.add_argument('--index',type=int,default=187,help='Dataset index, from 0 through 1796')
args=parser.parse_args()
data=load_digits()
if not 0<=args.index<len(data.target): parser.error('index must be in [0,1796]')
models=joblib.load(ROOT/'models/classifiers.joblib')
policy=Policy(0)
with np.load(ROOT/'models/policy_weights.npz') as weights:
    policy.w=[weights[f'w{i}'] for i in range(4)]
p,queried=lazy_predict(models,policy,data.data[args.index]/16)
print(json.dumps({'dataset_index':args.index,'prediction':int(p.argmax()),
 'true_label':int(data.target[args.index]),'confidence':float(p.max()),
 'queried_models':[NAMES[i] for i in queried], 'model_calls':len(queried)},indent=2))
