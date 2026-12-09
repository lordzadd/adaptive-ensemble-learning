"""Sequential model selection with REINFORCE. Run: python experiment.py

This is a digits pilot, not a reproduction of a large pretrained vision ensemble.
The four disjoint splits separate base training, policy training, selection and test.
"""
from pathlib import Path
import json, time, platform, warnings
import numpy as np
import pandas as pd
import joblib
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
N, C = 4, 10
NAMES = ['Logistic', 'MLP 32', 'MLP 64', 'MLP 128-64']
SOURCES = {
 'proposal':'_ML_proposal_-1.pdf, supplied by the user, pages 1-2',
 'digits':'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html',
 'reinforce':'https://doi.org/10.1007/BF00992696',
 'ensembles':'https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html',
}

def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=-1)

def state(observed, mask):
    """Only revealed predictions enter the policy; no labels or future predictions."""
    observed = observed * mask[:, :, None]
    count = mask.sum(axis=1, keepdims=True)
    mean = observed.sum(axis=1) / count
    each_h = entropy(observed) / np.log(C)
    # Generalized Jensen-Shannon divergence among queried models only.
    disagreement = (entropy(mean) - (entropy(observed) * mask).sum(1) / count[:, 0]) / np.log(C)
    return np.concatenate([observed.reshape(len(mask), -1), mask, each_h, mean,
                           entropy(mean)[:, None] / np.log(C),
                           disagreement[:, None], count / N], axis=1)

class Policy:
    def __init__(self, seed, hidden=32):
        rng = np.random.default_rng(seed)
        dim = N*C + 2*N + C + 3
        self.w = [rng.normal(0, .12, (dim, hidden)), np.zeros(hidden),
                  rng.normal(0, .06, (hidden, N)), np.zeros(N)]
        self.m = [np.zeros_like(x) for x in self.w]
        self.v = [np.zeros_like(x) for x in self.w]
        self.step = 0

    def forward(self, x, mask):
        h = np.tanh(x @ self.w[0] + self.w[1])
        logits = h @ self.w[2] + self.w[3]
        # Action zero means STOP. Actions 1..3 query those classifiers.
        invalid = mask.astype(bool).copy(); invalid[:, 0] = False
        logits[invalid] = -1e9
        q = np.exp(logits - logits.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        return h, q

    def update(self, grads, lr=.002):
        self.step += 1
        norm = np.sqrt(sum((g*g).sum() for g in grads))
        for i, g in enumerate(grads):
            g *= min(1, 5 / (norm + 1e-12))
            self.m[i] = .9*self.m[i] + .1*g
            self.v[i] = .999*self.v[i] + .001*g*g
            self.w[i] += lr*(self.m[i]/(1-.9**self.step))/(np.sqrt(self.v[i]/(1-.999**self.step))+1e-8)

def rollout(policy, probabilities, rng=None, sample=False):
    b = len(probabilities)
    observed = np.zeros_like(probabilities)
    mask = np.zeros((b, N)); mask[:, 0] = 1
    observed[:, 0] = probabilities[:, 0]
    active = np.ones(b, dtype=bool)
    traces = []; orders = [[0] for _ in range(b)]
    for _ in range(N-1):
        ids = np.flatnonzero(active)
        if len(ids) == 0: break
        x = state(observed[ids], mask[ids]); h, q = policy.forward(x, mask[ids])
        actions = (np.sum(rng.random((len(ids),1)) > np.cumsum(q,axis=1),axis=1)
                   if sample else q.argmax(1))
        traces.append((ids, x, h, q, actions))
        stop = actions == 0; active[ids[stop]] = False
        selected_ids = ids[~stop]; selected_actions = actions[~stop]
        assert not np.any(mask[selected_ids, selected_actions])
        observed[selected_ids, selected_actions] = probabilities[selected_ids, selected_actions]
        mask[selected_ids, selected_actions] = 1
        for ix, act in zip(selected_ids, selected_actions): orders[ix].append(int(act))
    output = observed.sum(1) / mask.sum(1)[:, None]
    return output, mask, traces, orders

def fit_policy(prob, y, lam, seed, steps=1000):
    rng = np.random.default_rng(seed)
    policy = Policy(seed)
    history = []; baseline = -.3
    for t in range(steps):
        ix = rng.integers(0, len(y), 192)
        p, mask, traces, _ = rollout(policy, prob[ix], rng, sample=True)
        reward = np.log(np.clip(p[np.arange(len(ix)), y[ix]],1e-8,1)) - lam*mask.sum(1)/N
        advantage = reward - baseline
        baseline = .95*baseline + .05*reward.mean()
        grads = [np.zeros_like(w) for w in policy.w]
        for ids,x,h,q,actions in traces:
            delta = -q.copy(); delta[np.arange(len(ids)), actions] += 1
            delta *= advantage[ids,None]
            # Small entropy bonus prevents premature deterministic collapse.
            lq = np.log(np.clip(q,1e-12,1))
            delta += .005 * (-q*(lq + entropy(q)[:,None]))
            delta /= len(ix)
            grads[2] += h.T@delta; grads[3] += delta.sum(0)
            dh = (delta@policy.w[2].T)*(1-h*h)
            grads[0] += x.T@dh; grads[1] += dh.sum(0)
        policy.update(grads)
        if t%100 == 0:
            history.append({'step':t,'reward':float(reward.mean()),'calls':float(mask.sum(1).mean())})
    return policy, history

def ece(p,y):
    conf=p.max(1); correct=p.argmax(1)==y; value=0.
    for k in range(10):
        use=(conf>=k/10)&((conf<(k+1)/10) if k<9 else (conf<=1))
        if use.any(): value += use.mean()*abs(correct[use].mean()-conf[use].mean())
    return float(value)

def metrics(name,p,y,calls):
    return {'method':name, 'accuracy':float(accuracy_score(y,p.argmax(1))),
            'nll':float(log_loss(y,p,labels=np.arange(C))), 'ece':ece(p,y),
            'calls':float(np.mean(calls)), 'count':len(y)}

def confidence_policy(p, threshold):
    # Fixed order is selected independently of final test labels.
    mask=np.zeros(p.shape[:2]); mask[:,0]=1
    output=p[:,0].copy()
    for model in [3,2,1]:
        need=output.max(1)<threshold
        mask[need,model]=1
        output=(p*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
    return output,mask

def lazy_predict(models, policy, x):
    """Real inference: run only queried classifiers; no full prediction cache."""
    obs=np.zeros((1,N,C)); mask=np.zeros((1,N)); order=[0]
    obs[0,0]=models[0].predict_proba(x.reshape(1,-1))[0];mask[0,0]=1
    for _ in range(N-1):
        _,q=policy.forward(state(obs,mask),mask); action=int(q.argmax(1)[0])
        if action==0:break
        assert not mask[0,action]
        obs[0,action]=models[action].predict_proba(x.reshape(1,-1))[0]
        mask[0,action]=1;order.append(action)
    return obs.sum(1)[0]/mask.sum(),order

def lazy_confidence(models, x, threshold):
    outputs=[models[0].predict_proba(x.reshape(1,-1))[0]]
    for model in [3,2,1]:
        if np.mean(outputs,axis=0).max()>=threshold: break
        outputs.append(models[model].predict_proba(x.reshape(1,-1))[0])
    return np.mean(outputs,axis=0)

def main():
    started=time.time()
    for d in ['results','figures','models']: (ROOT/d).mkdir(exist_ok=True)
    ds=load_digits(); X=ds.data.astype(float)/16.;y=ds.target
    base,rest=train_test_split(np.arange(len(y)),test_size=.5,random_state=42,stratify=y)
    ctrl,rest=train_test_split(rest,test_size=.6,random_state=43,stratify=y[rest])
    val,test=train_test_split(rest,test_size=2/3,random_state=44,stratify=y[rest])
    splits={'base':base,'controller':ctrl,'validation':val,'test':test}
    all_idx=np.concatenate(list(splits.values()))
    assert len(np.unique(all_idx))==len(y)
    np.savez(ROOT/'results/split_indices.npz',**splits)
    classifiers=[LogisticRegression(C=1,max_iter=1500),
        MLPClassifier(hidden_layer_sizes=(32,),activation='tanh',alpha=.01,max_iter=500,random_state=1),
        MLPClassifier(hidden_layer_sizes=(64,),alpha=.01,max_iter=500,random_state=2),
        MLPClassifier(hidden_layer_sizes=(128,64),alpha=.01,max_iter=500,random_state=3)]
    for name,model in zip(NAMES,classifiers):
        before=time.time();model.fit(X[base],y[base]);print('base fit',name,round(time.time()-before,2),flush=True)
    joblib.dump(classifiers,ROOT/'models/classifiers.joblib')
    probs={key:np.stack([m.predict_proba(X[ix]) for m in classifiers],axis=1) for key,ix in splits.items() if key!='base'}
    # Learned static weights use controller training labels, never validation/test labels.
    cp=probs['controller'];cy=y[ctrl]
    def loss(w): return -np.log(np.clip((cp*w[None,:,None]).sum(1)[np.arange(len(cy)),cy],1e-8,1)).mean()
    opt=minimize(loss,np.full(N,1/N),bounds=[(0,1)]*N,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP')
    assert opt.success
    weights=opt.x
    vp=probs['validation'];vy=y[val]
    full_val=accuracy_score(vy,vp.mean(1).argmax(1))
    candidates=[]; policies=[];histories=[]
    for lam in [0.,.05,.15,.30]:
        for seed in [7,19,31]:
            policy,hist=fit_policy(cp,cy,lam,seed)
            pp,mm,_,_=rollout(policy,vp)
            row=metrics('RL',pp,vy,mm.sum(1));row.update({'lambda':lam,'seed':seed})
            candidates.append(row);policies.append(policy);histories.append(hist)
            print('policy',row,flush=True)
    eligible=[i for i,r in enumerate(candidates) if r['accuracy']>=full_val-.01]
    if eligible:
        chosen=min(eligible,key=lambda i:(candidates[i]['calls'],candidates[i]['nll']))
    else:
        chosen=min(range(len(candidates)),key=lambda i:(-candidates[i]['accuracy'],candidates[i]['calls']))
    policy=policies[chosen];sel=candidates[chosen]
    np.savez(ROOT/'models/policy_weights.npz', **{f'w{i}':w for i,w in enumerate(policy.w)})
    threshold_rows=[]
    for threshold in np.linspace(.5,.99,50):
        pp,mm=confidence_policy(vp,threshold);r=metrics('Confidence',pp,vy,mm.sum(1));r['threshold']=float(threshold);threshold_rows.append(r)
    acceptable=[r for r in threshold_rows if r['accuracy']>=full_val-.01]
    heuristic=min(acceptable or threshold_rows,key=lambda r:(r['calls'],-r['accuracy']))
    # All choices are frozen before evaluating this final test split.
    tp=probs['test'];ty=y[test];out,mask,_,orders=rollout(policy,tp)
    full=tp.mean(1);static=(tp*weights[None,:,None]).sum(1)
    hp,hm=confidence_policy(tp,heuristic['threshold'])
    votes=np.eye(C)[tp.argmax(2)].mean(1)
    results=[metrics(name,tp[:,j],ty,1) for j,name in enumerate(NAMES)]
    results += [metrics('Majority vote',votes,ty,N), metrics('Uniform ensemble',full,ty,N),
                metrics('Learned weights',static,ty,N),metrics('Confidence rule',hp,ty,hm.sum(1)),
                metrics('RL controller',out,ty,mask.sum(1))]
    sensitivity=[]
    for lam in [0.,.05,.15,.30]:
        subset=[i for i,r in enumerate(candidates) if r['lambda']==lam]
        ok=[i for i in subset if candidates[i]['accuracy']>=full_val-.01]
        i=min(ok or subset,key=lambda i:(candidates[i]['calls'],candidates[i]['nll']))
        pp,mm,_,_=rollout(policies[i],tp);r=metrics('RL',pp,ty,mm.sum(1));r.update({'lambda':lam,'seed':candidates[i]['seed']});sensitivity.append(r)
    rng=np.random.default_rng(2026)
    boot=rng.integers(0,len(ty),(3000,len(ty)))
    differences=(out.argmax(1)==ty).astype(float)-(full.argmax(1)==ty).astype(float)
    diff_ci=np.quantile(differences[boot].mean(1),[.025,.975]).tolist()
    acc_ci=np.quantile((out.argmax(1)==ty)[boot].mean(1),[.025,.975]).tolist()
    corrupt={}
    corrupt_x={'Gaussian noise (sigma=0.15)':np.clip(X[test]+rng.normal(0,.15,X[test].shape),0,1),
               'Gaussian blur (sigma=0.6)':np.stack([gaussian_filter(z.reshape(8,8),.6).reshape(-1) for z in X[test]])}
    for condition,xx in corrupt_x.items():
        pp=np.stack([m.predict_proba(xx) for m in classifiers],axis=1)
        rp,rm,_,_=rollout(policy,pp);hh,hm2=confidence_policy(pp,heuristic['threshold'])
        corrupt[condition]=[metrics('Uniform ensemble',pp.mean(1),ty,N),metrics('Confidence rule',hh,ty,hm2.sum(1)),metrics('RL controller',rp,ty,rm.sum(1))]
    # End-to-end, single-image measurements. Include the controller overhead.
    times={'Uniform ensemble':[],'RL controller':[],'Confidence rule':[],**{n:[] for n in NAMES}}
    for xx in X[test[:10]]: lazy_predict(classifiers,policy,xx)
    for repeat in range(3):
        for i in test[:120]:
            st=time.perf_counter();pfull=np.mean([m.predict_proba(X[i:i+1])[0] for m in classifiers],axis=0)
            times['Uniform ensemble'].append((time.perf_counter()-st)*1000)
            st=time.perf_counter();p_lazy,order=lazy_predict(classifiers,policy,X[i]);times['RL controller'].append((time.perf_counter()-st)*1000)
            j=int(np.flatnonzero(test==i)[0]);assert np.allclose(p_lazy,out[j],atol=1e-10);assert order==orders[j]
            st=time.perf_counter();lazy_confidence(classifiers,X[i],heuristic['threshold']);times['Confidence rule'].append((time.perf_counter()-st)*1000)
            for name,model in zip(NAMES,classifiers):
                st=time.perf_counter();model.predict_proba(X[i:i+1]);times[name].append((time.perf_counter()-st)*1000)
    timing={k:{'median_ms':float(np.median(v)),'p95_ms':float(np.quantile(v,.95)),'n':len(v)} for k,v in times.items()}
    # These demonstrations use validation images, not cherry-picked final test examples.
    vout,vmask,_,vorders=rollout(policy,vp)
    demo=[]
    for label,condition in [('early_stop',vmask.sum(1)==1),('consult_more',vmask.sum(1)>1)]:
        indices=np.flatnonzero(condition & (vout.argmax(1)==vy))
        if not len(indices): indices=np.flatnonzero(condition)
        if len(indices):
            i=int(indices[0]);demo.append({'kind':label,'dataset_index':int(val[i]),'label':int(vy[i]),'prediction':int(vout[i].argmax()),'confidence':float(vout[i].max()),'models':[NAMES[j] for j in vorders[i]],'pixels':ds.images[val[i]].tolist()})
    # Invariant: values in unqueried slots cannot influence the state or action.
    ob=np.zeros((2,N,C));ob[:,0]=tp[:2,0];mk=np.zeros((2,N));mk[:,0]=1
    changed=ob.copy();changed[:,1:]=rng.random((2,N-1,C))
    assert np.array_equal(state(ob,mk),state(changed,mk))
    pd.DataFrame(results).to_csv(ROOT/'results/test_metrics.csv',index=False)
    pd.DataFrame(candidates).to_csv(ROOT/'results/validation_candidates.csv',index=False)
    predictions=pd.DataFrame({'dataset_index':test,'label':ty,'rl_prediction':out.argmax(1),'full_prediction':full.argmax(1),'calls':mask.sum(1),'queried_models':[';'.join(NAMES[j] for j in o) for o in orders]})
    predictions.to_csv(ROOT/'results/test_predictions.csv',index=False)
    summary={'dataset':'scikit-learn handwritten digits','samples':len(y),'features':64,'classes':10,
      'splits':{k:len(v) for k,v in splits.items()},'models':NAMES,'selected':sel,'selection_rule':'Validation accuracy within 1 percentage point of uniform ensemble, then minimum mean calls, then minimum NLL.',
      'full_validation_accuracy':float(full_val),'heuristic':heuristic,'static_weights':weights.tolist(),
      'test':results,'sensitivity':sensitivity,'corruptions':corrupt,'timing':timing,
      'call_histogram':{str(k):int((mask.sum(1)==k).sum()) for k in range(1,N+1)},
      'rl_accuracy_bootstrap_95ci':acc_ci,'rl_minus_full_accuracy_bootstrap_95ci':diff_ci,
      'demo':demo,'sources':SOURCES,'hardware':platform.platform()+' '+platform.machine(),
      'seed_scope':'One stratified data split, three controller seeds per lambda. No writer-disjoint split.',
      'checks':['All four splits are disjoint.','Unused predictions cannot change the state.','Query masks prevent duplicate calls.','Lazy predictions match the cached simulator on 120 test images across three runs.'],
      'seconds':time.time()-started}
    (ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2))
    (ROOT/'results/training_history.json').write_text(json.dumps(histories[chosen],indent=2))
    np.savez_compressed(ROOT/'results/test_probabilities.npz',probabilities=tp,rl=out,labels=ty,mask=mask)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
