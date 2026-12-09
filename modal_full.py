"""Run the full CIFAR-10 split on Modal and retrieve verified artifacts.

Run: modal run modal_full.py
Requires the user's existing Modal profile. No API keys enter the image.
"""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
app = modal.App('adaptive-ensemble-full-cifar')
cache = modal.Volume.from_name('adaptive-ensemble-cifar-cache', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.13')
         .uv_pip_install('torch==2.14.1', 'torchvision==0.29.1', 'numpy==2.5.5',
                         'pandas==3.1.2', 'scikit-learn==1.9.1', 'scipy==1.18.1',
                         'joblib==1.6.0', 'threadpoolctl==3.8.0')
         .env({'TORCH_HOME':'/cache/torch', 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'4'})
         .add_local_file(ROOT/'experiment.py', '/work/experiment.py')
         .add_local_file(ROOT/'cifar_experiment.py', '/work/cifar_experiment.py')
         .add_local_file(ROOT/'cifar_demo.py', '/work/cifar_demo.py'))


@app.function(image=image, gpu='H100', cpu=12, memory=32768, timeout=1800, volumes={'/cache':cache})
def train_full(run_id: str):
    import contextlib
    import hashlib
    import io
    import json
    import os
    import platform
    import runpy
    import sys
    import time
    import zipfile
    import torch
    import torchvision

    start = time.time()
    os.chdir('/work'); sys.path.insert(0, '/work')
    if '/' in run_id or '..' in run_id:
        raise ValueError('run_id must be a simple directory name')
    destination = Path('/cache/runs')/run_id
    if destination.exists():
        raise RuntimeError('The destination exists. Inspect it before starting another run.')
    destination.mkdir(parents=True)
    assert torch.cuda.is_available()
    print('Verified GPU:', torch.cuda.get_device_name(0), flush=True)
    argv = ['cifar_experiment.py', '--output', str(destination), '--data', '/cache/data',
            '--device', 'cuda', '--batch-size', '512', '--workers', '8', '--threads', '4', '--timing-images', '128']
    source_hashes = {name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
                     for name in ['experiment.py', 'cifar_experiment.py', 'cifar_demo.py']}
    sys.argv = argv
    runpy.run_path('cifar_experiment.py', run_name='__main__')
    # Test checkpoint loading and actual lazy inference before releasing the GPU.
    sys.argv = ['cifar_demo.py', '--artifacts', str(destination), '--data', '/cache/data', '--index', '0', '--device', 'cuda']
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        runpy.run_path('cifar_demo.py', run_name='__main__')
    (destination/'saved_model_demo.txt').write_text(captured.getvalue())
    manifest = {'provider':'Modal', 'gpu':torch.cuda.get_device_name(0), 'torch':torch.__version__,
                'torchvision':torchvision.__version__, 'python':platform.python_version(),
                'command':argv, 'source_sha256':source_hashes, 'started_epoch':start,
                'finished_epoch':time.time(), 'wall_seconds':time.time()-start,
                'modal_task_id':os.environ.get('MODAL_TASK_ID'), 'status':'completed', 'fp32_precision':'ieee',
                'saved_model_demo':'Checkpoint loading and actual lazy inference completed.'}
    (destination/'execution_manifest.json').write_text(json.dumps(manifest, indent=2))
    for name in source_hashes:
        (destination/('executed_'+name)).write_bytes(Path(name).read_bytes())
    cache.commit()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(destination.rglob('*')):
            if file.is_file(): archive.write(file, 'cifar_full_results/'+str(file.relative_to(destination)))
    print('Full dataset run and checkpoint demonstration completed.', flush=True)
    return buffer.getvalue()


@app.function(image=image, gpu='H100', cpu=12, memory=32768, timeout=300, volumes={'/cache':cache})
def diagnose_precision():
    import os,sys,json
    import numpy as np
    import torch
    from torchvision import datasets
    os.chdir('/work');sys.path.insert(0,'/work')
    from cifar_demo import load_artifacts
    from cifar_experiment import features, model_prediction, lazy_predict, core
    folder=Path('/cache/runs/full-20261208-01')
    device=torch.device('cuda');torch.set_num_threads(4)
    test=datasets.CIFAR10('/cache/data',train=False,download=False)
    ids=np.load(folder/'split_indices.npz')['test'][:512]
    bundle,policy=load_artifacts(folder,device)
    reports=[]
    for setting in ['default','ieee']:
        if setting=='default':
            torch.backends.fp32_precision='ieee'
            torch.backends.cuda.matmul.fp32_precision='ieee'
            torch.backends.cudnn.fp32_precision='tf32'
            torch.backends.cudnn.conv.fp32_precision='tf32'
        if setting=='ieee':
            torch.backends.fp32_precision='ieee'
            torch.backends.cuda.matmul.fp32_precision='ieee'
            torch.backends.cudnn.fp32_precision='ieee'
            torch.backends.cudnn.conv.fp32_precision='ieee'
        batches=[];model_reports=[]
        for model in bundle:
            feat=features(model,test,ids,device,512,8)
            with torch.inference_mode():batch=model['head'](feat.to(device)).softmax(1).cpu().numpy().astype(float)
            batch/=batch.sum(1,keepdims=True);batches.append(batch)
            live=np.stack([model_prediction(model,test[int(i)][0],device) for i in ids[:128]]).astype(float)
            live/=live.sum(1,keepdims=True)
            model_reports.append({'model':model['name'],'max_probability_error':float(np.max(np.abs(live-batch[:128]))),'rows_failing_existing_tolerance':sum(not np.allclose(x,y,atol=2e-5) for x,y in zip(live,batch[:128]))})
        prob=np.stack(batches,axis=1)
        expected,mask,_,_=core.rollout(policy,prob)
        errors=[];mask_errors=0
        for i,index in enumerate(ids[:128]):
            actual,used=lazy_predict(bundle,policy,test[int(index)][0],device)
            errors.append(float(np.max(np.abs(actual-expected[i]))))
            mask_errors+=int(not np.array_equal(used,mask[i]))
        reports.append({'setting':setting,'models':model_reports,'max_ensemble_error':max(errors),'mask_mismatches':mask_errors,'rows_above_2e5':sum(e>2e-5 for e in errors)})
    return reports


@app.local_entrypoint()
def diagnostic():
    import json
    result=diagnose_precision.remote()
    (ROOT.parent/'build/h100-precision-diagnostic.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


@app.local_entrypoint()
def main(run_id: str = '', output_directory: str = 'cifar_full_results'):
    import io
    import json
    import zipfile
    from datetime import datetime, timezone
    run_id = run_id or ('full-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    target = ROOT/output_directory
    archive_path = ROOT.parent/'output'/'Modal_Full_CIFAR_Artifacts.zip'
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or archive_path.exists():
        raise RuntimeError('Refusing to replace existing local full-run artifacts.')
    payload = train_full.remote(run_id)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            p = Path(name)
            if p.is_absolute() or '..' in p.parts or p.parts[0] != 'cifar_full_results':
                raise RuntimeError('Invalid archive path')
        for item in archive.infolist():
            relative = Path(item.filename).relative_to('cifar_full_results')
            destination = target/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(item))
    archive_path.write_bytes(payload)
    print(json.dumps({'artifacts':str(target), 'archive':str(archive_path), 'bytes':len(payload)}))
