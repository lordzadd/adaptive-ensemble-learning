"""Run the combined Imagewoof reliability and adaptive-computation study."""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
app = modal.App('combined-imagewoof-uq-adaptive')
cache = modal.Volume.from_name('adaptive-ensemble-cifar-cache', create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.13')
         .uv_pip_install('torch==2.14.1', 'torchvision==0.29.1', 'numpy==2.5.5',
                         'pandas==3.1.2', 'scikit-learn==1.9.1', 'scipy==1.18.1',
                         'joblib==1.6.0', 'threadpoolctl==3.8.0')
         .uv_pip_install('matplotlib', 'ipython', 'tqdm')
         .env({'TORCH_HOME':'/cache/torch', 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'4',
               'COMBINED_CACHE_ROOT':'/cache/imagewoof_ieee_v1', 'MPLBACKEND':'Agg'})
         .add_local_file(ROOT/'run_combined.py', '/work/run_combined.py')
         .add_local_file(ROOT/'adaptive_policy.py', '/work/adaptive_policy.py')
         .add_local_file(ROOT/'test_adaptive_policy.py', '/work/test_adaptive_policy.py')
         .add_local_file(ROOT/'source_notebook.ipynb', '/work/source_notebook.ipynb'))


@app.function(image=image, gpu='H100', cpu=12, memory=32768, timeout=3600, volumes={'/cache':cache})
def experiment(run_id: str):
    import hashlib, io, json, os, platform, runpy, sys, time, unittest, zipfile
    import torch, torchvision
    os.chdir('/work'); sys.path.insert(0, '/work')
    assert '/' not in run_id and '..' not in run_id
    destination = Path('/cache/combined_runs')/run_id
    if destination.exists(): raise RuntimeError('Run path already exists; inspect before starting again.')
    destination.mkdir(parents=True)
    started = time.time()
    suite = unittest.defaultTestLoader.discover('/work', pattern='test_adaptive_policy.py')
    tested = unittest.TextTestRunner(verbosity=2).run(suite)
    if not tested.wasSuccessful(): raise RuntimeError('Adaptive behavior tests failed.')
    names = ['run_combined.py','adaptive_policy.py','test_adaptive_policy.py','source_notebook.ipynb']
    hashes = {name:hashlib.sha256(Path('/work',name).read_bytes()).hexdigest() for name in names}
    sys.argv = ['run_combined.py','--output',str(destination)]
    runpy.run_path('/work/run_combined.py', run_name='__main__')
    manifest = {'status':'completed','provider':'Modal','gpu':torch.cuda.get_device_name(0),
                'torch':torch.__version__,'torchvision':torchvision.__version__,'python':platform.python_version(),
                'source_sha256':hashes,'started_epoch':started,'finished_epoch':time.time(),
                'wall_seconds':time.time()-started,'precision':'IEEE float32',
                'behavior_tests_run':tested.testsRun,'behavior_tests_passed':True,
                'modal_task_id':os.environ.get('MODAL_TASK_ID')}
    (destination/'execution_manifest.json').write_text(json.dumps(manifest,indent=2))
    for name in names:
        if name.endswith('.py'): (destination/('executed_'+name)).write_bytes(Path('/work',name).read_bytes())
    cache.commit()
    result=io.BytesIO()
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(destination.rglob('*')):
            if p.is_file(): archive.write(p,'results/'+str(p.relative_to(destination)))
    return result.getvalue()


@app.local_entrypoint()
def main(run_id: str):
    import io,json,zipfile
    target=ROOT/'results'
    if target.exists(): raise RuntimeError('Local results already exist. Preserve them before another run.')
    payload=experiment.remote(run_id)
    archive_path=ROOT/'Combined_Modal_Artifacts.zip'
    archive_path.write_bytes(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.testzip() is None
        for item in archive.infolist():
            p=Path(item.filename)
            if p.is_absolute() or '..' in p.parts or p.parts[0]!='results': raise RuntimeError('Unsafe archive path.')
            destination=ROOT/p; destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(archive.read(item))
    print(json.dumps({'results':str(target),'archive':str(archive_path),'bytes':len(payload)}))
