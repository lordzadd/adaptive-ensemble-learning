"""Build a self-contained notebook without GitHub credentials or runtime file loss."""
from pathlib import Path
import argparse
import json
import nbformat as nbf

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=root/'notebooks'/'CIFAR10_Colab.ipynb')
args = parser.parse_args()
sources = {name: (root/name).read_text() for name in ['experiment.py', 'cifar_experiment.py']}
nb = nbf.v4.new_notebook()
nb.metadata.update(kernelspec={'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, accelerator='GPU')
nb.cells = [
 nbf.v4.new_markdown_cell('''# Adaptive ensemble learning — CIFAR-10\n\nThis notebook runs a small, real GPU experiment. It uses frozen ImageNet backbones and trains CIFAR-10 heads. It does not claim full fine-tuning. The quick split is separate from the full research protocol. Select a GPU runtime. Each code cell must finish. Outputs include a portable archive before runtime cleanup. No GitHub token is needed.'''),
 nbf.v4.new_code_cell('''import sys, subprocess, time, platform\nimport torch, torchvision\nassert torch.cuda.is_available(), "A GPU runtime is required."\nprint({"python":sys.version, "torch":torch.__version__, "torchvision":torchvision.__version__, "gpu":torch.cuda.get_device_name(0)})\nsubprocess.run([sys.executable, "-m", "pip", "-q", "install", "scikit-learn", "pandas", "scipy", "joblib", "threadpoolctl"], check=True)\nrun_started = time.time()'''),
 nbf.v4.new_code_cell('from pathlib import Path\nimport os\nwork = Path("/content/adaptive_ensemble_run")\nwork.mkdir(parents=True, exist_ok=True)\nsources = '+repr(sources)+'\nfor name, source in sources.items():\n    (work/name).write_text(source)\nos.chdir(work)\nprint("Source files prepared:", sorted(sources))'),
 nbf.v4.new_code_cell('''import runpy, sys\nsys.path.insert(0, str(work))\nsys.argv = ["cifar_experiment.py", "--quick", "--output", "cifar_results"]\nrunpy.run_path("cifar_experiment.py", run_name="__main__")\nprint("Experiment wall seconds:", round(time.time()-run_started, 2))'''),
 nbf.v4.new_code_cell('''import base64, io, json, zipfile\nartifact = io.BytesIO()\nwith zipfile.ZipFile(artifact, "w", zipfile.ZIP_DEFLATED) as archive:\n    for path in sorted(Path("cifar_results").rglob("*")):\n        if path.is_file() and path.stat().st_size < 8_000_000 and "feature" not in path.name.lower():\n            archive.write(path, str(path))\nprint("ARTIFACT_ZIP_BASE64_BEGIN")\nprint(base64.b64encode(artifact.getvalue()).decode())\nprint("ARTIFACT_ZIP_BASE64_END")\nprint("Archive bytes:", len(artifact.getvalue()))''')
]
args.output.parent.mkdir(parents=True, exist_ok=True)
if args.output.exists():
    raise SystemExit(f'Refusing to overwrite {args.output}')
nbf.write(nb, args.output)
print(args.output)
