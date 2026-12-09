"""Recover files embedded by the final Colab cell after a completed GPU run."""
import argparse
import base64
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument('notebook', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
notebook = json.loads(args.notebook.read_text())
cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
if any(type(c.get('execution_count')) is not int for c in cells):
    raise SystemExit('Notebook is not fully executed.')
if any(o.get('output_type') == 'error' for c in cells for o in c.get('outputs', [])):
    raise SystemExit('Notebook contains an error.')
text = '\n'.join(''.join(o.get('text', [])) for c in cells for o in c.get('outputs', []))
begin = 'ARTIFACT_ZIP_BASE64_BEGIN\n'
end = '\nARTIFACT_ZIP_BASE64_END'
payload = text.split(begin, 1)[1].split(end, 1)[0].strip()
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload, validate=True))) as archive:
    assert archive.testzip() is None
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or path.parts[0] != 'cifar_results':
            raise SystemExit('Invalid artifact path.')
        target = args.output.joinpath(*path.parts)
        if target.exists():
            raise SystemExit(f'Refusing to replace {target}')
    archive.extractall(args.output)
    print(json.dumps({'code_cells':len(cells), 'executed_cells':len(cells), 'errors':0, 'files':archive.namelist()}))
