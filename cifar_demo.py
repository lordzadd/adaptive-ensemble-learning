"""Run one real, lazy CIFAR-10 prediction from saved experiment artifacts.

Examples:
  python cifar_demo.py --artifacts cifar_results --index 0
  python cifar_demo.py --artifacts cifar_results --image example.jpg --device cpu

The first run downloads pinned ImageNet backbone weights if absent.
The index mode downloads the official CIFAR-10 test set if absent.
Only selected backbones execute. No prediction cache is read.
An arbitrary image still receives one of the ten CIFAR-10 class labels.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import datasets

from cifar_experiment import NAMES, build_models, core, lazy_predict, configure_precision


CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']


def load_artifacts(directory, device):
    configure_precision()
    required = [directory / f'head_{i}.pt' for i in range(3)]
    required += [directory / 'policy_weights.npz']
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing trained artifacts: ' + ', '.join(missing))
    bundle = build_models(device)
    for i, model in enumerate(bundle):
        weights = torch.load(directory / f'head_{i}.pt', map_location='cpu', weights_only=True)
        if weights['weight'].shape[0] != len(CLASSES):
            raise ValueError('Saved head must have ten CIFAR-10 outputs')
        head = nn.Linear(weights['weight'].shape[1], len(CLASSES))
        head.load_state_dict(weights)
        model['head'] = head.eval().to(device)
    policy = core.Policy(seed=0)
    with np.load(directory / 'policy_weights.npz', allow_pickle=False) as saved:
        for i, expected in enumerate(policy.w):
            value = saved[f'w{i}']
            if value.shape != expected.shape:
                raise ValueError(f'Policy weight w{i} has incompatible shape')
            if not np.isfinite(value).all():
                raise ValueError(f'Policy weight w{i} contains nonfinite values')
            policy.w[i] = value.copy()
    return bundle, policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--artifacts', type=Path, default=Path('cifar_results'))
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--image', type=Path, help='An image file; converted to RGB')
    source.add_argument('--index', type=int, help='Official CIFAR-10 test index; default 0')
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable; use --device cpu')
    torch.set_num_threads(2)
    label = None
    if args.image is not None:
        with Image.open(args.image) as opened:
            image = opened.convert('RGB')
        source_name = str(args.image)
    else:
        index = 0 if args.index is None else args.index
        if not 0 <= index < 10000:
            parser.error('--index must be between 0 and 9999')
        test = datasets.CIFAR10(args.data, train=False, download=True)
        image, label = test[index]
        source_name = f'CIFAR-10 official test index {index}'
    bundle, policy = load_artifacts(args.artifacts, device)
    probabilities, mask = lazy_predict(bundle, policy, image, device)
    prediction = int(probabilities.argmax())
    result = {
        'source': source_name,
        'true_label': None if label is None else CLASSES[label],
        'predicted_label': CLASSES[prediction],
        'confidence': float(probabilities[prediction]),
        'models_called': [name for name, queried in zip(NAMES, mask) if queried],
        'number_of_calls': int(mask.sum()),
        'probabilities': {name: float(p) for name, p in zip(CLASSES, probabilities)},
        'device': str(device),
        'execution': 'Live lazy inference; only queried backbones run',
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
