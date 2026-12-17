"""Dump the metadata and learning curve stored inside a checkpoint, without needing torch.

    python tools/ckpt_info.py CKPT.pt [OUT.json]

A .pt file is a zip archive holding a pickle; tensors are replaced by placeholders, so only the plain-Python parts
(cfg, use, S, thr, meta, curve) come out. Prints them, and writes them as JSON if OUT.json is given.
"""
import json
import pickle
import sys
import zipfile
from collections import OrderedDict


class _Tensor:
    pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'collections' and name == 'OrderedDict':
            return OrderedDict
        if module.startswith('torch'):
            return lambda *a, **k: _Tensor()
        return super().find_class(module, name)

    def persistent_load(self, pid):
        return _Tensor()


def read(path):
    z = zipfile.ZipFile(path)
    ck = _Unpickler(z.open(next(n for n in z.namelist() if n.endswith('data.pkl')))).load()
    weights = sorted(k for k, v in ck.items() if isinstance(v, dict) and v and all(isinstance(x, _Tensor) for x in v.values()))
    info = {k: v for k, v in ck.items() if k not in weights}
    info['weight_sets'] = weights
    return info


if __name__ == '__main__':
    info = read(sys.argv[1])
    text = json.dumps(info, indent=1)
    print(text)
    if len(sys.argv) > 2:
        open(sys.argv[2], 'w').write(text + '\n')
