#!/usr/bin/env python3
"""Convert a ConvNeXt-Tiny state_dict (torchvision or timm names) to HIE1.

usage: convert.py model_state_dict.pt class_names.json out.hie [--f32]
"""
import json
import struct
import sys

import numpy as np
import torch

DIMS, DEPTHS = [96, 192, 384, 768], [3, 3, 9, 3]


def label_list(o):
    """Accepts a list, {"0": "name"}, {"name": 0}, or any of these under a key."""
    if isinstance(o, dict):
        for key in ("class_names", "classes", "labels"):
            if key in o:
                return label_list(o[key])
        if all(str(k).isdigit() for k in o):
            return [o[k] for k in sorted(o, key=int)]
        return sorted(o, key=o.get)
    return list(o)


def main():
    args = [a for a in sys.argv[1:] if a != "--f32"]
    if len(args) != 3:
        sys.exit(__doc__)
    use_int8 = "--f32" not in sys.argv
    ckpt, names, out_path = args

    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):
        if key in sd:
            sd = sd[key]
    sd = {k.removeprefix("module."): v.float().numpy() for k, v in sd.items()}
    tv = "features.0.0.weight" in sd
    with open(names, encoding="utf-8") as f:
        labels = label_list(json.load(f))

    out = bytearray(b"HIE1")
    used = 0

    def pad():
        out.extend(b"\0" * (-len(out) % 4))

    def get(name):
        nonlocal used
        used += sd[name].size
        return sd[name]

    def tensor(a, quant=False):
        a = np.ascontiguousarray(a, dtype="<f4")
        if a.ndim == 1:
            a = a[None, :]
        rows, cols = a.shape
        quant = quant and use_int8
        out.extend(struct.pack("<III", int(quant), rows, cols))
        if quant:
            scale = np.abs(a).max(axis=1) / 127.0
            scale[scale == 0] = 1.0
            q = np.clip(np.rint(a / scale[:, None]), -127, 127).astype(np.int8)
            out.extend(scale.astype("<f4").tobytes())
            out.extend(q.tobytes())
            pad()
        else:
            out.extend(a.tobytes())

    def linear(name):
        w = get(name + ".weight")
        if w.ndim == 4:  # patch conv [out, in, ky, kx] -> [out, ky*kx*in]
            w = w.transpose(0, 2, 3, 1).reshape(w.shape[0], -1)
        tensor(w, quant=True)
        tensor(get(name + ".bias"))

    def norm(name):
        tensor(get(name + ".weight"))
        tensor(get(name + ".bias"))

    text = "\n".join(labels).encode()
    out.extend(struct.pack("<II", len(labels), len(text)))
    out.extend(text)
    pad()

    linear("features.0.0" if tv else "stem.0")
    norm("features.0.1" if tv else "stem.1")
    for s, (dim, depth) in enumerate(zip(DIMS, DEPTHS)):
        if s:
            norm(f"features.{2 * s}.0" if tv else f"stages.{s}.downsample.0")
            linear(f"features.{2 * s}.1" if tv else f"stages.{s}.downsample.1")
        for i in range(depth):
            p = f"features.{2 * s + 1}.{i}" if tv else f"stages.{s}.blocks.{i}"
            dw = p + (".block.0" if tv else ".conv_dw")
            tensor(get(dw + ".weight").reshape(dim, 49).T)
            tensor(get(dw + ".bias"))
            norm(p + (".block.2" if tv else ".norm"))
            linear(p + (".block.3" if tv else ".mlp.fc1"))
            linear(p + (".block.5" if tv else ".mlp.fc2"))
            tensor(get(p + (".layer_scale" if tv else ".gamma")).reshape(-1))
    norm("classifier.0" if tv else "head.norm")
    linear("classifier.2" if tv else "head.fc")
    head = sd["classifier.2.weight" if tv else "head.fc.weight"]
    if len(labels) != head.shape[0]:
        sys.exit(f"{len(labels)} labels but the model has {head.shape[0]} classes")

    total = sum(v.size for v in sd.values())
    if used != total:
        sys.exit(f"unused weights: converted {used} of {total} values")
    with open(out_path, "wb") as f:
        f.write(out)
    print(f"{used:,} parameters -> {len(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
