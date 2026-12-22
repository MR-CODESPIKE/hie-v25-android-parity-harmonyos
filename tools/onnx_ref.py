#!/usr/bin/env python3
"""Run the three TTS networks with onnxruntime and save inputs and outputs
for `onnxrun` to compare against.

usage: onnx_ref.py tts_folder out_folder
"""
import os
import shutil
import struct
import sys

import numpy as np
import onnxruntime as ort


def write_bin(path, items):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(items)))
        for name, a in items:
            a = np.ascontiguousarray(a)
            dt = {np.dtype("float32"): 0, np.dtype("int64"): 1}[a.dtype]
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)) + nb)
            f.write(struct.pack("<II", dt, a.ndim))
            f.write(struct.pack(f"<{a.ndim}I", *a.shape))
            f.write(a.astype("<f4" if dt == 0 else "<i8").tobytes())


def main():
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "model")  # real copies: onnx refuses symlinked weights
    shutil.copytree(src, tmp, symlinks=False, dirs_exist_ok=True)
    rng = np.random.default_rng(0)

    def session(name):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        return ort.InferenceSession(os.path.join(tmp, name + ".onnx"), opts, providers=["CPUExecutionProvider"])

    def save(tag, sess, feeds):
        names = [o.name for o in sess.get_outputs()]
        outs = sess.run(None, feeds)
        write_bin(os.path.join(out, tag + "_in.bin"), list(feeds.items()))
        write_bin(os.path.join(out, tag + "_out.bin"), list(zip(names, outs)))
        print(tag, {n: o.shape for n, o in zip(names, outs)})
        return dict(zip(names, outs))

    enc = save("enc", session("acoustic_encoder"), {
        "x": rng.integers(0, 67, size=(1, 37)).astype(np.int64),
        "spk": np.array([2], dtype=np.int64),
    })
    t = 32
    save("dec", session("acoustic_decoder"), {
        "x": rng.standard_normal((1, 80, t)).astype(np.float32),
        "mask": np.ones((1, 1, t), dtype=np.float32),
        "mu": rng.standard_normal((1, 80, t)).astype(np.float32),
        "t": np.array([0.25], dtype=np.float32),
        "spk": enc["s"].astype(np.float32),
    })
    save("voc", session("vocoder"), {
        "mel": (rng.standard_normal((1, 80, 48)) * 0.5).astype(np.float32),
    })


if __name__ == "__main__":
    main()
