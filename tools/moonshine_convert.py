#!/usr/bin/env python3
"""Convert the Hausa Moonshine ASR to the engine's format and write reference
outputs from the original PyTorch model for checking.

usage: moonshine_convert.py out_dir --audio some.wav [--swap-glu]
Writes: asr.bin (weights), asr_vocab.txt, asr_ref.bin (reference), asr_in.wav (16 kHz copy).
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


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
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--audio")
    ap.add_argument("--no-ref", action="store_true", help="only write the weights and vocabulary")
    ap.add_argument("--repo", default="VelkroLM/hausa-asr-moonshine-stage2")
    ap.add_argument("--swap-glu", action="store_true", help="swap the two halves of the decoder fc1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    proc = AutoProcessor.from_pretrained(args.repo, subfolder="best")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.repo, subfolder="best").eval()
    cfg = model.config
    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}

    def W(name):
        if name not in sd:
            sys.exit(f"missing weight {name}. Available:\n" + "\n".join(sorted(sd)))
        return sd[name]

    heads = cfg.encoder_num_attention_heads
    head_dim = cfg.hidden_size // heads
    rp = getattr(cfg, "rope_parameters", None) or {}
    partial = rp.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 0.9))
    theta = rp.get("rope_theta", getattr(cfg, "rope_theta", 10000.0))
    rot = int(head_dim * partial)
    rot -= rot % 2
    L, D = cfg.encoder_num_hidden_layers, cfg.decoder_num_hidden_layers
    print(f"hidden {cfg.hidden_size}, heads {heads}, head_dim {head_dim}, rotary dims {rot}, theta {theta}")

    items = []

    def add(name, a):
        items.append((name, np.ascontiguousarray(a, dtype=np.float32)))

    items.append(("cfg", np.array([cfg.hidden_size, heads, L, D, cfg.intermediate_size, cfg.vocab_size, rot], dtype=np.int64)))
    add("theta", np.array([theta]))
    e = "model.encoder."
    add("enc.conv1.w", W(e + "conv1.weight"))
    for i in (2, 3):
        add(f"enc.conv{i}.w", W(e + f"conv{i}.weight"))
        add(f"enc.conv{i}.b", W(e + f"conv{i}.bias"))
    add("enc.gn.w", W(e + "groupnorm.weight"))
    add("enc.gn.b", W(e + "groupnorm.bias"))
    for i in range(L):
        q = f"{e}layers.{i}."
        add(f"enc.{i}.ln1", W(q + "input_layernorm.weight"))
        for n, key in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj")):
            add(f"enc.{i}.{n}.w", W(q + f"self_attn.{key}.weight"))
        add(f"enc.{i}.ln2", W(q + "post_attention_layernorm.weight"))
        for n in ("fc1", "fc2"):
            add(f"enc.{i}.{n}.w", W(q + f"mlp.{n}.weight"))
            add(f"enc.{i}.{n}.b", W(q + f"mlp.{n}.bias"))
    add("enc.norm", W(e + "layer_norm.weight"))

    d = "model.decoder."
    add("dec.embed.w", W(d + "embed_tokens.weight"))
    for i in range(D):
        q = f"{d}layers.{i}."
        add(f"dec.{i}.ln1", W(q + "input_layernorm.weight"))
        for n, key in (("sq", "q_proj"), ("sk", "k_proj"), ("sv", "v_proj"), ("so", "o_proj")):
            add(f"dec.{i}.{n}.w", W(q + f"self_attn.{key}.weight"))
        add(f"dec.{i}.ln2", W(q + "post_attention_layernorm.weight"))
        for n, key in (("cq", "q_proj"), ("ck", "k_proj"), ("cv", "v_proj"), ("co", "o_proj")):
            add(f"dec.{i}.{n}.w", W(q + f"encoder_attn.{key}.weight"))
        add(f"dec.{i}.ln3", W(q + "final_layernorm.weight"))
        w1, b1 = W(q + "mlp.fc1.weight"), W(q + "mlp.fc1.bias")
        if args.swap_glu:
            h = w1.shape[0] // 2
            w1, b1 = np.concatenate([w1[h:], w1[:h]]), np.concatenate([b1[h:], b1[:h]])
        add(f"dec.{i}.fc1.w", w1)
        add(f"dec.{i}.fc1.b", b1)
        add(f"dec.{i}.fc2.w", W(q + "mlp.fc2.weight"))
        add(f"dec.{i}.fc2.b", W(q + "mlp.fc2.bias"))
    add("dec.norm", W(d + "norm.weight"))
    write_bin(os.path.join(args.out, "asr.bin"), items)

    tok = json.load(open(hf_hub_download(args.repo, "best/tokenizer.json"), encoding="utf-8"))
    pieces = [""] * cfg.vocab_size
    for piece, i in tok["model"]["vocab"].items():
        pieces[i] = piece
    for a in tok["added_tokens"]:
        pieces[a["id"]] = a["content"]
    with open(os.path.join(args.out, "asr_vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(pieces) + "\n")

    if args.no_ref:
        print("weights and vocabulary written")
        return
    if not args.audio:
        sys.exit("--audio is needed unless --no-ref is given")
    sr, a = wavfile.read(args.audio)
    a = a.astype(np.float32) / (32768.0 if a.dtype == np.int16 else 1.0)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != 16000:
        g = math.gcd(16000, sr)
        a = resample_poly(a, 16000 // g, sr // g).astype(np.float32)
    wavfile.write(os.path.join(args.out, "asr_in.wav"), 16000, (np.clip(a, -1, 1) * 32767).astype(np.int16))

    inputs = proc(a, sampling_rate=16000, return_tensors="pt")
    iv = inputs["input_values"]
    with torch.no_grad():
        enc = model.get_encoder()(iv).last_hidden_state[0].numpy()
        logits0 = model(input_values=iv, decoder_input_ids=torch.tensor([[1]])).logits[0, -1].numpy()
        ids = model.generate(**inputs, max_length=194)[0].tolist()
    tokens = [t for t in ids[1:] if t != 2]
    text = proc.batch_decode([ids], skip_special_tokens=True)[0]
    write_bin(os.path.join(args.out, "asr_ref.bin"), [
        ("audio", iv.numpy().astype(np.float32).reshape(1, -1)),
        ("enc", enc.astype(np.float32)),
        ("logits0", logits0.astype(np.float32)),
        ("tokens", np.array(tokens, dtype=np.int64)),
    ])
    print("input_values vs raw audio, max diff:", float(np.abs(iv.numpy().reshape(-1) - a[: iv.shape[-1]]).max()))
    print("encoder output", enc.shape, "| reference text:", text)


if __name__ == "__main__":
    main()
