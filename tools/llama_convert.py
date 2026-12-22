#!/usr/bin/env python3
"""Convert the FarmBot chat model (Llama-style) for the engine and write reference output
from the original PyTorch model.

usage: llama_convert.py out_dir [--repo rufatronics/farmbot-sft-v1 | /path/to/model/folder] [--user "question"]
--repo can be a local folder holding the model files (model.safetensors, config.json, tokenizer.json, ...).
For the private Hugging Face repository instead, put a read token that has access to it in the
HF_TOKEN environment variable (never paste it into code you share).
Writes llm.bin (weights), llm_tok.txt (tokenizer), llm_ref.bin (reference).
"""
import argparse
import json
import os
import struct

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "Kai masanin aikin gona ne mai ba da shawara ta gaskiya a Hausa da Turanci. Idan ba ka da tabbas, ka faɗi gaskiya."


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
    ap.add_argument("--repo", default="rufatronics/farmbot-sft-v1")
    ap.add_argument("--user", default="Yaya zan kare masara daga kwari?")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--no-ref", action="store_true", help="only write the weights and tokenizer")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    local = os.path.isdir(args.repo)
    token = None if local else (os.environ.get("HF_TOKEN") or None)
    # a token is only needed while the repository is private

    tok = AutoTokenizer.from_pretrained(args.repo, token=token)
    model = AutoModelForCausalLM.from_pretrained(args.repo, token=token, torch_dtype=torch.float32).eval()
    cfg = model.config
    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}

    def W(name):
        if name not in sd:
            raise SystemExit(f"missing weight {name}. Available:\n" + "\n".join(sorted(sd)))
        return sd[name]

    heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    rp = getattr(cfg, "rope_parameters", None) or {}
    theta = getattr(cfg, "rope_theta", None) or rp.get("rope_theta", 10000.0)
    items = [("cfg", np.array([cfg.hidden_size, heads, cfg.num_key_value_heads, cfg.num_hidden_layers,
                               cfg.intermediate_size, cfg.vocab_size, head_dim], dtype=np.int64)),
             ("fcfg", np.array([theta, cfg.rms_norm_eps], dtype=np.float32))]

    def add(name, a):
        items.append((name, np.ascontiguousarray(a, dtype=np.float32)))

    print(f"hidden {cfg.hidden_size}, heads {heads}/{cfg.num_key_value_heads}, layers {cfg.num_hidden_layers}, "
          f"vocab {cfg.vocab_size}, head_dim {head_dim}, theta {theta}")
    for i in range(cfg.num_hidden_layers):
        q = f"model.layers.{i}."
        add(f"l.{i}.attn_norm", W(q + "input_layernorm.weight"))
        for n, key in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj")):
            add(f"l.{i}.{n}.w", W(q + f"self_attn.{key}.weight"))
        add(f"l.{i}.mlp_norm", W(q + "post_attention_layernorm.weight"))
        for n, key in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            add(f"l.{i}.{n}.w", W(q + f"mlp.{key}.weight"))
    add("norm", W("model.norm.weight"))
    add("embed.w", W("model.embed_tokens.weight"))
    write_bin(os.path.join(args.out, "llm.bin"), items)

    tok_file = os.path.join(args.repo, "tokenizer.json") if local else hf_hub_download(args.repo, "tokenizer.json", token=token)
    tj = json.load(open(tok_file, encoding="utf-8"))
    lines = ["#vocab"] + [f"{t}\t{i}" for t, i in tj["model"]["vocab"].items()]
    lines += ["#merges"] + [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    lines += ["#special"] + [f"{a['content']}\t{a['id']}" for a in tj["added_tokens"]]
    with open(os.path.join(args.out, "llm_tok.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    if args.no_ref:
        print("weights and tokenizer written")
        return
    end = tok.convert_tokens_to_ids("<|end|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else 1
    prompt = f"<|system|>{SYSTEM}<|end|><|user|>{args.user.strip()}<|end|><|assistant|>"
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, eos_token_id=end,
                             pad_token_id=pad, repetition_penalty=1.1)
    gen = out[0, enc["input_ids"].shape[1]:].tolist()
    gen = gen[: gen.index(end)] if end in gen else gen
    write_bin(os.path.join(args.out, "llm_ref.bin"), [
        ("prompt_ids", np.array(enc["input_ids"][0].tolist(), dtype=np.int64)),
        ("gen_ids", np.array(gen, dtype=np.int64)),
    ])
    print("PyTorch reply:", tok.decode(gen, skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
