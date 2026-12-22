#!/usr/bin/env python3
"""Write tts.cfg (alphabet, accent table, default speaker) from the TTS repo's
meta.json and speakers.json.

usage: tts_config.py model_folder out_cfg
"""
import json
import os
import sys
import unicodedata

folder, out = sys.argv[1:3]
meta = json.load(open(os.path.join(folder, "meta.json"), encoding="utf-8"))
speakers = json.load(open(os.path.join(folder, "speakers.json"), encoding="utf-8"))
assert all(len(c) == 1 for c in meta["chars"]), "multi-character symbols are not supported"

# base letter + combining mark -> precomposed letter (what NFC does)
triples = []
for base in "abcdefghijklmnopqrstuvwxyz":
    for mark in range(0x300, 0x370):
        joined = unicodedata.normalize("NFC", base + chr(mark))
        if len(joined) == 1:
            triples.append(base + chr(mark) + joined)

with open(out, "w", encoding="utf-8") as f:
    f.write(f"default_speaker\t{int(speakers['default'])}\n")
    f.write("chars\t" + "".join(meta["chars"]) + "\n")
    f.write("compose\t" + "".join(triples) + "\n")
print(f"{len(meta['chars'])} characters, {len(triples)} accent pairs, default speaker {speakers['default']}")
for s in speakers["speakers"][:5]:
    print(" ", s["index"], s["name"])
print("  ...")
