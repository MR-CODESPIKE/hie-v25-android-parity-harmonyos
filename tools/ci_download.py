#!/usr/bin/env python3
"""Downloads the public models for the APK build into a work folder (used by the GitHub workflow).

usage: ci_download.py work_dir
Writes work_dir/crop.pt, work_dir/class_names.json and work_dir/tts_src/.
"""
import os
import shutil
import sys

from huggingface_hub import hf_hub_download, snapshot_download

work = sys.argv[1]
os.makedirs(work, exist_ok=True)
repo = "MR-CODESPIKE/crop-disease-convnext-tiny-17-class"
shutil.copy(hf_hub_download(repo, "weights/model_state_dict.pt"), os.path.join(work, "crop.pt"))
shutil.copy(hf_hub_download(repo, "class_names.json"), os.path.join(work, "class_names.json"))
src = snapshot_download("VelkroLM/hausa-tts", allow_patterns=[
    "acoustic_encoder.onnx*", "acoustic_decoder.onnx*", "vocoder.onnx*", "meta.json", "speakers.json"])
shutil.copytree(src, os.path.join(work, "tts_src"), symlinks=False, dirs_exist_ok=True)
print(sorted(os.listdir(os.path.join(work, "tts_src"))))
