#!/usr/bin/env python3
"""Calls libhie.so through ctypes, the way an app would.

usage: capi_test.py libhie.so [--crop crop.hie --image leaf.jpg] [--asr asr.hpk --vocab asr_vocab.txt --wav clip16k.wav]
                              [--tts model_dir --text "..." --out speech.wav]
"""
import argparse
import ctypes as C
import wave

ap = argparse.ArgumentParser()
ap.add_argument("lib")
for a in ("crop", "image", "asr", "vocab", "wav", "tts", "text", "out"):
    ap.add_argument("--" + a)
args = ap.parse_args()

lib = C.CDLL(args.lib)
lib.hie_last_error.restype = C.c_char_p
lib.hie_version.restype = C.c_char_p
for name in ("hie_crop_open", "hie_asr_open", "hie_tts_open"):
    getattr(lib, name).restype = C.c_void_p
lib.hie_crop_label.restype = C.c_char_p
lib.hie_crop_label.argtypes = [C.c_void_p, C.c_int]
lib.hie_tts_audio.restype = C.POINTER(C.c_int16)
lib.hie_tts_audio.argtypes = [C.c_void_p]
lib.hie_crop_class_count.argtypes = [C.c_void_p]
lib.hie_crop_classify.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_float), C.c_int]
lib.hie_asr_transcribe.argtypes = [C.c_void_p, C.POINTER(C.c_int16), C.c_int, C.c_char_p, C.c_int]
lib.hie_tts_synth.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.c_float, C.c_int]
print("library:", lib.hie_version().decode())


def ok(cond, what):
    if not cond:
        raise SystemExit(f"{what} failed: {lib.hie_last_error().decode()}")


if args.crop and args.image:
    from PIL import Image
    h = lib.hie_crop_open(args.crop.encode(), 2)
    ok(h, "hie_crop_open")
    img = Image.open(args.image).convert("RGB")
    n = lib.hie_crop_class_count(h)
    out = (C.c_float * n)()
    ok(lib.hie_crop_classify(h, img.tobytes(), img.width, img.height, out, n) == n, "hie_crop_classify")
    top = sorted(range(n), key=lambda i: -out[i])[:3]
    print("crop:", [(lib.hie_crop_label(h, i).decode(), f"{out[i]:.1%}") for i in top])
    lib.hie_crop_close(h)

if args.asr and args.vocab and args.wav:
    h = lib.hie_asr_open(args.asr.encode(), args.vocab.encode(), 2)
    ok(h, "hie_asr_open")
    w = wave.open(args.wav)
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono 16-bit"
    frames = w.readframes(w.getnframes())
    pcm = (C.c_int16 * (len(frames) // 2)).from_buffer_copy(frames)
    buf = C.create_string_buffer(4096)
    n = lib.hie_asr_transcribe(h, pcm, len(pcm), buf, len(buf))
    ok(n >= 0, "hie_asr_transcribe")
    print("asr:", buf.value.decode())
    lib.hie_asr_close(h)

if args.tts and args.text:
    h = lib.hie_tts_open(args.tts.encode(), 2)
    ok(h, "hie_tts_open")
    n = lib.hie_tts_synth(h, args.text.encode(), -1, 3, 1.0, 1)
    ok(n > 0, "hie_tts_synth")
    audio = C.cast(lib.hie_tts_audio(h), C.POINTER(C.c_int16 * n)).contents
    with wave.open(args.out or "speech.wav", "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(lib.hie_tts_sample_rate())
        f.writeframes(bytes(audio))
    print(f"tts: {n / lib.hie_tts_sample_rate():.1f}s of audio -> {args.out or 'speech.wav'}")
    lib.hie_tts_close(h)

h = lib.hie_crop_open(b"/does/not/exist", 1)
print("error path works:", h is None, "|", lib.hie_last_error().decode())
