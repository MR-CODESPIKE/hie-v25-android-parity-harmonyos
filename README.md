# HIE: small inference engine for 32-bit phones

Milestone 1: the ConvNeXt-Tiny crop disease model. No external crates.

    python3 tools/convert.py model_state_dict.pt class_names.json crop.hie
    magick leaf.jpg -resize '224x224!' leaf.ppm
    cargo run --release -- crop.hie leaf.ppm [threads]

Convert once with `--f32` too, and compare the two outputs to measure int8 error.
Check that the resize step matches the one in your training script.

Next: the three TTS networks (see src/speech.rs for the glue), then text and ASR.

## ONNX runner (TTS networks)

    python3 tools/onnx_ref.py path/to/hausa-tts out_dir      # reference outputs from onnxruntime
    cargo run --release --bin onnxrun -- model.onnx out_dir/enc_in.bin out_dir/enc_out.bin

Runs only the operators the three Hausa TTS networks use and prints the largest
difference from onnxruntime plus the slowest operators.

## Text to speech

    python3 tools/tts_config.py model_dir model_dir/tts.cfg
    cargo run --release --bin tts -- model_dir out.wav "Sannu, ina kwana?"

Single-threaded f32 for now; the speed work (int8, NEON) comes next.

## Speed options

    onnxrun model.onnx in.bin out.bin --threads 2 [--int8]
    tts model_dir out.wav --threads 2 --int8 encoder,vocoder "Sannu"

Heavy operators run as batched dot products (NEON on ARMv7 with `--features neon`).
int8 is optional per network; the model author keeps the decoder in f32.

## Speech recognition (Moonshine)

    python3 tools/moonshine_convert.py out_dir --audio clip.wav
    cargo run --release --bin asr -- out_dir/asr.bin out_dir/asr_vocab.txt out_dir/asr_ref.bin   # check against PyTorch
    cargo run --release --bin asr -- out_dir/asr.bin out_dir/asr_vocab.txt clip16k.wav --int8

## Pre-packed models (fast load, low memory)

    pack onnx acoustic_decoder.onnx out/acoustic_decoder.hpk --int8
    pack asr asr.bin out/asr.hpk --int8
    tts out_dir ...          # uses the .hpk files in the folder when present
    asr out/asr.hpk vocab.txt clip.wav

One file per model, weights already int8 in kernel layout, memory-mapped on load.

## C interface and Android

`include/hie.h` lists the functions; `android/Hie.kt` is a Kotlin wrapper sample (JNA, no C glue).
GitHub Actions builds `libhie.so` for armeabi-v7a (NEON) and arm64-v8a and uploads it as the
`libhie-android` artifact (put the files under `app/src/main/jniLibs/`).
Test the interface on a PC with `tools/capi_test.py`.

## Android app (APK built by GitHub Actions)

`android-app/` is a complete Gradle project (Kotlin, no AndroidX; calls libhie.so through JNA).
The `android-apk` workflow builds libhie.so, downloads `hie_models.zip` from a release named
`models-v1`, builds `app-debug.apk` and uploads it as the `crop-assistant-apk` artifact.

## Building the APK on GitHub

The `android-apk` workflow downloads the public models from Hugging Face, converts them with the tools in this
repository, downloads the private text model with the `HF_TOKEN` repository secret (Settings -> Secrets and variables ->
Actions), builds `libhie.so`, and builds the APK. Edit `android-app/app/src/main/assets/advice.json` (checked
advice texts) and `prompt.json` (what the app asks the text model) directly on GitHub; no code changes needed.
