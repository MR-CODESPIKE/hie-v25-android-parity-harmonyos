# HarmonyOS NEXT CI

The workflow is split into two jobs:

1. `prepare-models` runs on `ubuntu-latest` and mirrors the Android APK workflow's download, conversion, and packing steps. It publishes the converted model bundle as a workflow artifact.
2. `build-hap` downloads that artifact, verifies SHA-256 checksums, places the model files in HarmonyOS `rawfile/models`, and runs `hvigorw assembleHap`.

The HAP build currently requires a Linux x86_64 self-hosted runner labelled `self-hosted`, `linux`, `harmonyos-deveco`, with a compatible DevEco/HarmonyOS command-line toolchain, SDK, and OHOS NDK installed. Set Actions variables `DEVECO_SDK_HOME` and `HVIGORW`. The OHOS-target Rust library must be staged at `entry/src/main/cpp/third_party/arm64-v8a/libhie.so`.

Set `HF_TOKEN` as an Actions secret with read access to the private text model. Unlike the Android workflow's optional LLM step, this workflow fails closed if the LLM or tokenizer is missing, preventing a partial HAP from being published.

Signing is not configured in this source candidate. Configure a debug/release signing profile and store signing credentials only in GitHub Actions secrets; never commit keys, certificates, or passwords.
