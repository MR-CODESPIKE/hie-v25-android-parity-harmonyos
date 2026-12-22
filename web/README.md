# Web prototype

One small Python server (standard library only) plus one page. The models run through libhie.so.

    python3 web/server.py --mock                       # try the page with fake answers, no models
    python3 web/server.py --lib target/release/libhie.so --models models --port 8000

`models/` holds `crop.hie`, `asr.hpk`, `asr_vocab.txt` and a `tts/` folder (three .hpk files and tts.cfg).
Advice texts come from `web/advice.json` (see tools/make_advice.py).

## On a Huawei Cloud server (ECS, Ubuntu 22.04, x86)

Pick an overseas region (no website registration needed, and Hugging Face is reachable).
Open ports 22, 80 and 443 in the security group.

    sudo apt update && sudo apt install -y build-essential python3 unzip curl
    curl -sSf https://sh.rustup.rs | sh -s -- -y && . ~/.cargo/env
    unzip hie_v11.zip && unzip hie_models.zip -d hie     # models/ ends up inside hie/
    cd hie && cargo build --release --lib                # build on the server itself
    python3 web/server.py --port 8000

Browsers only allow microphone recording on **https** pages. For https put Caddy in front
(`sudo apt install caddy`) with a Caddyfile of `your.domain { reverse_proxy localhost:8000 }`.
Photo upload and speech playback work on plain http.

To keep it running after you log out, a systemd unit:

    [Unit]
    Description=hie web
    After=network.target
    [Service]
    WorkingDirectory=/home/ubuntu/hie
    ExecStart=/usr/bin/python3 web/server.py --port 8000
    Restart=always
    [Install]
    WantedBy=multi-user.target

## Using Huawei MindSpore Lite for the crop model (optional)

Convert once (see the competition notes), put `crop.ms` in `models/`, then on the server (Ubuntu 22.04 has Python 3.10):

    sudo apt install -y python3-pip
    pip3 install numpy https://ms-release.obs.cn-north-4.myhuaweicloud.com/2.7.0/MindSporeLite/lite/release/linux/x86_64/cloud_fusion/python310/mindspore_lite-2.7.0-cp310-cp310-linux_x86_64.whl
    python3 web/server.py --crop-ms models/crop.ms --port 8000

`/api/health` then reports `"crop_backend": "mindspore-lite"`. Without the flag the crop model runs on our own engine.
