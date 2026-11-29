#!/usr/bin/env bash
# One-time setup of a fresh DGX Spark for Sparky. Run it on the Spark, from
# the sparky folder (deploy.sh --setup copies the code over and runs it):
#   bash setup.sh             everything roam and standard mode need
#   bash setup.sh --with-rvc  also try the optional RVC voice conversion
#                             (Joseph Joestar / DIO voices)
#
# Needs internet access while it runs, and sudo for the system packages.
# Safe to re-run: finished steps are skipped or just re-checked.
#
# The LLM server (port 8000) isn't installed here — it's set up separately on
# the Spark; this only checks that it's answering.
set -euo pipefail
cd "$(dirname "$0")"

with_rvc=0
case "${1:-}" in
  --with-rvc) with_rvc=1 ;;
  "") ;;
  *) echo "Usage: $0 [--with-rvc]" >&2; exit 2 ;;
esac

echo "=== System packages (needs sudo) ==="
# python3-venv/-dev + build-essential: the virtual environment and any package
# that has to compile; libportaudio2: microphone/speaker (sounddevice);
# v4l-utils: v4l2-ctl, used to find the cameras; avahi-utils: advertises the
# debug page on the network (optional, but cheap).
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential \
    libportaudio2 portaudio19-dev libsndfile1 v4l-utils alsa-utils avahi-utils

echo "=== Camera and microphone access ==="
if id -nG "$USER" | grep -qw video && id -nG "$USER" | grep -qw audio; then
  echo "  $USER is already in the audio and video groups."
else
  sudo usermod -aG audio,video "$USER"
  echo "  Added $USER to the audio and video groups."
  echo "  >>> Log out and back in (or reboot) before running Sparky, or the"
  echo "  >>> cameras and microphone may be inaccessible."
fi

echo "=== Python virtual environment (.venv) ==="
python3 --version
[ -d .venv ] || python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

echo "=== Speech models (downloaded now so the robot doesn't need internet later) ==="
# Reads the Whisper size and Piper voice list straight from chatbot_roam.py
# (without running it), so this stays in step with the code.
python - <<'PY'
import ast, pathlib, urllib.request

consts = {}
for node in ast.parse(pathlib.Path("chatbot_roam.py").read_text(encoding="utf-8")).body:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        t = node.targets[0] if isinstance(node, ast.Assign) else node.target
        if isinstance(t, ast.Name) and t.id in ("VOICE_REGISTRY", "VOICE_HF_BASE", "WHISPER_SIZE"):
            consts[t.id] = ast.literal_eval(node.value)

voice_dir = pathlib.Path.home() / ".local" / "share" / "piper-voices"
voice_dir.mkdir(parents=True, exist_ok=True)
for name, hf_path in consts["VOICE_REGISTRY"].items():
    for suffix in ("onnx", "onnx.json"):
        dest = voice_dir / f"{name}.{suffix}"
        if dest.exists():
            continue
        print(f"  Piper voice: {dest.name}", flush=True)
        urllib.request.urlretrieve(f"{consts['VOICE_HF_BASE']}/{hf_path}/{name}.{suffix}", dest)
print(f"  Piper voices ready in {voice_dir}")

from faster_whisper import WhisperModel
WhisperModel(consts["WHISPER_SIZE"], device="cpu", compute_type="int8")
print(f"  Whisper '{consts['WHISPER_SIZE']}' ready")
PY

if (( with_rvc )); then
  echo "=== Optional: RVC voice conversion ==="
  # Best effort: rvc-python and fairseq were written for older Python/NumPy,
  # so they're installed without their pinned dependencies. If this fails,
  # only the RVC personalities (Joseph Joestar, DIO) are affected.
  # DGX Spark is ARM64 + CUDA; override TORCH_INDEX if your CUDA differs.
  if pip install torch torchaudio --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}" \
     && pip install bitarray hydra-core omegaconf transformers accelerate safetensors \
                    praat-parselmouth pyworld torchcrepe einops faiss-cpu \
     && pip install --no-deps fairseq rvc-python; then
    echo "  RVC installed."
  else
    echo "  RVC install failed — the RVC personalities won't work; everything else will."
  fi
fi

echo "=== Checks ==="
zim=$(grep -oP '^WIKIPEDIA_ZIM_PATH = "\K[^"]+' chatbot_roam.py)
zim="${zim/#\~/$HOME}"
if [ -f "$zim" ]; then
  echo "  Offline Wikipedia: found $zim"
else
  echo "  Offline Wikipedia: NOT found — copy it to $zim (search_wikipedia won't work until then)."
fi
if command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices 2>/dev/null | grep -qiE "brio|logitech|hd webcam"; then
  echo "  Cameras: found"
else
  echo "  Cameras: none detected yet — plug them in (or check the video group)."
fi
if curl -s --max-time 3 http://localhost:8000/v1/models >/dev/null; then
  echo "  LLM server: answering on localhost:8000"
else
  echo "  LLM server: NOT answering on localhost:8000 — start it before running Sparky."
fi

echo "=== Setup complete. Start Sparky with: bash run.sh ==="
