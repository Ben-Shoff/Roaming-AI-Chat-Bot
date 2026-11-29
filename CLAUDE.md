# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# From the laptop: set up a brand-new Spark (system packages, .venv, speech models)
./deploy.sh --setup            # add --with-rvc for the optional RVC voices

# From the laptop: copy the code to the Spark and start roam mode
./deploy.sh

# On the Spark itself
bash setup.sh                  # same one-time setup, run locally
bash run.sh                    # start roam mode (activates .venv)
```

`requirements.txt` is the core set. RVC voice conversion (Joseph Joestar / DIO voices) is optional and installed by `setup.sh --with-rvc`, because it pins old NumPy/SciPy versions that don't install on the Spark's Python 3.12; the code only imports it when an RVC personality is used.

## Architecture

Single-file voice pipeline (`chatbot.py`):

```
Mic (Brio 101 USB webcam)
  └─ VAD (webrtcvad, mode 3) — 30 ms frames, 1.2 s silence threshold
       └─ STT (faster-whisper, base model, CPU int8)
            └─ LLM (OpenAI-compatible API → vLLM on localhost:8000, same DGX Spark)
                 └─ TTS (piper-tts, en_US-lessac-medium voice)
                      └─ Speaker (HDA NVidia HDMI output)
```

**Key design points:**
- LLM responses stream sentence-by-sentence: each sentence is synthesised and spoken as it arrives, minimising time-to-first-audio.
- `<think>…</think>` blocks emitted by Qwen3's chain-of-thought are filtered out of the TTS stream in real time (never spoken aloud) and stripped from conversation history.
- Device auto-detection: searches for "brio"/"usb" for input, "nvidia"/"hdmi" for output. Falls back to system defaults.
- Piper voice model (`en_US-lessac-medium.onnx` + `.onnx.json`) is downloaded on first run to `~/.local/share/piper-voices/`.
- Conversation history is kept in memory for the session; there is no persistence between runs.

## Hardware

- **Compute:** everything runs locally on an NVIDIA DGX Spark mounted on the robot, with no internet connection — the vLLM server, the chatbot, Whisper, Piper/RVC, and the offline Wikipedia ZIM.
- **Input:** Logitech Brio 101 webcam (USB Audio, card 2)
- **Output:** HDA NVidia HDMI, device 3 (monitor "27E2UA")
- **LLM:** `nvidia/Qwen3.8-Flash-Next-FP4-Local` (the server lists it as `Qwen3.8-Flash-Next`; both names work), an OpenAI-compatible server on the same DGX Spark at `http://localhost:8000/v1/`. It supports vision, tool calls (including `tool_choice="required"`), and turning thinking off via `chat_template_kwargs.enable_thinking`. `_find_llm_url()` tries localhost first; the Spark's robot-network address, `http://10.41.43.14:8000/v1/`, is only a development fallback for running the chatbot on another machine.
- **Spark address:** `rshoff@10.41.43.14` (used by `deploy.sh`).
- **Cameras:** a Brio 101 facing forward and two Logitech C270s facing 60° left and right (`CAMERA_ANGLES_DEG`), all on one USB hub. The C270s reserve too much USB bandwidth to stream alongside the Brio, so `CAMERA_ONE_AT_A_TIME = True` opens, reads and closes each camera in turn (~1–1.5 s per C270 per capture). Set it to `False` if the cameras move to separate USB ports. Directions are calibrated by voice ("hey sparky, calibrate cameras") and saved per USB port.

## System dependencies

Requires `libportaudio2` / `portaudio19-dev`:
```bash
sudo apt-get install -y portaudio19-dev libportaudio2
```
