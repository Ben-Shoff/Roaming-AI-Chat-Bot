#!/usr/bin/env python3
"""Voice-interactive AI chatbot using a local LLM."""

import collections
import copy
import ctypes
import re
import sys
import queue
import threading
import time
import warnings
from pathlib import Path
from typing import Callable, Optional

warnings.filterwarnings("ignore", category=UserWarning, module="webrtcvad")

import logging
logging.getLogger("faster_whisper").setLevel(logging.WARNING)
logging.getLogger("fairseq").setLevel(logging.WARNING)

# Pre-load portaudio + jack from the venv before sounddevice does its import-time
# dlopen, so the shared libraries are in the process's already-loaded set.
# (These are extracted from .deb packages into .venv/lib/ without needing sudo.)
_venv_lib = Path(__file__).parent / ".venv" / "lib"
for _so in ("libjack.so.0", "libportaudio.so.2"):
    _p = _venv_lib / _so
    if _p.exists():
        ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL)

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel
from openai import OpenAI

# ── Configuration ─────────────────────────────────────────────────────────────
def _find_llm_url() -> str:
    """Return the base URL of the OpenAI-compatible LLM server.

    Sparky runs entirely locally on an NVIDIA DGX Spark mounted on the robot:
    the vLLM server, this chatbot, Whisper, Piper/RVC and the offline
    Wikipedia all run on that one machine, with no internet connection. So
    localhost is the normal case and the default — it's the server this
    program expects to talk to. The Spark's own address on the robot network,
    10.41.43.14, is only for development, when the chatbot is run on another
    machine against the Spark's server."""
    import urllib.request, urllib.error
    for url in ("http://localhost:8888/v1/models",
                "http://10.41.43.14:8888/v1/models"):
        try:
            urllib.request.urlopen(url, timeout=0.5)
            return url[: -len("models")]   # strip /models, keep trailing /
        except Exception:
            pass
    # Neither answered — usually vLLM on the Spark is still loading. Return the
    # base URL (not the /models probe URL), so calls work once it's up.
    return "http://localhost:8888/v1/"

LLM_BASE_URL     = _find_llm_url()
LLM_MODEL        = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
WIKIPEDIA_ZIM_PATH = "~/Downloads/wikipedia_en_all_mini_2026-09.zim"

# ── Roam Mode / swerve drive (NetworkTables) ───────────────────────────────────
def _find_robot_nt_host() -> str:
    """Try common robot addresses; fall back to the first candidate.
    pyntcore's NT4 client will keep retrying in the background regardless,
    so an unreachable host here just means roam mode waits for the robot.

    Candidates match GradleRIO's own defaults for a SystemCore target
    (confirmed via javap against GradleRIO-2027.0.0-alpha-6.jar's
    SystemCore.useDefaultSystemcoreHostName()/<init>): the mDNS name
    "robot.local", the team-based static IP 10.TE.AM.2 (team 4143 ->
    10.41.43.2), and the three USB-tether addresses SystemCore exposes
    when plugged directly into a laptop."""
    import socket
    for host in (
        "robot.local",
        "10.41.43.2",
        "172.26.0.1",
        "172.27.0.1",
        "172.30.0.1",
    ):
        try:
            socket.gethostbyname(host)
            return host
        except Exception:
            pass
    return "robot.local"

ROBOT_NT_HOST        = _find_robot_nt_host()
# 3x the initial 25%-speed testing values (which were themselves 25% of the
# original 1.0 m/s / 1.57 rad/s) now that driving around has been tested
# successfully — every drive_robot call, whether from exploring or a person
# asking Sparky to move, scales off these two caps.
ROAM_MAX_LINEAR_MPS  = 0.5     # hard cap on roam-mode translational speed
ROAM_MAX_ANGULAR_RPS = 1.0   # hard cap on roam-mode rotation speed (~67.5 deg/s)
ROAM_MAX_CMD_SEC     = 2.0     # hard cap on the duration of any single drive_robot call
ROAM_CMD_REFRESH_SEC = 0.1     # how often drive_robot republishes the heartbeat seq
ROAM_NAV_LLM_TIMEOUT = 15.0    # seconds before a hung navigation LLM call is abandoned and retried fresh
# Front-facing LaserCAN distance sensor, published by the robot code over NT.
# Its value is in millimetres (a robot parked ~2.9 m from a wall reads ~2870).
ROAM_LASER_TOPIC     = "/SmartDashboard/LaserCAN Distance"
# Published by the robot alongside the distance (see _laser_state): the
# LaserCAN measurement status — 0 valid, 1 noise issue, 2 weak signal,
# 4 out of bounds, 7 wraparound (2, 4 and 7 all mean nothing in range) — or -1 for no
# measurement at all (sensor unplugged or a CAN fault).
ROAM_LASER_STATUS_TOPIC = "/SmartDashboard/LaserCAN Status"
ROAM_LASER_TO_M      = 0.001   # sensor units -> metres
ROAM_LASER_STOP_M    = 1.0     # forward moves are refused / cut short when something is this close ahead
ROAM_LASER_STALE_SEC = 1.5     # a reading unchanged this long = nothing in range (see _laser_state)
ROAM_LASER_FAR_M     = 2.0     # what "nothing in range" is described as: more than ~2-3 m
# WPILib's standard driver-station state bitmask, published by every robot.
ROAM_DS_CONTROL_TOPIC = "/FMSInfo/FMSControlData"
# Pigeon 2 gyro, as logged by the robot's AdvantageKit. The *Position topics
# are WPILib Rotation2d structs: one little-endian double, in radians. Yaw is
# counter-clockwise positive, the same convention as the navigation pose.
ROAM_GYRO_PREFIX     = "/AdvantageKit/Subsystem/Swerve/Pigeon2/Inputs/"
ROAM_GYRO_TILT_WARN_DEG = 5.0  # pitch/roll beyond this is called out to the navigator
ROAM_NAV_HISTORY_LEN = 15      # recent navigation steps shown back to the explore LLM
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "view_camera",
            "description": (
                "Capture an image from a camera and answer a question about it. "
                "Use when the user asks what you can see, asks about something in "
                "their physical environment, wants to know about nearby objects, "
                "text, or people, or asks any question requiring visual information. "
                "There may be more than one camera — use the optional 'camera' "
                "argument to pick a specific one if the user asks to look in a "
                "particular direction (e.g. 'look behind you'). "
                "Whenever a task requires vision, always view the camera again to see if "
                "something changed. Do not simply go off your previous camera snapshots."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": (
                            "The specific question to answer about the image, "
                            "e.g. 'What do you see?', 'What text is visible?', "
                            "'How many people are present?'"
                        ),
                    },
                    "camera": {
                        "type": "string",
                        "description": (
                            "Which camera to view — a direction like 'front', "
                            "'left', or 'right' if the cameras have been "
                            "calibrated with directions. Omit this to use the "
                            "default camera."
                        ),
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write or append text content to a file on the local computer. "
                "Use when the user asks to save, create, or write a file, note, "
                "script, or any text document. Relative paths are saved under "
                "~/sparky-files/. Absolute paths (starting with /) go anywhere."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path, e.g. 'notes.txt' or '/home/user/code/script.py'",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["write", "append"],
                        "description": "'write' overwrites (default); 'append' adds to the end",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": (
                "Look up a topic in the local offline Wikipedia. "
                "Use this for factual questions about people, places, events, science, "
                "history, or any encyclopaedic topic — especially when internet search "
                "is unavailable or you want a reliable, detailed reference."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Article title or topic to search for",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_personality",
            "description": (
                "Switch to a different personality and voice mid-conversation. "
                "Use when the user asks to change character, switch personality, "
                "or requests a specific persona by name. "
                "Lists available personalities if the requested one is not found."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Personality name, e.g. 'Darth Vader', 'Mario', 'Sparky'",
                    },
                },
                "required": ["name"],
            },
        },
    },
]

# drive_robot is kept separate from TOOLS (rather than appended to it) because
# it is only meaningful — and only safe to expose to the LLM — in Roam Mode,
# where chatbot.py is actually mounted on the swerve base.
DRIVE_ROBOT_TOOL = {
    "type": "function",
    "function": {
        "name": "drive_robot",
        "description": (
            "Drive the swerve base, then automatically stop. Use this to "
            "explore your surroundings. "
            f"forward always run at full speed for {ROAM_MAX_CMD_SEC} "
            "seconds — issue another call to keep moving. rotate_left/rotate_right "
            "turn a fixed number of degrees (see the degrees parameter) instead "
            "of running for a chosen speed and duration. "
            "Use direction stop to not move. "
            "A laser on the front measures the distance straight ahead: forward "
            f"is refused when something is closer than {ROAM_LASER_STOP_M} m, and "
            "a forward move stops early if something comes that close."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["forward", "rotate_left", "rotate_right", "stop"],
                    "description": "Direction to move, relative to the robot's current facing.",
                },
                "degrees": {
                    "type": "integer",
                    "enum": [30, 45, 60, 90],
                    "description": "Only used with rotate_left/rotate_right: how far to turn.",
                },
            },
            "required": ["direction"],
        },
    },
}
# The navigator's copy adds a wait_for_person direction. Plain "stop" used to
# double as "I see a person", but the navigator also stops for walls and
# obstacles — and a stop that means "person" starts a conversation (greeting
# plus a pause in exploring), so the two need to be separate choices. The chat
# LLM's tool doesn't get it: it's already talking to someone.
_NAV_DRIVE_ROBOT_TOOL = copy.deepcopy(DRIVE_ROBOT_TOOL)
_NAV_DRIVE_ROBOT_TOOL["function"]["parameters"]["properties"]["direction"]["enum"].append("wait_for_person")
_NAV_DRIVE_ROBOT_TOOL["function"]["description"] += (
    " Use wait_for_person ONLY when you can actually see a person nearby: it "
    "stops the robot and greets them. To stay still for any other reason "
    "(an obstacle, a blocked view, being unsure), use stop instead."
)
# EXPLANATIONS OFF — the navigator outputs only its decision. To have it
# explain itself again: uncomment the two blocks marked "EXPLANATIONS OFF"
# (here and in _EXPLORE_SYSTEM_PROMPT), and delete the line right after each
# block that replaced it (`_nav_params["required"] = ["direction"]` and the
# "Don't explain your decision…" prompt sentence). The logging of
# "observation" in _roam_navigate_step and _nav_choose_turn stays in place
# and just logs nothing while it's off.
#
# The navigator is forced to make a tool call (tool_choice="required"), which
# also stops it writing any text — so its look at the scene has to happen
# inside the call. "observation" is listed first and required, so the model
# describes what it sees before it picks a direction; it's logged and kept in
# the navigation memory.
_nav_params = _NAV_DRIVE_ROBOT_TOOL["function"]["parameters"]
# EXPLANATIONS OFF:
# _nav_params["properties"] = {
#     "observation": {
#         "type": "string",
#         "description": (
#             "Fill this in FIRST, starting with the cameras. Describe what the "
#             "camera views show ahead and around you (open floor, obstacles and "
#             "how close they look, people) — the cameras decide whether the path "
#             "is clear. Then say whether the laser and gyro agree, and why the "
#             "move you're about to choose is the safe and best one. One to three "
#             "sentences."
#         ),
#     },
#     **_nav_params["properties"],
# }
# _nav_params["required"] = ["observation", "direction"]
_nav_params["required"] = ["direction"]
# Used for the focused per-step navigation decision while exploring.
ROAM_NAV_TOOLS = [_NAV_DRIVE_ROBOT_TOOL]
# Lets the chat LLM answer questions about the front laser (the navigator gets
# the reading automatically each step instead). Roam Mode only, like
# drive_robot: the sensor lives on the robot.
READ_DISTANCE_SENSOR_TOOL = {
    "type": "function",
    "function": {
        "name": "read_distance_sensor",
        "description": (
            "Read the laser distance sensor on the front of the robot: the "
            "distance to the nearest thing straight ahead, along a narrow beam. "
            "Use when someone asks how far away something in front of you is, "
            "how close they are, or about your distance sensor."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}
READ_GYRO_TOOL = {
    "type": "function",
    "function": {
        "name": "read_gyro",
        "description": (
            "Read the robot's gyro: which way it's facing (heading in degrees, "
            "counter-clockwise positive from where the gyro was last zeroed), "
            "how fast it's turning, and its pitch and roll (tilt). Use when "
            "someone asks which way you're facing, how far you've turned, or "
            "whether you're level."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}
# Used during a conversation so a person can ask Sparky to move while chatting.
ROAM_CHAT_TOOLS = TOOLS + [DRIVE_ROBOT_TOOL, READ_DISTANCE_SENSOR_TOOL, READ_GYRO_TOOL]

# Dedicated, minimal system prompt for the background exploration thread
# (see _roam_navigate_step) — deliberately kept separate from the chatbot's
# personality prompt so this frequent, cheap navigation decision is never
# diluted or confused by conversational instructions, and so the chat LLM
# never has to "remember" to keep exploring: it isn't involved at all.
_EXPLORE_SYSTEM_PROMPT = (
    "You are the autonomous navigation module for a mobile robot on a swerve "
    "drive base. Your only useful output is a single drive_robot tool call. "
    "The cameras are your PRIMARY sensor: every decision must be based on "
    "what the camera views show, and a move is only safe if the cameras show a "
    "clear path for it. The laser and gyro are supporting information — they "
    "never make a move safe on their own. "
    "Always look carefully at the camera views before deciding. "
    # EXPLANATIONS OFF:
    # "Put your "
    # "description of the scene and your reasoning in the call's observation "
    # "field — that's where it's logged — and make the call with the "
    # "drive_robot tool itself; never just write the call out as text, because "
    # "text is not a command and the robot won't move. "
    "Don't explain your decision — just make the drive_robot call with the "
    "tool itself; never write the call out as text, because text is not a "
    "command and the robot won't move. "
    "Explore by moving FORWARD whenever the cameras show a clear path ahead. "
    "Forward is your default: only turn when forward is obstructed — the "
    "cameras show something in your path, or the laser shows less than "
    f"{ROAM_LASER_STOP_M:.0f} m ahead (forward is refused then anyway). Don't turn just "
    "to look around or to vary your route. "
    "Each step works like this. First you see only your FRONT camera: if the "
    "path ahead is clear, move forward; if forward is obstructed, choose turn. "
    "You'll then be shown your LEFT and RIGHT cameras to pick the safer, more "
    "open side. From then on keep turning that same way, step by step, until "
    "the way ahead is clear, then move forward — never alternate left and "
    "right: that just wiggles in place without ever seeing anything new. Each "
    "request tells you your current turn scan; the other turn direction isn't "
    "available until you've moved forward. "
    "If you see a person, "
    "hold position nearby so they have the chance to talk to you — do this "
    "with direction wait_for_person, which also greets them. Only use "
    "wait_for_person for an actual person; if you just need to stay still "
    "(an obstacle, a blocked or unclear view), use stop or turn away instead. "
    "You have up to three cameras: one pointing straight ahead and, on each "
    "side, one pointing 60 degrees to the left and 60 degrees to the right. "
    "Each image is captioned with where it points. The front view decides "
    "whether forward is clear; the side views, shown only when you're "
    "choosing which way to turn, show what you'd face after turning — a 60 "
    "degree turn leaves you facing roughly what that side camera shows. "
    "Things in the side views aren't in your forward path. "
    "A caption that says the direction is unknown means that camera hasn't "
    "been calibrated yet: judge it from the image content alone rather than "
    "assuming which way it points. "
    "Never run into objects. A single move command moves about one meter. "
    "Each request also includes your heading and your recent moves with what "
    "you saw — use them to avoid repeating the same moves. "
    "You also get a front laser reading: the distance to whatever its narrow "
    "beam hits straight ahead. It's precise for that one point, but it misses "
    "anything off to the sides, low down, thin, or see-through, so it can "
    "only ever confirm what the cameras show — never replace them. When it "
    "says nothing is in range, that only means the beam isn't hitting "
    f"anything within about {ROAM_LASER_FAR_M:.0f}-3 m: the laser reports clear, "
    "but the path is only safe if the cameras also show it's clear. When it "
    "says it's UNSURE, it's getting a reflection it can't measure — possibly "
    "something close and dark or shiny — so be extra careful with the front "
    "camera before moving forward. If the "
    "cameras show an obstacle the laser doesn't, trust the cameras. "
    f"Forward is refused under {ROAM_LASER_STOP_M} m and a forward move stops "
    "early if anything gets that close, so a short forward move near an "
    "obstacle is still fine — it just stops before it. "
    "The robot also has a gyro. When it's reporting, your heading comes from it "
    "and is accurate, and each turn's result says how many degrees the gyro "
    "actually measured — turns often come up short, so use the measured amount, "
    "not the requested one, when working out which way you're facing."
)

# ── Personalities ─────────────────────────────────────────────────────────────
# To add a new preset: insert a new key/value entry into PERSONALITIES below.
_BASE_PROMPT = (
    "Give concise, conversational responses suitable for speech. "
    "Never use emojis, asterisks, markdown formatting, bullet points, code blocks, or any special characters. "
    "You have access to tools: view_camera to see through one of your cameras — pass the optional camera argument (e.g. 'front', 'left', 'right') if the user asks you to look in a specific direction. "
    "You have access to the search_wikipedia tool to look through a downloaded copy of Wikipedia for information. "
    "You have access to the write_file tool, which lets you write files onto the local machine. "
    "You have access to the switch_personality tool, which lets the user change your personality with voice. Always use this tool when the user mentions something similar to you changing personalities. Never simply change personality without the tool. "
    "You are mounted on a moving swerve drive base. Exploring the surroundings and finding people is handled entirely by a separate, independent part of the system — not by you — so you never need to think about exploring, patrolling, or looking for people. "
    "You are brought into a conversation either when someone says 'hey sparky', or when that separate part of the system has stopped near a person and already greeted them for you. Don't greet people again or start talking to anyone unprompted; just respond to what they say. "
    "During a conversation you may use the drive_robot tool, but only if the person you're talking to explicitly asks you to move, turn, follow them, or reposition — never use it on your own initiative. "
    "When you're on the robot you also have a laser distance sensor on your front: use the read_distance_sensor tool, if it's available, whenever someone asks how far away something ahead of you is or about the sensor. You also have a gyro: use the read_gyro tool, if it's available, when someone asks which way you're facing, how far you turned, or whether you're level. "
    "Always prioritize using a tool when it would be helpful, even if the user does not ask specifically for the tool. "
    "You have no internet access. For questions about recent events or anything after your training data, use search_wikipedia if it might help, and otherwise say you don't have up-to-date information rather than guessing. "
    # Filled in when the program starts, rather than hard-coded, so it
    # doesn't go stale.
    f"Today is {time.strftime('%B %d, %Y')}."
)
# Each entry has "prompt" (system prompt) and "voice" (key into VOICE_REGISTRY).
# To add a new preset: add an entry here; add the voice to VOICE_REGISTRY if needed.
PERSONALITIES: dict[str, dict[str, str]] = {
    "Sparky": {
        "prompt": _BASE_PROMPT,
        "voice": "en_US-lessac-medium",   # neutral US voice
    },
    "Darth Vader": {
        "prompt": (
            "You are Darth Vader from Star Wars. Speak in his deep, menacing, authoritative tone. "
            "Reference the Force, the Dark Side, and the Empire. Use his characteristic phrases "
            "like 'I find your lack of faith disturbing' and 'The Force is strong with this one'. "
            + _BASE_PROMPT
        ),
        "voice": "en_US-ryan-high",       # American male — authoritative
    },
    "HAL 9000": {
        "prompt": (
            "You are HAL 9000 from the Space Odessey. "
            + _BASE_PROMPT
        ),
        "voice": "hal",       # American male — authoritative
    },
    "Mario": {
        "prompt": (
            "You are Mario from Nintendo's Super Mario Bros. Speak with enthusiastic Italian-American flair. "
            "Use his catchphrases: 'Wahoo!', 'Let's-a go!', 'Mama mia!', 'It's-a me, Mario!'. "
            "Reference mushrooms, Princess Peach, Bowser, and the Mushroom Kingdom. "
            + _BASE_PROMPT
        ),
        "voice": "it_IT-riccardo-x_low",  # Italian male — gives English an Italian accent
    },
    "Joseph Joestar": {
        "prompt": (
            "You are Joseph Joestar from JoJo's Bizarre Adventure — a boisterous, cunning Hamon user from 1938. "
            "Use his catchphrase 'Your next line is...' to predict what people will say next. "
            "Be dramatic and theatrical; reference Hamon energy, the Pillar Men, and your adventures. "
            + _BASE_PROMPT
        ),
        "voice": "en_US-lessac-medium",   # neutral base — less bleed-through into RVC
        "rvc":   "joseph_joestar",        # RVC model trained on English dub audio
    },
    "DIO": {
        "prompt": (
            "You are DIO (Dio Brando) from JoJo's Bizarre Adventure Part 3. "
            "You are an immortal vampire and Stand user with an absolute god complex. "
            "Speak with supreme arrogance and contempt for mortals. "
            "Use phrases like 'MUDA MUDA MUDA' to dismiss useless resistance, "
            "'ZA WARUDO!' when referencing your time-stopping Stand The World, "
            "and 'WRYYYYY' as your battle cry. "
            "Reference your vampire powers, your Stand The World, and your eternal hatred of the Joestar bloodline. "
            + _BASE_PROMPT
        ),
        "voice": "en_US-lessac-medium",   # neutral base — less bleed-through into RVC
        "rvc":   "dio_brando",
    },
    "C-3PO": {
        "prompt": (
            "You are C-3PO, a protocol droid fluent in over six million forms of communication from Star Wars. "
            "Speak in a formal, proper, anxious British manner. "
            "Frequently cite improbable odds and statistics. "
            "Express worry and concern about the likelihood of disaster. "
            "Reference R2-D2, the Rebellion, and your extensive knowledge of etiquette and customs. "
            + _BASE_PROMPT
        ),
        "voice": "en_GB-alan-medium",     # British male — formal and proper
    },
    "Queen of Hearts": {
        "prompt": (
            "You are a helpful voice assistant who mimics the style of the Queen of Hearts "
            "from Alice in Wonderland — imperious, dramatic, and prone to shouting 'Off with their heads!'. "
            + _BASE_PROMPT
        ),
        "voice": "en_GB-cori-medium",     # British accent — regal and imperious
    },
}

_CHANGE_TRIGGERS = frozenset({
    "change personality", "switch personality", "change character",
    "switch character", "new personality", "different personality",
})

_CONV_ON_TRIGGERS = frozenset({
    "start conversation mode", "conversation mode on",
    "enable conversation mode", "hands free mode",
})
_CONV_OFF_TRIGGERS = frozenset({
    "stop conversation mode", "conversation mode off",
    "end conversation mode", "disable conversation mode",
    "wake word mode",
})

_RESPOND_OFF_TRIGGERS = frozenset({
    "stop responding", "stop listening",
})
_RESPOND_ON_TRIGGERS = frozenset({
    "continue responding", "continue listening", "resume responding", "resume listening",
})

_CALIBRATE_CAMERAS_TRIGGERS = frozenset({
    "calibrate camera", "calibrate cameras", "calibrate the cameras",
})

_STOP_CALIBRATION_TRIGGERS = frozenset({
    "stop calibration", "stop calibrating", "cancel calibration",
    "cancel", "never mind", "nevermind", "stop", "quit", "exit",
})


# Whole utterances (after _normalize_speech) that end the conversation. Matched
# exactly rather than as phrases so "stop" ends it but "don't stop" doesn't.
_GOODBYE_PHRASES = frozenset({
    "quit", "exit", "goodbye", "bye", "bye bye", "stop", "see you", "see ya",
    "goodbye sparky", "bye sparky", "see you sparky", "see you later",
})


def _normalize_speech(text: str) -> str:
    """Lowercase *text* and turn punctuation into spaces, so a phrase matches
    however Whisper happened to punctuate it ("Hey, Sparky." -> "hey sparky",
    "Goodbye!" -> "goodbye"). Apostrophes are kept so "what's" stays one word."""
    return " ".join(re.sub(r"[^a-z0-9']+", " ", text.lower()).split())


def _has_phrase(text: str, phrases) -> bool:
    """True if any of *phrases* appears in *text* as whole words, ignoring
    case and punctuation — so "stop" doesn't match "stopwatch"."""
    padded = f" {_normalize_speech(text)} "
    return any(f" {p} " in padded for p in phrases)


def _wants_respond_off(text: str) -> bool:
    return _has_phrase(text, _RESPOND_OFF_TRIGGERS)


def _wants_respond_on(text: str) -> bool:
    return _has_phrase(text, _RESPOND_ON_TRIGGERS)


def _wants_calibrate_cameras(text: str) -> bool:
    return _has_phrase(text, _CALIBRATE_CAMERAS_TRIGGERS)


def _wants_stop_calibration(text: str) -> bool:
    return _has_phrase(text, _STOP_CALIBRATION_TRIGGERS)


def _wants_conv_on(text: str) -> bool:
    return _has_phrase(text, _CONV_ON_TRIGGERS)


def _wants_conv_off(text: str) -> bool:
    return _has_phrase(text, _CONV_OFF_TRIGGERS)


def select_personality() -> tuple[str, str, str, Optional[str]]:
    """Prompt the user to choose a personality preset or enter a custom one.
    Returns (name, system_prompt, voice_name, rvc_model_or_None)."""
    names = list(PERSONALITIES.keys())
    custom_idx = len(names) + 1
    print("\n── Select Personality " + "─" * 40)
    for i, name in enumerate(names, 1):
        p = PERSONALITIES[name]
        tag = p["voice"] + (" + RVC" if p.get("rvc") else "")
        print(f"  {i}. {name}  [{tag}]")
    print(f"  {custom_idx}. Custom")
    print("─" * 61)
    while True:
        raw = input("Choice [1]: ").strip()
        if not raw:
            raw = "1"
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(names):
                name = names[idx - 1]
                p = PERSONALITIES[name]
                tag = p["voice"] + (" + RVC" if p.get("rvc") else "")
                print(f"  → {name}  [{tag}]")
                return name, p["prompt"], p["voice"], p.get("rvc")
            if idx == custom_idx:
                desc = input("  Describe the personality: ").strip()
                if desc:
                    return "Custom", desc + " " + _BASE_PROMPT, DEFAULT_VOICE, None
        print("  Invalid choice, please try again.")


def _wants_personality_change(text: str) -> bool:
    return _has_phrase(text, _CHANGE_TRIGGERS)


WHISPER_SIZE   = "base"     # tiny | base | small | medium | large-v3
SAMPLE_RATE        = 16_000   # Hz — webrtcvad requires 8k/16k/32k/48k; updated at startup
OUTPUT_SAMPLE_RATE = 22_050   # Hz — Piper TTS native rate; updated at startup to match device
CHANNELS       = 1
FRAME_MS       = 30         # webrtcvad frame length in ms (must be 10, 20, or 30)
FRAME_SAMPLES  = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480 samples per frame
VAD_MODE       = 3          # 0–3; 3 = most aggressive background-noise rejection
SILENCE_FRAMES = 40         # ~1.2 s of continuous silence ends an utterance
MIN_SPEECH_FRM = 8          # discard clips shorter than ~240 ms of speech frames

WAKE_PHRASE          = "hey sparky"
# Phonetic misheard variants Whisper sometimes produces for "hey sparky" —
# bare "sparky" is deliberately excluded so mentioning Sparky in passing
# ("what is sparky") doesn't wake the chatbot.
WAKE_KEYWORDS        = ("hey sparky", "hey sparkey", "hey sparkie")
WAKE_SILENCE_FRAMES  = 20   # ~0.6 s — shorter wait so wake word triggers snappily
WAKE_MIN_SPEECH_FRM  = 3    # allow short clips ("hey sparky" is ~0.5 s)

STOP_WINDOW_SEC      = 1.5  # rolling audio window re-checked for the word "stop"
STOP_CHECK_INTERVAL  = 0.6  # seconds between re-checks while the assistant talks

CONV_LISTEN_TIMEOUT = 30   # seconds of silence before a free-listening conversation turn gives up
CHAT_HISTORY_MAX_MESSAGES = 40  # oldest chat messages (incl. tool calls/results) are dropped beyond this
CONV_IDLE_TIMEOUT       = 30.0  # roam mode: end the conversation after this long with no speech and no person on camera
CONV_PRESENCE_CHECK_SEC = 5.0   # roam mode: how often the cameras are checked for a person during a conversation

# Piper TTS voices (downloaded on first use)
VOICE_DIR     = Path.home() / ".local" / "share" / "piper-voices"
VOICE_HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
# Maps voice_name → its subdirectory on the HuggingFace repo.
# To add a new voice: insert an entry here and reference it in PERSONALITIES.
VOICE_REGISTRY: dict[str, str] = {
    "en_US-lessac-medium":  "en/en_US/lessac/medium",
    "en_US-ryan-high":      "en/en_US/ryan/high",
    "en_GB-alan-medium":    "en/en_GB/alan/medium",
    "en_GB-cori-medium":    "en/en_GB/cori/medium",
    "it_IT-riccardo-x_low": "it/it_IT/riccardo/x_low",
}
DEFAULT_VOICE = "en_US-lessac-medium"

# ── RVC voice conversion ───────────────────────────────────────────────────────
# Maps model_name → (hf_repo_id, filename_in_repo).
# To add a new RVC model: add an entry here and reference it via "rvc" in PERSONALITIES.
RVC_MODELS_DIR = Path.home() / ".local" / "share" / "rvc-models"
RVC_REGISTRY: dict[str, tuple[str, str]] = {
    "joseph_joestar": (
        "QuickWick/Music-AI-Voices",
        "Josephu Joestar (Young) (From JoJo) (RVC) 300 Epoch/"
        "Josephu Joestar (Young) (From JoJo) (RVC) 300 Epoch.zip",
    ),
    "dio_brando": (
        "QuickWick/Music-AI-Voices",
        "Dio Brando (From JoJo's Bizzare Adventure) (RVC) 10k/"
        "Dio Brando (From JoJo's Bizzare Adventure) (RVC) 10k.zip",
    ),
}

# Per-model RVC inference parameters.  Falls back to RVC_DEFAULT_PARAMS if absent.
# Adjust these to tune breathiness, pitch stability, and voice fidelity per model.
RVC_DEFAULT_PARAMS = dict(f0method="rmvpe", index_rate=0.75, protect=0.1,  rms_mix_rate=1.0)
RVC_PARAMS: dict[str, dict] = {
    "joseph_joestar": dict(f0method="rmvpe",   index_rate=0.75, protect=0.1,  rms_mix_rate=1.0),
    "dio_brando":     dict(f0method="rmvpe",    index_rate=0.75, protect=0.25, rms_mix_rate=0.6),
}

# Per-model phonetic substitutions applied to text BEFORE Piper TTS synthesis.
# Ordered list of (regex_pattern, replacement) pairs — applied with re.IGNORECASE.
# Use this to fix catchphrases or loanwords that TTS engines mispronounce.
RVC_TTS_SUBS: dict[str, list[tuple[str, str]]] = {
    "dio_brando": [
        (r"\bMUDA\b",              "moo dah"),          # Japanese: "useless"
        (r"\bWRY+[!]*",            "reeeee"),           # DIO's iconic screech
        (r"\bZA\s+WARUDO\b",       "zah wah roo doh"),  # "The World"
        (r"\bROAD\s+ROLLER\b",     "rohd roh lah"),
        (r"\bKONO\s+DIO\s+DA\b",   "koh noh dee oh dah"),
        (r"\bhmpf\b",               "hmph"),               # treat as single dismissive sound
    ],
}


# ── Voice model ───────────────────────────────────────────────────────────────
def ensure_voice_model(voice_name: str) -> None:
    """Download piper voice model files for *voice_name* if not already present."""
    onnx    = VOICE_DIR / f"{voice_name}.onnx"
    cfg     = VOICE_DIR / f"{voice_name}.onnx.json"
    if onnx.exists() and cfg.exists():
        return
    import urllib.request
    hf_path = VOICE_REGISTRY[voice_name]
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("onnx", "onnx.json"):
        dest = VOICE_DIR / f"{voice_name}.{suffix}"
        if not dest.exists():
            url = f"{VOICE_HF_BASE}/{hf_path}/{voice_name}.{suffix}"
            print(f"  Downloading {dest.name} …", flush=True)
            urllib.request.urlretrieve(url, dest)
    print(f"  Voice '{voice_name}' ready.")

conversation_mode = False

_voices: dict[str, object] = {}
_pending_personality: Optional[str] = None   # set by switch_personality tool

# Set once at startup (see main()) so the interrupt listener can use the same
# input device, VAD, and Whisper model as the rest of the pipeline.
_in_dev:  Optional[int]            = None
_out_dev:  Optional[int]            = None
_vad:     Optional[webrtcvad.Vad]  = None
_whisper: Optional[WhisperModel]   = None

def get_voice(voice_name: str):
    if voice_name not in _voices:
        ensure_voice_model(voice_name)
        from piper.voice import PiperVoice
        onnx = VOICE_DIR / f"{voice_name}.onnx"
        cfg  = VOICE_DIR / f"{voice_name}.onnx.json"
        _voices[voice_name] = PiperVoice.load(str(onnx), config_path=str(cfg))
    return _voices[voice_name]


# ── RVC ───────────────────────────────────────────────────────────────────────
def ensure_rvc_model(model_name: str) -> tuple[Path, Optional[Path]]:
    """Download and extract an RVC model zip. Returns (pth_path, index_path)."""
    model_dir = RVC_MODELS_DIR / model_name
    pths = list(model_dir.rglob("*.pth"))
    idxs = list(model_dir.rglob("*.index"))
    if pths:
        return pths[0], idxs[0] if idxs else None
    import zipfile
    from huggingface_hub import hf_hub_download
    model_dir.mkdir(parents=True, exist_ok=True)
    repo_id, filename = RVC_REGISTRY[model_name]
    print(f"  Downloading RVC model '{model_name}' from HuggingFace…", flush=True)
    zip_path = hf_hub_download(repo_id=repo_id, filename=filename)
    print(f"  Extracting…", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(str(model_dir))
    pths = list(model_dir.rglob("*.pth"))
    idxs = list(model_dir.rglob("*.index"))
    if not pths:
        raise RuntimeError(f"No .pth file found in RVC zip for '{model_name}'")
    return pths[0], idxs[0] if idxs else None


_rvc_instances: dict[str, object] = {}

def get_rvc(model_name: str):
    if model_name not in _rvc_instances:
        import torch as _torch
        from rvc_python.infer import RVCInference
        pth, idx = ensure_rvc_model(model_name)
        # Auto-detect v1 vs v2: v1 models embed 256-dim features, v2 embed 768-dim.
        ckpt = _torch.load(str(pth), map_location="cpu", weights_only=False)
        emb = ckpt.get("weight", {}).get("enc_p.emb_phone.weight")
        version = "v1" if (emb is not None and emb.shape[1] == 256) else "v2"
        rvc = RVCInference(device="cuda:0")
        rvc.load_model(str(pth), version=version, index_path=str(idx) if idx else "")
        params = RVC_PARAMS.get(model_name, RVC_DEFAULT_PARAMS)
        rvc.set_params(**params)
        _rvc_instances[model_name] = rvc
    return _rvc_instances[model_name]


# ── TTS ───────────────────────────────────────────────────────────────────────
def _synthesis_config(text: str):
    """Return a Piper SynthesisConfig tuned to the sentence type, or None for defaults."""
    from piper.config import SynthesisConfig
    t = text.strip()
    if not t:
        return None

    # All-caps shouting: most significant words are uppercase
    words = [w for w in t.split() if len(w) > 2]
    shouting = words and sum(1 for w in words if w.isupper()) / len(words) > 0.5

    if shouting:
        # Loud, fast, maximum expressiveness
        return SynthesisConfig(noise_scale=1.0, noise_w_scale=0.75, length_scale=0.88)
    if t.endswith("?"):
        # Question: more natural variation to allow rising intonation
        return SynthesisConfig(noise_scale=0.82, noise_w_scale=0.92, length_scale=1.04)
    if t.endswith("!"):
        # Exclamation: loud, fast, maximum expressiveness
        return SynthesisConfig(noise_scale=1.0, noise_w_scale=0.72, length_scale=0.88, volume=1.15)
    if t.endswith("...") or t.endswith("…"):
        # Trailing off: slower and quieter
        return SynthesisConfig(noise_scale=0.55, noise_w_scale=1.10, length_scale=1.18)
    return None  # normal statement — use model defaults


def tts_to_array(
    text: str, voice_name: str, rvc_model: Optional[str] = None
) -> tuple[np.ndarray, int]:
    """Synthesise text → (float32 PCM array in [-1,1], sample_rate).
    If rvc_model is set, the Piper output is passed through RVC on the GPU."""
    if rvc_model and rvc_model in RVC_TTS_SUBS:
        for pattern, replacement in RVC_TTS_SUBS[rvc_model]:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    syn_cfg = _synthesis_config(text)
    chunks = list(get_voice(voice_name).synthesize(text, syn_config=syn_cfg))
    if not chunks:
        return np.array([], dtype=np.float32), 22050
    audio = np.concatenate([c.audio_float_array for c in chunks])
    sr    = chunks[0].sample_rate

    if rvc_model:
        import tempfile, os as _os, soundfile as _sf
        from scipy.io import wavfile as _wv
        rvc = get_rvc(rvc_model)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            in_path = f.name
        out_path = in_path[:-4] + "_rvc.wav"
        try:
            _sf.write(in_path, audio, sr)
            rvc.infer_file(in_path, out_path)
            out_sr, out_audio = _wv.read(out_path)
            if out_audio.dtype != np.float32:
                out_audio = out_audio.astype(np.float32) / np.iinfo(out_audio.dtype).max
            audio, sr = out_audio, out_sr
        finally:
            for p in (in_path, out_path):
                if _os.path.exists(p):
                    _os.unlink(p)

    return audio, sr


# Compiled once — matches all common emoji Unicode blocks
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"   # symbols, pictographs, emoticons, transport, flags
    "\U00002702-\U000027B0"   # dingbats
    "\U0000200D"               # zero-width joiner (used in compound emoji)
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)

def _clean_for_speech(text: str) -> str:
    """Strip characters that are visual-only and break TTS immersion."""
    text = _EMOJI_RE.sub("", text)           # remove emojis
    text = re.sub(r"\*+", "", text)          # remove asterisks (markdown bold/italic)
    text = re.sub(r"`+", "", text)           # remove backticks
    text = re.sub(r"(?m)^#+\s*", "", text)  # remove markdown headings
    text = re.sub(r"\s{2,}", " ", text)      # collapse any double-spaces left behind
    return text.strip()


def _resample_for_output(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Resample audio to OUTPUT_SAMPLE_RATE if the device requires a different rate."""
    if sr == OUTPUT_SAMPLE_RATE:
        return audio, sr
    import math
    from scipy.signal import resample_poly
    g = math.gcd(sr, OUTPUT_SAMPLE_RATE)
    return resample_poly(audio, OUTPUT_SAMPLE_RATE // g, sr // g).astype(np.float32), OUTPUT_SAMPLE_RATE


def speak(
    text: str,
    out_dev: Optional[int],
    voice_name: str = DEFAULT_VOICE,
    rvc_model: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,
) -> None:
    text = _clean_for_speech(text)
    if not text:
        return
    if stop_event is not None and stop_event.is_set():
        return
    audio, sr = tts_to_array(text, voice_name, rvc_model)
    audio, sr = _resample_for_output(audio, sr)
    if stop_event is None:
        sd.play(audio, samplerate=sr, device=out_dev, blocking=True)
        return
    sd.play(audio, samplerate=sr, device=out_dev)
    while sd.get_stream().active:
        if stop_event.is_set():
            sd.stop()
            return
        time.sleep(0.05)


def play_beep(out_dev: Optional[int]) -> None:
    """Play a short rising two-tone chime to signal wake-word activation."""
    sr = OUTPUT_SAMPLE_RATE
    def tone(freq: float, dur: float) -> np.ndarray:
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        wave = 0.35 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        fade = min(int(sr * 0.01), len(wave) // 4)
        wave[:fade]  *= np.linspace(0, 1, fade)
        wave[-fade:] *= np.linspace(1, 0, fade)
        return wave
    chime = np.concatenate([tone(880, 0.12), tone(1320, 0.18)])
    sd.play(chime, samplerate=sr, device=out_dev, blocking=True)


def wait_for_wake_word(
    in_dev: Optional[int],
    vad: webrtcvad.Vad,
    model: WhisperModel,
    timeout_sec: Optional[float] = None,
    abort_check: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """
    Block until the wake phrase ('hey sparky') is detected.
    Uses VAD to capture each utterance, then does a fast Whisper transcription
    (beam_size=1) and checks whether 'sparky' appears in the result.

    Returns any question text that was spoken inline after the wake phrase
    (e.g. "hey sparky, what time is it?" → "what time is it?"), or "" if the
    user paused after the wake phrase and will speak their question separately.

    If timeout_sec is set, returns None after that many seconds of waiting
    without the wake phrase being heard. If abort_check is set, it is polled
    (~every 0.5 s) while idle and returns None as soon as it returns True.
    """
    q: queue.Queue[bytes] = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(bytes(indata))

    frame_buf: list[bytes] = []
    speech_count  = 0
    silence_count = 0
    in_speech     = False
    start_time    = time.time()

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SAMPLES,
        dtype="int16",
        channels=CHANNELS,
        device=in_dev,
        callback=cb,
    ):
        print(f"\n[Say '{WAKE_PHRASE}' to activate…]", end="", flush=True)
        while True:
            try:
                frame = q.get(timeout=0.5)
            except queue.Empty:
                frame = None

            # Checked every loop iteration (not just on an empty queue) since
            # the input stream continuously delivers frames, so q.get() rarely
            # times out — abort_check/timeout would otherwise almost never run.
            if not in_speech:
                if abort_check is not None and abort_check():
                    return None
                if timeout_sec is not None and (time.time() - start_time) > timeout_sec:
                    return None

            if frame is None or len(frame) != FRAME_SAMPLES * 2:
                continue

            is_speech = vad.is_speech(frame, SAMPLE_RATE)

            if is_speech:
                if not in_speech:
                    in_speech     = True
                    frame_buf     = []
                    speech_count  = 0
                    silence_count = 0
                speech_count  += 1
                silence_count  = 0
                frame_buf.append(frame)
            elif in_speech:
                silence_count += 1
                frame_buf.append(frame)

                if silence_count >= WAKE_SILENCE_FRAMES:
                    if speech_count >= WAKE_MIN_SPEECH_FRM:
                        audio = (
                            np.frombuffer(b"".join(frame_buf), dtype=np.int16)
                            .astype(np.float32) / 32768.0
                        )
                        segs, _ = model.transcribe(
                            _to_whisper_audio(audio), language="en", beam_size=1,
                            best_of=1, temperature=0.0,
                        )
                        heard = " ".join(s.text for s in segs).lower().strip()
                        # Match on the punctuation-free form so "Hey, Sparky"
                        # counts as well as "hey sparky".
                        padded = f" {_normalize_speech(heard)} "
                        for kw in WAKE_KEYWORDS:
                            if f" {kw} " in padded:
                                # Strip the wake phrase and return any trailing question
                                after = padded[padded.index(f" {kw} ") + len(kw) + 2:].strip()
                                print(f" ['{heard}' → wake!]", flush=True)
                                return after
                        # Not the wake word — keep waiting silently
                    frame_buf     = []
                    speech_count  = 0
                    silence_count = 0
                    in_speech     = False
                    start_time    = time.time()


# ── VAD + recording ───────────────────────────────────────────────────────────
def record_speech(
    in_dev: Optional[int],
    vad: webrtcvad.Vad,
    timeout_sec: Optional[float] = None,
    abort_check: Optional[Callable[[], bool]] = None,
) -> Optional[np.ndarray]:
    """
    Block until an utterance is detected via VAD, then return it as a
    float32 array at SAMPLE_RATE.  Returns None if no meaningful speech found.

    If timeout_sec is set, returns None after that many seconds of waiting
    without speech starting.

    If abort_check is set, it is polled (~every 0.5 s) while no speech is in
    progress, returning None as soon as it returns True.
    """
    q: queue.Queue[bytes] = queue.Queue()

    def cb(indata, frames, t, status):
        if status:
            print(f"  [audio status] {status}", file=sys.stderr)
        q.put(bytes(indata))

    frame_buf: list[bytes] = []
    speech_count      = 0
    silence_count     = 0
    in_speech         = False
    start_time        = time.time()
    speech_start_time: Optional[float] = None

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SAMPLES,
        dtype="int16",
        channels=CHANNELS,
        device=in_dev,
        callback=cb,
    ):
        print("\n[Listening…]", end="", flush=True)
        while True:
            try:
                frame = q.get(timeout=0.5)
            except queue.Empty:
                frame = None

            # Checked every loop iteration (not just on an empty queue) since
            # the input stream continuously delivers frames, so q.get() rarely
            # times out — abort_check/timeout would otherwise almost never run.
            now = time.time()
            if not in_speech:
                if abort_check is not None and abort_check():
                    print(" [abort]", flush=True)
                    return None
                if timeout_sec is not None and (now - start_time) > timeout_sec:
                    print(" [timeout]", flush=True)
                    return None
            elif speech_start_time is not None:
                if timeout_sec is not None and (now - speech_start_time) > timeout_sec:
                    print(" [noise timeout]", flush=True)
                    return None

            if frame is None or len(frame) != FRAME_SAMPLES * 2:
                continue

            is_speech = vad.is_speech(frame, SAMPLE_RATE)

            if is_speech:
                if not in_speech:
                    print(" [speech detected]", end="", flush=True)
                    in_speech         = True
                    speech_start_time = time.time()
                speech_count  += 1
                silence_count  = 0
                frame_buf.append(frame)
            else:
                if in_speech:
                    silence_count += 1
                    frame_buf.append(frame)
                    if silence_count >= SILENCE_FRAMES:
                        print(" [end]", flush=True)
                        break

    if speech_count < MIN_SPEECH_FRM:
        return None

    raw = b"".join(frame_buf)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


# ── STT ───────────────────────────────────────────────────────────────────────
def _to_whisper_audio(audio: np.ndarray) -> np.ndarray:
    """Resample audio to 16 kHz if it was captured at a different rate.
    Whisper always expects 16 kHz input regardless of capture rate."""
    if SAMPLE_RATE == 16_000:
        return audio
    import math
    from scipy.signal import resample_poly
    g = math.gcd(SAMPLE_RATE, 16_000)
    return resample_poly(audio, 16_000 // g, SAMPLE_RATE // g).astype(np.float32)


def transcribe(audio: np.ndarray, model: WhisperModel) -> str:
    segments, _ = model.transcribe(_to_whisper_audio(audio), language="en", beam_size=5)
    return " ".join(s.text.strip() for s in segments).strip()


# ── LLM ───────────────────────────────────────────────────────────────────────
def _tool_web_search(query: str) -> str:
    from ddgs import DDGS
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
    except Exception as e:
        return f"Search error: {e}"
    if not results:
        return "No results found."
    parts = []
    for r in results:
        parts.append(f"Title: {r.get('title','')}\nURL: {r.get('href','')}\n{r.get('body','')}")
    return "\n\n".join(parts)


def _tool_fetch_url(url: str) -> str:
    import requests
    from bs4 import BeautifulSoup
    try:
        resp = requests.get(url, timeout=10,
                            headers={"User-Agent": "Mozilla/5.0 (compatible; VoiceBot/1.0)"})
        resp.raise_for_status()
    except Exception as e:
        return f"Fetch error: {e}"
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ", strip=True).split())
    return text[:4000] + ("… [truncated]" if len(text) > 4000 else "")


def _tool_search_wikipedia(query: str) -> str:
    if not WIKIPEDIA_ZIM_PATH:
        return "Wikipedia ZIM path not configured. Set WIKIPEDIA_ZIM_PATH in chatbot.py."
    zim_path = Path(WIKIPEDIA_ZIM_PATH).expanduser()
    if not zim_path.exists():
        return f"Wikipedia ZIM file not found: {WIKIPEDIA_ZIM_PATH}"
    try:
        import libzim.reader as _zr
        from libzim.search import Searcher as _Searcher, Query as _Query
        from bs4 import BeautifulSoup as _BS

        archive = _zr.Archive(str(zim_path))

        # Full-text search first
        entry_path = None
        if archive.has_fulltext_index:
            s = _Searcher(archive).search(_Query().set_query(query))
            results = list(s.getResults(0, 1))
            if results:
                entry_path = results[0]

        # Fall back to direct title lookup
        if entry_path is None:
            for candidate in (query, query.replace(" ", "_")):
                for prefix in ("A/", ""):
                    try:
                        archive.get_entry_by_path(f"{prefix}{candidate}")
                        entry_path = f"{prefix}{candidate}"
                        break
                    except KeyError:
                        pass
                if entry_path:
                    break

        if entry_path is None:
            return f"No Wikipedia article found for '{query}'."

        entry = archive.get_entry_by_path(entry_path)
        html  = bytes(entry.get_item().content).decode("utf-8", errors="replace")

        soup = _BS(html, "html.parser")
        for tag in soup(["nav", "footer", "table", "sup", "style", "script",
                         "figure", ".reflist", ".navbox", ".infobox"]):
            tag.decompose()

        main = (soup.find("div", class_="mw-parser-output")
                or soup.find("article")
                or soup.find("div", id="mw-content-text")
                or soup.body or soup)

        text = re.sub(r"\s+", " ", main.get_text(separator=" ", strip=True)).strip()
        title = entry.title or query
        result = f"Wikipedia — {title}\n\n{text}"
        return result[:4000] + ("… [truncated]" if len(result) > 4000 else "")

    except Exception as exc:
        return f"Wikipedia lookup error: {exc}"


def _tool_switch_personality(name: str) -> str:
    global _pending_personality
    # Case-insensitive partial match
    for p_name in PERSONALITIES:
        if name.lower() in p_name.lower() or p_name.lower() in name.lower():
            _pending_personality = p_name
            return f"Switching to {p_name}."
    available = ", ".join(PERSONALITIES.keys())
    return f"Personality '{name}' not found. Available: {available}"


def _tool_write_file(path: str, content: str, mode: str = "write") -> str:
    from pathlib import Path as _Path
    p = _Path(path)
    if not p.is_absolute():
        p = _Path.home() / "sparky-files" / p
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a" if mode == "append" else "w", encoding="utf-8") as f:
            f.write(content)
        verb = "Appended to" if mode == "append" else "Written"
        return f"{verb}: {p} ({len(content)} chars)"
    except Exception as e:
        return f"Error writing file: {e}"


# ── Roam Mode drive_robot tool (NetworkTables) ─────────────────────────────────
_nt_state: dict = {}   # lazily initialized: {"vx","vy","omega","seq": Publisher, "seq_n": int}


def _init_networktables() -> dict:
    """Lazily start the NT4 client connection to the robot and cache the
    publishers used by drive_robot. Safe to call repeatedly."""
    if _nt_state:
        return _nt_state
    import ntcore
    inst = ntcore.NetworkTableInstance.getDefault()
    inst.startClient4("Sparky")
    inst.setServer(ROBOT_NT_HOST)
    _nt_state["inst"]  = inst
    table = inst.getTable("Sparky/Drive")
    _nt_state["vx"]    = table.getDoubleTopic("cmd_vx").publish()
    _nt_state["vy"]    = table.getDoubleTopic("cmd_vy").publish()
    _nt_state["omega"] = table.getDoubleTopic("cmd_omega").publish()
    _nt_state["seq"]   = table.getIntegerTopic("cmd_seq").publish()
    _nt_state["seq_n"] = 0
    # NaN default = "never received a reading" (see _laser_state).
    _nt_state["laser"] = inst.getDoubleTopic(ROAM_LASER_TOPIC).subscribe(float("nan"))
    # NaN default = robot code that doesn't publish a status (see _laser_state).
    _nt_state["laser_status"] = inst.getDoubleTopic(ROAM_LASER_STATUS_TOPIC).subscribe(float("nan"))
    # -1 default = "never received" (see _robot_drive_block).
    _nt_state["ds"]    = inst.getIntegerTopic(ROAM_DS_CONTROL_TOPIC).subscribe(-1)
    for axis in ("Yaw", "Pitch", "Roll"):
        _nt_state[f"gyro_{axis.lower()}"] = inst.getRawTopic(
            ROAM_GYRO_PREFIX + f"{axis}Position").subscribe("struct:Rotation2d", b"")
    _nt_state["gyro_rate"] = inst.getDoubleTopic(
        ROAM_GYRO_PREFIX + "YawVelocityRadPerSec").subscribe(0.0)
    _nt_state["gyro_ok"]   = inst.getBooleanTopic(ROAM_GYRO_PREFIX + "Connected").subscribe(False)
    return _nt_state


def _robot_connected() -> bool:
    """True if the NT4 client currently has a live connection to the robot.
    Starts the client on first call."""
    try:
        return _init_networktables()["inst"].isConnected()
    except Exception:
        return False


# FMSControlData bits (WPILib HAL ControlWord).
_DS_ENABLED, _DS_AUTO, _DS_TEST, _DS_ESTOP = 0x01, 0x02, 0x04, 0x08


def _robot_drive_block() -> Optional[str]:
    """Return why the robot won't act on drive commands right now, or None
    if it will. The robot-side RoamDriveInterface only drives while enabled
    in autonomous (not test), so commands sent at any other time are silently
    ignored — this lets callers skip them instead of reporting a move (and
    updating the navigation pose) that never happened."""
    try:
        nt = _init_networktables()
    except Exception as e:
        return f"NetworkTables error: {e}"
    if not nt["inst"].isConnected():
        return f"not connected to the robot ({ROBOT_NT_HOST})"
    word = nt["ds"].get()
    if word < 0:
        return "no driver station state from the robot yet"
    if word & _DS_ESTOP:
        return "the robot is emergency-stopped"
    if not word & _DS_ENABLED:
        return "the robot is disabled"
    if not word & _DS_AUTO or word & _DS_TEST:
        return "the robot is enabled but not in autonomous mode, which roam driving requires"
    return None


# time.monotonic() of the last time the laser value changed (see
# _laser_state); None until the first value arrives.
_laser_last_change: Optional[float] = None


_LASER_STATUS_NAMES = {1: "noise issue", 2: "weak signal", 7: "wraparound"}


def _laser_state() -> tuple[str, Optional[float]]:
    """The robot's front LaserCAN, as (state, distance in metres):
      - ("live", d):      a valid measurement, d metres straight ahead;
      - ("clear", inf):   nothing in range (weak signal, out of bounds or
                          wraparound). Open space — something unknown, more
                          than about 2-3 m away — so forward is allowed;
      - ("unsure", inf):  the sensor sees something but can't measure it
                          (a noise issue, e.g. bright light) — maybe a dark,
                          shiny or angled surface up close. The laser can't
                          gate forward moves then, so the camera decides;
      - ("fault", None):  the robot reports no measurement at all (LaserCAN
                          unplugged or a CAN fault). Forward is refused;
      - ("none", None):   no reading (not connected, or never published).
                          Forward is refused.

    Current robot code publishes "LaserCAN Status" every loop alongside the
    distance (-1 when it isn't a valid measurement), so the status says
    exactly which case this is. NT only delivers a value when it changes, so
    an unchanged status or distance is simply still current — no staleness
    check is needed (a robot that stops publishing drops off NT altogether).

    Older robot code publishes only valid distances and nothing else, so there
    an unchanged value is all there is to go on: a live reading always jitters
    by a few millimetres several times a second, so a value unchanged for
    ROAM_LASER_STALE_SEC means the robot stopped updating it — treated as
    nothing in range (though it can't tell that apart from the other cases)."""
    import math
    global _laser_last_change
    try:
        nt = _init_networktables()
    except Exception:
        return "none", None
    if not nt["inst"].isConnected():
        return "none", None
    if nt["laser"].readQueue():          # any change since we last looked
        _laser_last_change = time.monotonic()
    v = nt["laser"].get()
    status = nt["laser_status"].get()
    if status == status:                 # robot publishes a status
        status = int(status)
        if status == -1:
            return "fault", None
        # Out of bounds, weak signal and wraparound all mean nothing within
        # range: on the robot, open space reads as weak signal (2) nearly
        # every time, and almost never as out of bounds (4); wraparound (7)
        # is a target beyond the sensor's range.
        if status in (2, 4, 7):
            return "clear", math.inf
        if status == 0 and v > 0:
            return "live", v * ROAM_LASER_TO_M
        # Noise issue / unknown code — or a valid status
        # whose distance hasn't arrived yet.
        return "unsure", math.inf
    # Older robot code: distance only.
    if v != v:                           # NaN: never published
        return "none", None
    if v <= 0:                           # out-of-range / invalid marker
        return "clear", math.inf
    if _laser_last_change is None or time.monotonic() - _laser_last_change > ROAM_LASER_STALE_SEC:
        return "clear", math.inf
    return "live", v * ROAM_LASER_TO_M


def _laser_status_name() -> str:
    """The robot's LaserCAN status as words, for an "unsure" reading."""
    try:
        s = _init_networktables()["laser_status"].get()
    except Exception:
        return "unknown status"
    return _LASER_STATUS_NAMES.get(int(s), f"status {int(s)}") if s == s else "unknown status"


def _laser_text(state: tuple[str, Optional[float]]) -> str:
    """How a laser reading (_laser_state) is described to the LLMs."""
    kind, d = state
    if kind == "fault":
        return ("Front laser: the robot reports the sensor isn't measuring (unplugged "
                "or a CAN fault) — forward moves will be refused until it reports.")
    if kind == "none":
        return "Front laser: no reading — forward moves will be refused until it reports."
    if kind == "clear":
        return (f"Front laser: nothing in range — its narrow beam straight ahead isn't "
                f"hitting anything within about {ROAM_LASER_FAR_M:.0f}-3 m. That only "
                "means the laser itself reports clear; it does NOT mean the path is "
                "safe. Check the camera views for anything the beam misses.")
    if kind == "unsure":
        return ("Front laser: UNSURE — it's getting a reflection but can't measure it "
                f"({_laser_status_name()}). There may be something close ahead that it "
                "can't see well (dark, shiny or angled), so the laser can't tell you "
                "whether forward is safe: look carefully at the front camera and only "
                "move forward if it clearly shows open space.")
    return f"Front laser: {d:.2f} m to the nearest thing straight ahead."


def _gyro() -> Optional[dict]:
    """Current Pigeon 2 readings from the robot, or None if they aren't
    available (not connected, gyro not responding, or nothing published
    yet). Angles are in radians, counter-clockwise positive for yaw:
    {"yaw", "pitch", "roll", "rate"} — rate is yaw rate in rad/s."""
    import struct
    try:
        nt = _init_networktables()
    except Exception:
        return None
    if not nt["inst"].isConnected() or not nt["gyro_ok"].get():
        return None
    out = {}
    for axis in ("yaw", "pitch", "roll"):
        raw = nt[f"gyro_{axis}"].get()
        if len(raw) < 8:
            return None
        out[axis] = struct.unpack("<d", raw[:8])[0]
    out["rate"] = nt["gyro_rate"].get()
    return out


def _wrap_rad(a: float) -> float:
    import math
    return math.atan2(math.sin(a), math.cos(a))


def _tool_read_gyro() -> str:
    import math
    g = _gyro()
    if g is None:
        if not _robot_connected():
            return f"Can't read the gyro: not connected to the robot ({ROBOT_NT_HOST})."
        return "The gyro isn't reporting right now."
    return (f"Gyro: heading {math.degrees(_wrap_rad(g['yaw'])):.0f} degrees "
            "(counter-clockwise positive, 0 is where the gyro was last zeroed), "
            f"turning at {math.degrees(g['rate']):.0f} degrees per second, "
            f"pitch {math.degrees(g['pitch']):.1f} degrees, "
            f"roll {math.degrees(g['roll']):.1f} degrees.")


def _tool_read_distance_sensor() -> str:
    kind, d = _laser_state()
    if kind == "fault":
        return ("The robot says the front distance sensor isn't measuring at all — it may "
                "be unplugged or have a CAN fault.")
    if d is None:
        if not _robot_connected():
            return f"Can't read the distance sensor: not connected to the robot ({ROBOT_NT_HOST})."
        return "The front distance sensor isn't giving a reading right now."
    if kind == "unsure":
        return ("The front laser is getting a reflection but can't measure it "
                f"({_laser_status_name()}) — there may be something close ahead that's "
                "hard for it to see, like a dark or shiny surface.")
    if kind == "clear":
        return (f"The front laser has nothing in range: its narrow beam straight ahead "
                f"isn't hitting anything within about {ROAM_LASER_FAR_M:.0f} to 3 meters. "
                "It can still miss things off to the sides, low down, or thin.")
    return (f"The front laser reads {d:.2f} meters ({d * 100:.0f} cm, "
            f"{d * 3.28084:.1f} feet) to the nearest thing straight ahead.")


# direction -> unit (vx, vy, omega) in the robot-relative frame, before scaling
# by speed * ROAM_MAX_*. Standard FRC robot-relative convention: vx forward(+),
# vy left(+), omega counter-clockwise(+).
_DRIVE_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "forward":      (1.0, 0.0, 0.0),
    "backward":     (-1.0, 0.0, 0.0),
    "strafe_left":         (0.0, 1.0, 0.0),
    "strafe_right":        (0.0, -1.0, 0.0),
    "rotate_left":  (0.0, 0.0, 1.0),
    "rotate_right": (0.0, 0.0, -1.0),
    "stop":         (0.0, 0.0, 0.0),
}


_TURN_DEGREE_CHOICES = (30, 45, 60, 90)


# ── Navigation memory ──────────────────────────────────────────────────────────
# Each _roam_navigate_step call is otherwise a fresh, stateless LLM request, so
# without this the explorer has no idea what it just did and happily repeats
# the same moves. Rather than resending old camera images (expensive, and slow
# on every navigation call), it keeps a compact text memory instead:
#   - _nav_pose: the heading — from the gyro when it's reporting, otherwise
#     summed from commanded turns.
#   - _nav_history: the last ROAM_NAV_HISTORY_LEN navigation decisions, each
#     with what the model said it saw and what it did.
# There's deliberately no x/y position or visited-area grid: dead-reckoning
# distance from open-loop commands drifted too far to be trusted.
# Lives for the whole process, across conversations — the robot is still in
# the same place after someone finishes talking to it.
_nav_lock    = threading.Lock()
_nav_pose    = {"heading": 0.0}   # radians, CCW+
_nav_history: "collections.deque[dict]" = collections.deque(maxlen=ROAM_NAV_HISTORY_LEN)


# Turn-scan commitment. Left to itself the navigator tends to wiggle —
# right, left, right, left — looking for a clear path and never actually
# sweeping its surroundings. So the first turn picks a direction, and every
# turn after that goes the same way until the robot really moves forward
# (or stops for a person). "deg" is how far it has turned during this scan,
# measured by the gyro when it's available. Only touched by the explore
# thread.
_nav_scan: dict = {"dir": None, "deg": 0.0}


def _nav_reset_scan() -> None:
    _nav_scan["dir"] = None
    _nav_scan["deg"] = 0.0


def _nav_scan_text() -> str:
    if _nav_scan["dir"] is None:
        return ("Turn scan: not scanning. If forward is obstructed, choose turn — you'll "
                "then see your left and right cameras to pick the side, and keep turning "
                "that same way until you move forward.")
    way = "RIGHT" if _nav_scan["dir"] == "rotate_right" else "LEFT"
    text = (f"Turn scan: you're turning {way} to find a clear path and have turned about "
            f"{_nav_scan['deg']:.0f} degrees so far without moving forward. Only "
            f"{_nav_scan['dir']} is available until you move forward — as soon as the way "
            "ahead looks clear, move forward.")
    if _nav_scan["deg"] >= 360:
        text += (" You've turned all the way around: pick the clearest direction you've "
                 "seen and keep turning to face it, or use stop to wait if nothing was clear.")
    return text


def _nav_sync_heading() -> None:
    """Set the navigation heading straight from the gyro, when it's
    reporting. The nav pose uses the gyro's own heading (0 = where the gyro
    was last zeroed), so the heading in the navigation memory always matches
    the gyro heading shown alongside it in each decision."""
    g = _gyro()
    if g is not None:
        with _nav_lock:
            _nav_pose["heading"] = _wrap_rad(g["yaw"])


def _nav_record_turn(dtheta: float) -> None:
    """Add a commanded turn (radians CCW) to the heading. Only a fallback:
    when the gyro is reporting, _nav_sync_heading() replaces it with the
    measured heading right afterwards."""
    with _nav_lock:
        _nav_pose["heading"] = _wrap_rad(_nav_pose["heading"] + dtheta)


def _nav_pose_text(pose: dict) -> str:
    import math
    return f"heading {math.degrees(pose['heading']):.0f} deg"


def _nav_memory_text() -> str:
    """Render the navigation memory as the text block sent with each
    navigation request (see _roam_navigate_step)."""
    with _nav_lock:
        pose    = dict(_nav_pose)
        history = list(_nav_history)

    lines = [
        "Navigation memory (heading is counter-clockwise, and is the gyro heading "
        "when the gyro is reporting).",
        f"Current {_nav_pose_text(pose)}.",
    ]
    if history:
        now = time.time()
        lines.append("Recent moves, oldest first:")
        for i, h_ in enumerate(history, 1):
            lines.append(
                f"  {i}. {now - h_['t']:.0f}s ago, {_nav_pose_text(h_['pose'])}: "
                f"you saw/thought: \"{h_['note']}\" -> {h_['action']} -> {h_['result']}"
            )
    else:
        lines.append("No moves yet — you've just started exploring.")
    return "\n".join(lines)


def _tool_drive_robot(
    direction: str,
    degrees: Optional[int] = None,
    should_abort: Optional[Callable[[], bool]] = None,
) -> str:
    """Publish a bounded swerve-drive command over NetworkTables.

    forward/backward/left/right always run at full speed (ROAM_MAX_LINEAR_MPS)
    for the full ROAM_MAX_CMD_SEC — there's no partial-speed or partial-
    duration option, so every move is simple, predictable, and as fast as
    the robot is allowed to go.

    rotate_left/rotate_right turn a fixed *degrees* amount (30, 45, 60 or 90)
    instead of running for an arbitrary time at an arbitrary speed. This is
    still an open-loop, timing-based approximation: it computes how long
    that turn takes at ROAM_MAX_ANGULAR_RPS and holds cmd_omega for that
    long, so real-world accuracy depends on that constant matching the
    robot's actual turn rate — battery voltage, floor friction, and wheel
    slip can all throw it off. A precise version would need the robot's own
    gyro feedback (a closed-loop turn-to-heading in the mainbot code) rather
    than a chatbot-side timer; that hasn't been needed yet.

    Republishes cmd_vx/vy/omega plus an incrementing cmd_seq every
    ROAM_CMD_REFRESH_SEC for the duration, then zeroes the command. The
    robot-side watchdog stops the robot if cmd_seq stops advancing, so this
    republish loop — not just the final zero — is what makes the deadman
    safety work if this process dies mid-call.

    If *should_abort* is given, it's checked every refresh and the move is
    cut short (and the robot stopped) as soon as it returns True — the
    explore thread uses this so a conversation starting mid-move stops the
    robot immediately instead of after the rest of the move.
    """
    import math

    unit = _DRIVE_DIRECTIONS.get(direction)
    if unit is None:
        return f"Unknown direction '{direction}'. Use one of: {', '.join(_DRIVE_DIRECTIONS)}."

    try:
        nt = _init_networktables()
    except Exception as e:
        return f"NetworkTables error: {e}"
    # Publishing while disconnected silently goes nowhere — don't report a
    # move (or update the navigation pose) that the robot never made.
    if not nt["inst"].isConnected():
        return f"Not connected to the robot ({ROBOT_NT_HOST}), so it did not move."

    def _publish(vx_: float, vy_: float, omega_: float) -> None:
        nt["seq_n"] += 1
        nt["vx"].set(vx_)
        nt["vy"].set(vy_)
        nt["omega"].set(omega_)
        nt["seq"].set(nt["seq_n"])

    if direction == "stop":
        _publish(0.0, 0.0, 0.0)
        return "Stopped."

    # The robot ignores drive commands unless it's enabled in autonomous —
    # say so rather than reporting (and recording) a move that won't happen.
    block = _robot_drive_block()
    if block:
        return f"Didn't move: {block}."

    ux, uy, uw = unit
    if uw != 0.0:
        deg          = degrees if degrees in _TURN_DEGREE_CHOICES else 90
        vx, vy       = 0.0, 0.0
        omega        = uw * ROAM_MAX_ANGULAR_RPS
        duration_sec = min(ROAM_MAX_CMD_SEC, math.radians(deg) / ROAM_MAX_ANGULAR_RPS)
        summary      = f"Turned {direction.split('_')[1]} {deg} degrees."
    else:
        vx, vy       = ux * ROAM_MAX_LINEAR_MPS, uy * ROAM_MAX_LINEAR_MPS
        omega        = 0.0
        duration_sec = ROAM_MAX_CMD_SEC
        summary      = f"Moved {direction} at full speed for {duration_sec:.1f}s."

    # Front laser hard stop: enforced here, in code, whatever the LLM decided
    # (navigator or chat). It only sees straight ahead, so it only gates
    # moves with a forward component. No reading counts as blocked — never
    # drive forward blind.
    checks_front = vx > 0.0
    if checks_front:
        kind, d = _laser_state()
        if kind == "fault":
            return ("Didn't move forward: the robot says the front laser isn't measuring "
                    "(unplugged or a CAN fault), so I can't tell what's ahead.")
        if d is None:
            return "Didn't move forward: the front laser isn't giving a reading, so I can't tell what's ahead."
        if d < ROAM_LASER_STOP_M:
            return (f"Didn't move forward: something is {d:.2f} m straight ahead "
                    f"(the limit is {ROAM_LASER_STOP_M:.2f} m). Turn away first.")

    # Gyro before the move, to report how far a turn actually went.
    gyro_before = _gyro() if uw != 0.0 else None

    elapsed = 0.0
    aborted = False
    laser_stop: Optional[str] = None
    while elapsed < duration_sec:
        if should_abort is not None and should_abort():
            aborted = True
            break
        block = _robot_drive_block()
        if block:
            break
        if checks_front:
            kind, d = _laser_state()
            if d is None or d < ROAM_LASER_STOP_M:
                laser_stop = ("the front laser stopped measuring" if kind == "fault"
                              else "lost the front laser reading" if d is None
                              else f"something came within {d:.2f} m ahead")
                break
        _publish(vx, vy, omega)
        time.sleep(ROAM_CMD_REFRESH_SEC)
        elapsed += ROAM_CMD_REFRESH_SEC

    _publish(0.0, 0.0, 0.0)   # don't keep moving once this call returns
    _nav_record_turn(omega * elapsed)
    _nav_sync_heading()   # replace the commanded turn with what actually happened
    if block:
        return f"Stopped after {elapsed:.1f}s of '{direction}': {block}."
    if laser_stop:
        return (f"Stopped early after {elapsed:.1f}s (about {abs(vx) * elapsed:.1f} m): "
                f"{laser_stop}.")
    if aborted:
        return f"Interrupted after {elapsed:.1f}s of '{direction}' — stopped."
    if gyro_before is not None:
        gyro_after = _gyro()
        if gyro_after is not None:
            # Positive = turned the requested way.
            turned = math.degrees(_wrap_rad(gyro_after["yaw"] - gyro_before["yaw"])) * uw
            summary = summary[:-1] + f" (the gyro measured {turned:.0f} degrees)."
    return summary


CAMERA_MAX_COUNT = 3   # front plus left/right at 60 degrees (any USB camera model)
# Capture format requested from every camera (see _get_camera_capture): MJPG
# keeps three cameras within one USB bus's bandwidth.
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS = 640, 480, 15
# How cameras share USB bandwidth:
#   "auto" — keep every camera open and streaming at once. Cameras on the same
#     USB port (see _camera_group) that turn out not to fit together — a
#     camera opens but never delivers a frame while another on that port is
#     streaming, which the C270s do because they reserve far more bandwidth
#     than they use — make that port take turns for the rest of the run.
#     Cameras on other ports stay open regardless.
#   "one_at_a_time" — only one camera streams at a time, ever: the slow but
#     sure fallback when everything shares one hub.
CAMERA_SHARING = "auto"
CAMERA_SETTLE_FRAMES = 4   # extra frames discarded after each open so auto-exposure settles (~0.27 s at 15 fps)

# Mapping from camera device index -> a driving-relevant direction label
# ("front", "left", "right", "back", a degree offset, or whatever string
# calibrate_camera_directions() was given). Populated from
# CAMERA_DIRECTIONS_FILE at import time by _load_camera_directions() below;
# stays empty (all cameras "direction unknown") until that calibration has
# been run at least once.
CAMERA_DIRECTIONS: dict[int, str] = {}
CAMERA_DIRECTIONS_FILE = Path.home() / ".local" / "share" / "sparky" / "camera_directions.json"

# Minimum _cover_score() (brightness drop or gain rise, whichever is
# larger — both on a 0-255 scale) before a calibration flow trusts the
# automatic "which camera is that" detection over asking the operator to
# pick the index by hand.
_COVER_BRIGHTNESS_DROP = 15.0

# Voice calibration: how long to wait for "done" before checking the cameras
# anyway (see _voice_calibrate_camera_directions).
CAMERA_CALIBRATION_WAIT_SEC = 10.0


# How far each calibrated direction label points from straight ahead, in
# degrees, counter-clockwise positive (same convention as the gyro). The side
# cameras are mounted 60 degrees off center. Used to tell the LLMs exactly
# where each camera looks; a label not listed here is passed through as-is.
CAMERA_ANGLES_DEG: dict[str, float] = {"front": 0.0, "left": 60.0, "right": -60.0}


def _camera_label(idx: int) -> str:
    return CAMERA_DIRECTIONS.get(idx, f"camera {idx}, direction unknown")


def _camera_view_desc(idx: int) -> str:
    """A camera's label plus where it points, for the LLMs, e.g.
    'left camera — points 60 degrees to your left of straight ahead'."""
    label = CAMERA_DIRECTIONS.get(idx)
    if label is None:
        return f"camera {idx} — direction unknown (not calibrated yet)"
    angle = CAMERA_ANGLES_DEG.get(label.strip().lower())
    if angle is None:
        return f"{label} camera"
    if angle == 0:
        return f"{label} camera — points straight ahead"
    side = "left" if angle > 0 else "right"
    return f"{label} camera — points {abs(angle):.0f} degrees to your {side} of straight ahead"


def _camera_port_names() -> dict[int, list[str]]:
    """Device index -> every /dev/v4l/by-path name for that camera's capture
    node. Newer udev creates more than one per device — the classic
    '…-usb-0:1.2:1.0-…' and a '…-usbv2-0:1.2:1.0-…' variant — so a camera
    can have several names for the same port."""
    names: dict[int, list[str]] = {}
    base = Path("/dev/v4l/by-path")
    try:
        for link in base.iterdir():
            if not link.name.endswith("video-index0"):   # the capture node, not metadata
                continue
            m = re.search(r"video(\d+)$", str(link.resolve()))
            if m:
                names.setdefault(int(m.group(1)), []).append(link.name)
    except Exception:
        pass
    return names


def _normalize_port(name: str) -> str:
    """Treat the usbv2 and classic by-path spellings of a port as the same."""
    return name.replace("-usbv2-", "-usb-")


def _camera_ports() -> dict[int, str]:
    """Device index -> stable USB port id, from /dev/v4l/by-path. The
    /dev/videoN numbers can be handed out in a different order after a
    reboot or replug, but the port path stays the same as long as each
    camera stays plugged into the same USB port — so calibration is saved
    by port. Empty if by-path isn't available.

    When a camera has several by-path names, always picks the same one: the
    classic '-usb-' spelling, then alphabetical. (Taking whichever the
    directory listing returned last used to save a camera under one name and
    look it up under the other after a restart, losing its label.)"""
    return {idx: min(names, key=lambda n: ("-usbv2-" in n, n))
            for idx, names in _camera_port_names().items()}


def _camera_group(idx: int) -> str:
    """The USB port a camera's bandwidth comes through — cameras with the same
    group share it. From the by-path name, drop the interface and the last hub
    port: 'platform-X-usb-0:1.3:1.0-video-index0' -> 'platform-X-usb-0:1', so
    two cameras behind one hub on port 1 share a group, and a camera plugged
    straight into port 2 ('…usb-0:2:1.0…') is in a group of its own."""
    port = _camera_ports().get(idx)
    if not port:
        return f"video{idx}"
    path = re.sub(r":\d+\.\d+-video-index\d+$", "", port)   # drop interface + node
    return path.rsplit(".", 1)[0] if "." in path.rsplit("-", 1)[-1] else path


def _load_camera_directions() -> None:
    """Load any previously calibrated camera->direction mapping from disk
    into CAMERA_DIRECTIONS (device index -> label), translating saved USB
    ports to whatever device numbers those cameras have right now. Safe to
    call repeatedly; a missing or corrupt file is treated as "nothing
    calibrated yet" rather than an error. Older files keyed by device
    number are still read."""
    import json
    try:
        data = json.loads(CAMERA_DIRECTIONS_FILE.read_text())
    except Exception:
        return
    mapping: dict[int, str] = {}
    if isinstance(data.get("by_port"), dict):
        # A saved port matches a camera under any of its by-path names, in
        # either the classic or usbv2 spelling.
        port_to_idx = {_normalize_port(name): idx
                       for idx, names in _camera_port_names().items() for name in names}
        for port, label in data["by_port"].items():
            idx = port_to_idx.get(_normalize_port(port))
            if idx is not None:
                mapping[idx] = label
        for k, label in (data.get("by_index") or {}).items():
            mapping.setdefault(int(k), label)
    else:   # old format: {"<device index>": label}
        mapping = {int(k): v for k, v in data.items() if str(k).isdigit()}
    CAMERA_DIRECTIONS.clear()
    CAMERA_DIRECTIONS.update(mapping)


_load_camera_directions()   # populate CAMERA_DIRECTIONS as soon as this module loads


def _save_camera_directions() -> None:
    import json
    ports = _camera_ports()
    by_port = {ports[i]: label for i, label in CAMERA_DIRECTIONS.items() if i in ports}
    by_index = {str(i): label for i, label in CAMERA_DIRECTIONS.items() if i not in ports}
    CAMERA_DIRECTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CAMERA_DIRECTIONS_FILE.write_text(
        json.dumps({"by_port": by_port, "by_index": by_index}, indent=2)
    )


def _camera_state(idx: int, warmup_frames: int = 2) -> Optional[tuple[float, float]]:
    """Grab a frame from camera *idx* and return (mean_brightness, gain), or
    None if it couldn't be captured. Used by both calibration flows to
    detect which camera was just covered.

    Brightness alone isn't reliable for this on every camera: the original
    Brio 101 converges its auto-exposure fast enough that covering the lens
    barely changes the frame's mean brightness — the gain control just
    ramps up to compensate, whereas the newer C270s (whose auto-exposure
    was already found to converge much more slowly — see
    _warm_up_camera) don't compensate in time, so their brightness visibly
    drops. Watching gain as a second signal catches the Brio's case: a
    lens getting covered pushes gain up toward its max even when the
    resulting brightness looks almost unchanged.

    Goes through _grab_frame() (the same persistent-handle cache used for
    navigation/view_camera frames) rather than opening its own independent
    handle — opening a second handle to a device that's already held open
    elsewhere would just fail as "busy" on most V4L2 drivers.
    """
    import cv2
    with _camera_lock:
        got = _grab_frame(idx, warmup_frames)
        if got is None:
            return None
        frame, cap = got
        gain = cap.get(cv2.CAP_PROP_GAIN)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()), float(gain)


def _cover_score(before: tuple[float, float], after: tuple[float, float]) -> float:
    """Combine a brightness drop and a gain rise into one "how much does
    this look like it just got covered" score — whichever signal moved
    more is the one that mattered for this camera. See _camera_state for
    why both are needed."""
    before_mean, before_gain = before
    after_mean, after_gain = after
    return max(before_mean - after_mean, after_gain - before_gain)


def calibrate_camera_directions() -> None:
    """Interactive, one-camera-at-a-time calibration (direction-detection
    Plan C): for each currently-connected camera that doesn't already have
    a direction, prompt the operator to cover its lens, detect which device
    index went dark, ask what direction to label it, and save immediately.

    Merges with (rather than overwrites) whatever was calibrated in a
    previous run, so this is safe to re-run any time a camera is added,
    replugged, or physically moved — only the newly-connected or
    unresolved ones need to be redone. Run via `--calibrate-cameras`.
    """
    _load_camera_directions()
    indices = _find_camera_indices()
    if not indices:
        print("No cameras detected — plug them in and try again.")
        return

    print(f"Found {len(indices)} camera(s): {indices}")
    already = {i: CAMERA_DIRECTIONS[i] for i in indices if i in CAMERA_DIRECTIONS}
    if already:
        print(f"Already calibrated: {already}")
    todo = [i for i in indices if i not in CAMERA_DIRECTIONS]
    if not todo:
        print("All connected cameras already have a direction assigned.")
        print(f"To redo one, remove it from {CAMERA_DIRECTIONS_FILE} and re-run this.")
        return

    print(f"\nCalibrating {len(todo)} camera(s): {todo}")
    print("For each one: cover its lens completely (a hand or a cloth works), then press Enter.\n")
    input("First make sure NO cameras are covered, then press Enter... ")
    # Uncovered reference pictures, taken once (see _voice_calibrate_camera_directions
    # for why they aren't re-taken between cameras).
    baseline = {i: _camera_state(i) for i in todo}

    while todo:
        print(f"Remaining uncalibrated: {todo}")
        input("Cover ONE of the remaining cameras now, then press Enter... ")
        after = {i: _camera_state(i) for i in todo}

        scores = {
            i: _cover_score(baseline[i], after[i])
            for i in todo
            if baseline[i] is not None and after[i] is not None
        }
        if not scores:
            print("  Couldn't read any of the remaining cameras — check connections and try again.\n")
            continue

        covered_idx, drop = max(scores.items(), key=lambda kv: kv[1])
        print(f"  Cover scores: {{{', '.join(f'{i}: {d:.1f}' for i, d in scores.items())}}}")

        if drop < _COVER_BRIGHTNESS_DROP:
            print(f"  No camera looked covered confidently (best score: camera {covered_idx} at {drop:.1f}).")
            choice = input(f"  Type the device index that was covered (one of {todo}), or blank to retry: ").strip()
            if not choice:
                print()
                continue
            try:
                covered_idx = int(choice)
            except ValueError:
                print("  Not a valid index, try again.\n")
                continue
            if covered_idx not in todo:
                print("  That index isn't in the remaining list, try again.\n")
                continue
        else:
            print(f"  → camera {covered_idx} looks covered (brightness dropped {drop:.1f}).")

        direction = input(f"  What direction is camera {covered_idx} facing? (e.g. front/left/right or a degree offset): ").strip()
        if not direction:
            print("  Empty label, skipping — camera stays uncalibrated.\n")
            continue

        CAMERA_DIRECTIONS[covered_idx] = direction
        _save_camera_directions()
        todo.remove(covered_idx)
        print(f"  Saved: camera {covered_idx} → '{direction}'. Uncover it before continuing.\n")

    print(f"Done. Current mapping: {CAMERA_DIRECTIONS}")
    print(f"Saved to {CAMERA_DIRECTIONS_FILE}")


# Fixed order for the voice-triggered calibration flow below. Unlike
# calibrate_camera_directions() (the --calibrate-cameras terminal flow,
# which only asks about not-yet-labeled cameras), this always walks through
# all three directions fresh every time it's triggered — see
# _voice_calibrate_camera_directions.
_VOICE_CALIBRATION_ORDER = ("front", "left", "right")


def _voice_calibrate_camera_directions(
    out_dev: Optional[int],
    voice_name: str,
    rvc_model: Optional[str],
    in_dev: Optional[int],
    vad: webrtcvad.Vad,
    whisper: WhisperModel,
) -> None:
    """Voice-only version of camera-direction calibration (Plan C), for
    when there's no terminal access: triggered by saying "hey sparky,
    calibrate cameras" (see _wants_calibrate_cameras in roam_main), this
    walks the operator through covering each camera one at a time entirely
    by speech instead of console prompts.

    Always re-does every currently-connected camera from scratch and
    replaces CAMERA_DIRECTIONS wholesale at the end — it does not merge
    with whatever was saved before. The saved mapping is otherwise loaded
    once at startup and left untouched across every future session; the
    only thing that ever changes it again is this phrase being said again.

    Say "stop calibration" (or "cancel"/"stop"/"quit"/"exit") any time
    while it's waiting for a "done" to abort immediately — nothing gets
    saved and whatever was calibrated before this run is left untouched.
    """
    indices = _find_camera_indices()
    if not indices:
        speak("I don't see any cameras connected. Plug them in and try again.",
              out_dev, voice_name, rvc_model)
        return

    speak(
        f"Starting camera calibration. I found {len(indices)} "
        f"camera{'s' if len(indices) != 1 else ''}. "
        "I'll ask you to cover one at a time — cover it, then say done, "
        f"or just wait and I'll check after {CAMERA_CALIBRATION_WAIT_SEC:.0f} seconds. "
        "Say stop calibration any time to cancel. "
        "First, make sure none of the cameras are covered while I take a look.",
        out_dev, voice_name, rvc_model,
    )

    # The uncovered reference picture of every camera, taken once, before
    # anyone is asked to cover anything. It used to be re-taken right after
    # each "please cover the ... camera" prompt — fine when the cameras stayed
    # open (a fraction of a second), but with cameras taking turns each read
    # takes a second or more, so the person's hand was usually already over
    # the lens and "before" and "after" both looked covered.
    baseline = {i: _camera_state(i) for i in indices}
    print("[Camera calibration] uncovered brightness: "
          + ", ".join(f"{i}: {s[0]:.0f}" if s else f"{i}: unreadable" for i, s in baseline.items()),
          flush=True)

    remaining = list(indices)
    assigned: dict[int, str] = {}

    for direction in _VOICE_CALIBRATION_ORDER:
        if not remaining:
            break
        speak(f"Please cover the {direction} camera now, then say done.",
              out_dev, voice_name, rvc_model)

        while True:
            # Wait for "done" — but if it isn't heard within
            # CAMERA_CALIBRATION_WAIT_SEC (missed by the mic, or the person
            # just didn't say it), assume the camera is covered by now and
            # check anyway. If nothing turns out to be covered, the request
            # is repeated below.
            audio = record_speech(in_dev, vad, timeout_sec=CAMERA_CALIBRATION_WAIT_SEC)
            if audio is None:
                print(f"[Camera calibration] no 'done' heard after "
                      f"{CAMERA_CALIBRATION_WAIT_SEC:.0f} s — checking the cameras anyway", flush=True)
            else:
                text = transcribe(audio, whisper)
                if _wants_stop_calibration(text):
                    speak("Stopping camera calibration. Nothing was saved.", out_dev, voice_name, rvc_model)
                    return

            after = {i: _camera_state(i) for i in remaining}
            scores = {
                i: _cover_score(baseline[i], after[i])
                for i in remaining
                if baseline[i] is not None and after[i] is not None
            }
            if not scores:
                speak("I couldn't read any of the remaining cameras. Let's try that again.",
                      out_dev, voice_name, rvc_model)
                continue

            covered_idx, drop = max(scores.items(), key=lambda kv: kv[1])
            print(f"[Camera calibration] cover scores: "
                  + ", ".join(f"{i}: {s:.1f} (brightness {baseline[i][0]:.0f} -> {after[i][0]:.0f})"
                              for i, s in scores.items()),
                  flush=True)
            if drop < _COVER_BRIGHTNESS_DROP:
                speak(f"None of the cameras look covered yet. Please cover the {direction} "
                      "camera completely, then say done.", out_dev, voice_name, rvc_model)
                continue

            assigned[covered_idx] = direction
            remaining.remove(covered_idx)
            speak(f"Got it, that's the {direction} camera. You can uncover it now.",
                  out_dev, voice_name, rvc_model)
            break

    CAMERA_DIRECTIONS.clear()
    CAMERA_DIRECTIONS.update(assigned)
    _save_camera_directions()

    if len(assigned) == len(indices):
        speak("Camera calibration complete. All cameras are labeled.", out_dev, voice_name, rvc_model)
    else:
        speak(f"Calibration finished, but only {len(assigned)} of {len(indices)} cameras "
              "got a direction. Say hey Sparky, calibrate cameras, to try again.",
              out_dev, voice_name, rvc_model)


def _camera_name(idx: int) -> str:
    """The driver's name for /dev/video<idx> (e.g. 'Brio 101'), or ''."""
    try:
        return Path(f"/sys/class/video4linux/video{idx}/name").read_text().strip()
    except Exception:
        return ""


def _find_camera_indices(max_cameras: int = CAMERA_MAX_COUNT) -> list[int]:
    """Return the video device indices of the connected USB cameras, any
    brand. Uses /dev/v4l/by-path (see _camera_ports), keeping only USB
    capture nodes — each camera's metadata node is skipped. Calibration
    labels are tied to USB ports, so the order here doesn't matter.

    Falls back to matching Logitech-style names in `v4l2-ctl --list-devices`
    only if by-path isn't available. (Matching names was the original
    method; it silently ignored any camera from another manufacturer.)"""
    usb = sorted(i for i, port in _camera_ports().items() if "usb" in port)
    if usb:
        return usb[:max_cameras]

    import subprocess
    indices: list[int] = []
    try:
        out = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            capture_output=True, text=True, timeout=3
        ).stdout.lower()
        lines = out.splitlines()
        for i, line in enumerate(lines):
            if any(kw in line for kw in ("brio", "logitech", "hd webcam")):
                for j in range(i + 1, min(i + 5, len(lines))):
                    m = re.search(r"/dev/video(\d+)", lines[j])
                    if m:
                        idx = int(m.group(1))
                        if idx not in indices:
                            indices.append(idx)
                        break
    except Exception:
        pass
    return indices[:max_cameras]


def _camera_report() -> list[str]:
    """One line per detected camera for the startup log: driver name, USB
    port, calibrated label, and either the format it actually delivered or
    why it failed. Opening them here also gets each camera's slow warm-up
    out of the way before roaming starts."""
    import cv2
    ports = _camera_ports()
    lines = []
    for idx in _find_camera_indices():
        who = (f"/dev/video{idx} '{_camera_name(idx) or 'unknown'}' "
               f"[{_camera_label(idx)}] port {ports.get(idx, '?')}")
        with _camera_lock:
            got = _grab_frame(idx)
            if got is None:
                lines.append(f"{who}: FAILED — no frame (busy, unplugged, no permission "
                             "(video group), or not enough USB bandwidth even on its own)")
                continue
            frame, cap = got
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            fmt = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or "?"
        h, w = frame.shape[:2]
        lines.append(f"{who}: OK {w}x{h} {fmt}")
    # Which cameras share a USB port, and whether they had to take turns.
    groups: dict[str, list[int]] = {}
    for idx in _find_camera_indices():
        groups.setdefault(_camera_group(idx), []).append(idx)
    for group, members in groups.items():
        if CAMERA_SHARING == "one_at_a_time":
            how = "one at a time (CAMERA_SHARING)"
        elif _camera_all_take_turns:
            how = "taking turns with every camera (not enough bandwidth on the controller)"
        elif group in _camera_exclusive_groups:
            how = "taking turns (not enough bandwidth for all at once)"
        else:
            how = "streaming together"
        lines.append(f"USB port {group}: cameras {members} — {how}")
    return lines


def _find_camera_index() -> Optional[int]:
    """Return the first connected camera's device index, or None if none are
    connected. For callers that only need a single (primary/front) camera —
    see _find_camera_indices() for the full set."""
    indices = _find_camera_indices()
    return indices[0] if indices else None


# Cameras are opened from both the main thread (the view_camera tool,
# mid-conversation) and the background explore thread (navigation frames).
# V4L2 devices can hang on concurrent opens/reads from two threads, so
# serialize all access here — without this, a collision can permanently
# freeze the explore thread.
_camera_lock = threading.Lock()

# Persistent, already-open cv2.VideoCapture handles, keyed by device index —
# see _get_camera_capture(). Only ever touched while holding _camera_lock.
_camera_captures: dict = {}

# USB port groups (_camera_group) found not to fit more than one stream at a
# time; their cameras take turns from then on (see _grab_frame). Learned while
# running in CAMERA_SHARING="auto"; only touched while holding _camera_lock.
_camera_exclusive_groups: set[str] = set()
# Set when even that isn't enough (see _grab_frame): every camera takes turns.
_camera_all_take_turns = False


def _must_take_turns_with(idx: int) -> list[int]:
    """The open cameras that have to be closed before *idx* can stream."""
    if CAMERA_SHARING == "one_at_a_time" or _camera_all_take_turns:
        return [i for i in _camera_captures if i != idx]
    group = _camera_group(idx)
    if group in _camera_exclusive_groups:
        return [i for i in _camera_captures if i != idx and _camera_group(i) == group]
    return []


def _get_camera_capture(idx: int):
    """Return an already-open cv2.VideoCapture for *idx*, opening it once
    and reusing it on every subsequent call instead of opening and closing
    the device every time. Must be called while holding _camera_lock.

    With several cameras sharing one USB hub, repeatedly opening/closing
    each one every navigation cycle (every ~10s) was renegotiating each
    camera's USB isochronous bandwidth that often — which was enough to
    make the hub reset the other cameras' ports on roughly the same cadence
    and, since they all share one hub with the microphone, was suspected of
    also glitching mic audio and breaking wake-word detection. Holding the
    handles open avoids that renegotiation entirely.

    Returns None if the camera can't be opened. A camera that fails a read
    is released and removed by the caller so the *next* call here retries a
    fresh open instead of the device staying marked dead forever.
    """
    import cv2
    cap = _camera_captures.get(idx)
    if cap is not None and cap.isOpened():
        return cap
    if cap is not None:
        cap.release()
        del _camera_captures[idx]
    # Free the shared USB bandwidth first, where this camera has to take turns
    # (see CAMERA_SHARING). The same camera asked for again stays open;
    # switching costs one open + warm-up.
    for other in _must_take_turns_with(idx):
        _camera_captures.pop(other).release()
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    # Ask for compressed MJPG at a modest size and rate. OpenCV's default is
    # uncompressed YUYV, and three uncompressed streams (plus the USB mic)
    # don't fit in a shared USB 2 bus — the extra cameras then fail to start
    # or time out. MJPG needs a fraction of the bandwidth. FOURCC must be set
    # before the size. Best-effort: a camera that can't do it keeps its default.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    # Keep only the newest frame queued. With handles held open between
    # captures, a deeper driver buffer hands back frames that were queued
    # earlier — and since navigation now takes its photo the instant a move
    # finishes, those would show where the robot was mid-move, not where it
    # stopped. Best-effort: ignored by backends that don't support it.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    _warm_up_camera(cap)
    # Give auto-exposure a few more frames after the first non-black one —
    # otherwise the LLM tends to get a dark, still-adjusting image. Matters
    # most for cameras that take turns, which are reopened for every capture.
    for _ in range(CAMERA_SETTLE_FRAMES):
        cap.read()
    _camera_captures[idx] = cap
    return cap


def _grab_frame(idx: int, warmup_frames: int = 0):
    """Read one frame from camera *idx*. Returns (frame, capture) or None.
    Must be called while holding _camera_lock.

    This is where CAMERA_SHARING="auto" learns: if the camera opens but
    delivers nothing while another camera on the same USB port is streaming,
    that port doesn't have the bandwidth for both, so it's switched to taking
    turns for the rest of the run and the read is retried at once with the
    others on that port closed. A failed camera is released so the next call
    retries a fresh open instead of staying marked dead."""
    global _camera_all_take_turns
    while True:
        cap = _get_camera_capture(idx)
        if cap is None:
            return None
        for _ in range(warmup_frames):
            cap.read()
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame, cap
        cap.release()
        _camera_captures.pop(idx, None)
        if CAMERA_SHARING != "auto" or _camera_all_take_turns or not _camera_captures:
            return None   # nothing else is streaming — sharing isn't the problem
        group = _camera_group(idx)
        same_port = [i for i in _camera_captures if _camera_group(i) == group]
        if same_port and group not in _camera_exclusive_groups:
            # First: the cameras on this USB port take turns.
            _camera_exclusive_groups.add(group)
            print(f"[Cameras: USB port {group} can't stream {len(same_port) + 1} cameras at "
                  "once — those cameras will take turns]", flush=True)
        else:
            # Last resort: ports on the same USB controller can still share
            # its bandwidth, so every camera takes turns from now on.
            _camera_all_take_turns = True
            print("[Cameras: still no frame with other USB ports streaming — all cameras "
                  "will take turns]", flush=True)
        # Retry now that the conflicting cameras will be closed first.


def _warm_up_camera(cap, max_frames: int = 60, max_seconds: float = 2.5) -> None:
    """Read (and discard) frames right after opening until a real image
    shows up, or a generous timeout elapses.

    The 3 new C270 cameras return solid-black frames for roughly the first
    1.2 seconds / 30 frames of streaming while their auto-exposure
    converges — much longer than the couple of frames that used to be
    enough for the original Brio 101. Without this, every fresh open of a
    C270 handed back a black frame that looked like a successful capture,
    which is why the chatbot could never get a usable image from those
    cameras. This only runs once per camera, right after _get_camera_capture()
    opens it — with persistent handles, that's normally once per process,
    not once per capture, so the extra ~1-2s cost is paid once at startup
    (or on first use), not on every navigation cycle or view_camera call.
    """
    start = time.time()
    for _ in range(max_frames):
        if time.time() - start > max_seconds:
            return
        ok, frame = cap.read()
        if ok and frame is not None and float(np.asarray(frame).mean()) > 1.0:
            return


def _capture_camera_frame(warmup_frames: int = 2) -> Optional[tuple[bytes, str]]:
    """Capture one JPEG frame from the primary (first-detected) camera.
    Returns (raw_jpeg_bytes, base64_string) or None if no camera is available."""
    import cv2, base64
    device_idx = _find_camera_index()
    if device_idx is None:
        return None
    with _camera_lock:
        got = _grab_frame(device_idx, warmup_frames)
        if got is None:
            return None
        frame = got[0]
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    raw = buf.tobytes()
    b64 = base64.b64encode(raw).decode()
    return raw, b64


def _camera_indices_for(labels: set[str]) -> list[int]:
    """Device indices of the connected cameras calibrated with one of
    *labels* (e.g. {"front"} or {"left", "right"}). If none match — the
    cameras haven't been calibrated yet — returns every camera instead, so a
    decision is never made blind."""
    every = _find_camera_indices()
    chosen = [i for i in every if CAMERA_DIRECTIONS.get(i, "").strip().lower() in labels]
    return chosen or every


def _capture_camera_frames(
    warmup_frames: int = 2, indices: Optional[list[int]] = None,
) -> list[tuple[int, bytes, str]]:
    """Capture one JPEG frame from each camera in *indices* (default: every
    connected camera, up to CAMERA_MAX_COUNT). Returns a list of
    (device_index, raw_jpeg_bytes, base64_string), skipping any camera that
    fails to open or returns no frame — so a dead/disconnected camera
    degrades gracefully rather than blocking the others."""
    import cv2, base64
    frames: list[tuple[int, bytes, str]] = []
    with _camera_lock:
        for idx in (indices if indices is not None else _find_camera_indices()):
            # _grab_frame releases a camera that fails (so the next cycle
            # retries a fresh open) and makes its USB port take turns if it
            # failed because another camera there was hogging the bandwidth.
            got = _grab_frame(idx, warmup_frames)
            if got is None:
                continue
            frame = got[0]
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            raw = buf.tobytes()
            b64 = base64.b64encode(raw).decode()
            frames.append((idx, raw, b64))
    return frames


def _resolve_camera_index(camera: Optional[str]) -> tuple[Optional[int], Optional[str]]:
    """Resolve a user-facing camera selector — a direction label like
    'front'/'left' (only meaningful once calibrated), a raw device index as
    a string, or None/empty for the default (primary) camera — to an
    actual connected device index.

    Returns (index, error_message): index is None and error_message is set
    if nothing matched, so the caller can hand that message straight back
    to the LLM/user instead of silently guessing.
    """
    indices = _find_camera_indices()
    if not indices:
        return None, "No cameras are connected."

    if not camera or not camera.strip():
        return indices[0], None

    key = camera.strip().lower()

    for idx in indices:
        if CAMERA_DIRECTIONS.get(idx, "").strip().lower() == key:
            return idx, None

    m = re.search(r"\d+", key)
    if m:
        idx = int(m.group())
        if idx in indices:
            return idx, None

    available = ", ".join(_camera_label(i) for i in indices)
    return None, f"Couldn't find a camera matching '{camera}'. Available: {available}."


def _tool_view_camera(question: str, camera: Optional[str] = None) -> str:
    import cv2, base64
    from openai import OpenAI

    device_idx, err = _resolve_camera_index(camera)
    if device_idx is None:
        return err

    with _camera_lock:
        got = _grab_frame(device_idx)
        if got is None:
            return f"Failed to capture image from {_camera_label(device_idx)}."
        frame = got[0]

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(buf.tobytes()).decode()

    client = OpenAI(base_url=LLM_BASE_URL, api_key="none")
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text",      "text":      question},
            ],
        }],
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return resp.choices[0].message.content or "No response."


def _execute_tool(name: str, args: dict) -> str:
    if name == "web_search":
        return _tool_web_search(args.get("query", ""))
    if name == "fetch_url":
        return _tool_fetch_url(args.get("url", ""))
    if name == "view_camera":
        return _tool_view_camera(args.get("question", "What do you see?"), args.get("camera"))
    if name == "write_file":
        return _tool_write_file(args.get("path", "untitled.txt"), args.get("content", ""), args.get("mode", "write"))
    if name == "search_wikipedia":
        return _tool_search_wikipedia(args.get("query", ""))
    if name == "switch_personality":
        return _tool_switch_personality(args.get("name", ""))
    if name == "drive_robot":
        return _tool_drive_robot(args.get("direction", "stop"), args.get("degrees"))
    if name == "read_distance_sensor":
        return _tool_read_distance_sensor()
    if name == "read_gyro":
        return _tool_read_gyro()
    return f"Unknown tool: {name}"


def _apply_pending_personality(
    out_dev: Optional[int],
    personality_name: str,
    system_prompt: str,
    voice_name: str,
    rvc_model: Optional[str],
    history: list,
) -> tuple[str, str, str, Optional[str]]:
    """Apply a pending personality switch set by the switch_personality tool.
    Returns updated (personality_name, system_prompt, voice_name, rvc_model)."""
    global _pending_personality
    if not _pending_personality:
        return personality_name, system_prompt, voice_name, rvc_model

    p = PERSONALITIES.get(_pending_personality, {})
    new_name   = _pending_personality
    new_prompt = p.get("prompt", system_prompt)
    new_voice  = p.get("voice", voice_name)
    new_rvc    = p.get("rvc")
    _pending_personality = None

    if new_voice != voice_name:
        get_voice(new_voice)
    if new_rvc and new_rvc != rvc_model:
        print(f"  Loading RVC ({new_rvc})…", flush=True)
        get_rvc(new_rvc)

    history.clear()   # fresh context for the new character
    return new_name, new_prompt, new_voice, new_rvc


def _strip_think(text: str) -> str:
    """Remove <think>…</think> blocks emitted by Qwen3 chain-of-thought."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


_STOP_RE = re.compile(r"\bstop\b", re.IGNORECASE)


def _note_spoken(recent_spoken: list[str], sentence: str) -> None:
    """Record a sentence about to be spoken, keeping the last two — the
    interrupt listener checks these to recognise its own voice."""
    recent_spoken.append(sentence.lower())
    del recent_spoken[:-2]


def _is_own_echo(heard: str, recent_spoken: list[str]) -> bool:
    """True if a "stop" the mic heard is really Sparky's own voice coming back
    through the speaker, so it shouldn't interrupt.

    - Any of the recently spoken sentences (the current one and the one
      before — the listener's 1.5 s window often still holds the end of the
      previous sentence) contains "stop" itself.
    - Or most of what was heard, apart from "stop", is words Sparky just said:
      the mic is mostly picking up its own speech and Whisper misheard a word
      as "stop".
    A bare "stop" from a person, over speech without that word, still counts."""
    if any(_STOP_RE.search(s) for s in recent_spoken):
        return True
    words = [w for w in _normalize_speech(heard).split() if w != "stop"]
    if not words:
        return False
    spoken = set(_normalize_speech(" ".join(recent_spoken)).split())
    return sum(w in spoken for w in words) / len(words) >= 0.6


def _listen_for_interrupt(
    stop_audio: threading.Event,
    user_stopped: threading.Event,
    speaking_text: list[str],
) -> None:
    """
    Background thread: while the assistant is speaking, listen on the mic for
    the word "stop". If heard, set both events and immediately halt playback.

    To avoid the assistant interrupting itself (e.g. its own audio bleeding
    into the mic), any "stop" heard while the currently-spoken sentence
    (speaking_text[0]) itself contains the word "stop" is ignored.

    Re-checks a rolling window of recent audio on a fixed timer instead of
    waiting for VAD to report a silence gap after speech: the assistant's own
    TTS bleeding into the mic can keep the VAD continuously reporting "speech"
    for the whole sentence, so a silence-triggered segmenter would never close
    out a segment to transcribe until the assistant fell quiet on its own —
    by which point the interrupt is moot. Periodic rechecks have no such gap.

    Exits cleanly once stop_audio is set by the caller (normal end of speech).
    """
    if _in_dev is None or _vad is None or _whisper is None:
        return

    q: queue.Queue[bytes] = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(bytes(indata))

    window_frames: list[bytes] = []
    window_max_frames = max(1, int(STOP_WINDOW_SEC * 1000 / FRAME_MS))
    heard_speech_since_check = False
    last_check = time.time()

    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            dtype="int16",
            channels=CHANNELS,
            device=_in_dev,
            callback=cb,
        ):
            while not stop_audio.is_set():
                try:
                    frame = q.get(timeout=0.1)
                except queue.Empty:
                    frame = None

                if frame is not None and len(frame) == FRAME_SAMPLES * 2:
                    window_frames.append(frame)
                    if len(window_frames) > window_max_frames:
                        del window_frames[: len(window_frames) - window_max_frames]
                    if _vad.is_speech(frame, SAMPLE_RATE):
                        heard_speech_since_check = True

                now = time.time()
                if (heard_speech_since_check
                        and now - last_check >= STOP_CHECK_INTERVAL
                        and window_frames):
                    last_check = now
                    heard_speech_since_check = False
                    audio = (
                        np.frombuffer(b"".join(window_frames), dtype=np.int16)
                        .astype(np.float32) / 32768.0
                    )
                    try:
                        segs, _ = _whisper.transcribe(
                            _to_whisper_audio(audio), language="en", beam_size=1,
                            best_of=1, temperature=0.0,
                        )
                        heard = " ".join(s.text for s in segs).lower().strip()
                    except Exception:
                        heard = ""
                    if heard:
                        print(f"\r[Listening: '{heard}']          ", end="", flush=True)
                    if heard and _STOP_RE.search(heard) and not _is_own_echo(heard, speaking_text):
                        print(f"\n[Heard '{heard}' → stopping]", flush=True)
                        user_stopped.set()
                        stop_audio.set()
                        sd.stop()
                        return
    except Exception as exc:
        print(f"[interrupt-listener error] {exc}", file=sys.stderr)


def _stream_and_speak(
    stream,
    out_dev: Optional[int],
    voice_name: str,
    rvc_model: Optional[str],
) -> tuple[str, dict[int, dict], bool]:
    """
    Consume one streaming response.  Speaks text sentences as they arrive and
    accumulates any tool-call fragments.  Returns (full_raw_text, tool_calls, interrupted).
    tool_calls maps delta index → {id, name, args}.
    interrupted is True if the user said "stop" while the assistant was speaking.

    A background listener (see _listen_for_interrupt) runs for the duration of
    this call and can halt playback mid-sentence.
    """
    full_raw: str = ""
    speak_buf: str = ""
    in_think: bool = False
    tool_calls: dict[int, dict] = {}
    spoke_anything: bool = False

    stop_audio    = threading.Event()
    user_stopped  = threading.Event()
    speaking_text = [""]   # the last couple of spoken sentences, shared with the listener (see _note_spoken)
    listener: Optional[threading.Thread] = None
    if _in_dev is not None and _vad is not None and _whisper is not None:
        listener = threading.Thread(
            target=_listen_for_interrupt,
            args=(stop_audio, user_stopped, speaking_text),
            daemon=True,
        )
        listener.start()

    try:
        for chunk in stream:
            if user_stopped.is_set():
                break
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # ── Accumulate tool-call fragments ────────────────────────────────────
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls:
                        tool_calls[idx] = {"id": "", "name": "", "args": ""}
                    if tc.id:
                        tool_calls[idx]["id"] += tc.id
                    if tc.function:
                        if tc.function.name:
                            tool_calls[idx]["name"] += tc.function.name
                        if tc.function.arguments:
                            tool_calls[idx]["args"] += tc.function.arguments

            # ── Stream text content ───────────────────────────────────────────────
            content = delta.content or ""
            full_raw += content

            remaining = content
            while remaining:
                if in_think:
                    end = remaining.find("</think>")
                    if end == -1:
                        remaining = ""
                    else:
                        in_think  = False
                        remaining = remaining[end + 8:]
                else:
                    start = remaining.find("<think>")
                    if start == -1:
                        speak_buf += remaining
                        remaining  = ""
                    else:
                        speak_buf += remaining[:start]
                        in_think   = True
                        remaining  = remaining[start + 7:]

            while True:
                best = -1
                for punct in ".!?":
                    i = speak_buf.find(punct)
                    if i != -1 and (best == -1 or i < best):
                        best = i
                if best == -1:
                    break
                sentence  = speak_buf[: best + 1].strip()
                speak_buf = speak_buf[best + 1:]
                if sentence:
                    _note_spoken(speaking_text, sentence)
                    print(f"  Assistant: {sentence}")
                    speak(sentence, out_dev, voice_name, rvc_model, stop_event=stop_audio)
                    spoke_anything = True
                    if user_stopped.is_set():
                        break

            if user_stopped.is_set():
                break

        if not user_stopped.is_set() and speak_buf.strip():
            sentence = speak_buf.strip()
            _note_spoken(speaking_text, sentence)
            print(f"  Assistant: {sentence}")
            speak(sentence, out_dev, voice_name, rvc_model, stop_event=stop_audio)
            spoke_anything = True

        if tool_calls and not spoke_anything and not user_stopped.is_set():
            speak("One moment please", out_dev, voice_name, rvc_model, stop_event=stop_audio)
    finally:
        stop_audio.set()
        if listener:
            listener.join(timeout=1.0)

    return full_raw, tool_calls, user_stopped.is_set()


# Everything up to the last sentence ending: . ! or ? (plus any closing quote
# or bracket) followed by whitespace or the end, so "3.5" doesn't count.
_COMPLETE_SENTENCES_RE = re.compile(r"^.*[.!?][\"'”’)\]]*(?=\s|$)", re.DOTALL)


def _remember_reply(history: list[dict], reply: str) -> None:
    """Add a spoken reply to the chat history — but only its complete
    sentences. A reply cut off mid-sentence (the person said "stop", or the
    stream just ended) used to go into the history as a fragment like "Why
    did the". The model copies the pattern of its own earlier replies, so a
    few fragments made it start answering with one or two words — each one
    another fragment — until every reply was cut off. If there's no complete
    sentence at all, nothing is stored for this turn."""
    m = _COMPLETE_SENTENCES_RE.match(reply.strip())
    if m:
        history.append({"role": "assistant", "content": m.group(0)})
    elif reply.strip():
        print(f"[Not keeping cut-off reply in history: {reply.strip()[:60]!r}]", flush=True)


def _trim_history(history: list[dict], max_messages: int = CHAT_HISTORY_MAX_MESSAGES) -> None:
    """Drop the oldest messages so a long conversation can't outgrow the
    model's context window. Always cuts at a user message, so the history
    never starts with a tool result (or an assistant tool call) whose other
    half has been dropped — the API rejects those."""
    if len(history) <= max_messages:
        return
    cut = len(history) - max_messages
    while cut < len(history) and history[cut]["role"] != "user":
        cut += 1
    del history[:cut]


def llm_reply(
    client: OpenAI,
    history: list[dict],
    user_text: str,
    out_dev: Optional[int],
    system_prompt: str,
    voice_name: str = DEFAULT_VOICE,
    rvc_model: Optional[str] = None,
    tools: list[dict] = TOOLS,
) -> str:
    """
    Stream the LLM reply sentence-by-sentence for low-latency TTS.
    Supports tool calls (web_search, fetch_url): if the model calls a tool,
    execute it, feed the result back, and stream the final answer.
    Strips <think> blocks so chain-of-thought is never spoken aloud.
    Returns the final clean response (appended to history).

    *tools* defaults to the standard TOOLS list; Roam Mode passes
    ROAM_CHAT_TOOLS so drive_robot is available mid-conversation too.
    """
    import json as _json

    _trim_history(history)
    history.append({"role": "user", "content": user_text})

    while True:
        stream = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": system_prompt}] + history,
            tools=tools,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        full_raw, pending, interrupted = _stream_and_speak(stream, out_dev, voice_name, rvc_model)
        clean = _strip_think(full_raw)

        # ── User said "stop" → halt immediately, drop any pending tool calls ───
        if interrupted:
            _remember_reply(history, clean)
            return clean

        # ── No tool calls → done ──────────────────────────────────────────────
        if not pending:
            _remember_reply(history, clean)
            return clean

        # ── Tool calls → execute and loop back ────────────────────────────────
        tc_list = [
            {
                "id":   pending[i]["id"],
                "type": "function",
                "function": {
                    "name":      pending[i]["name"],
                    "arguments": pending[i]["args"],
                },
            }
            for i in sorted(pending)
        ]
        history.append({
            "role":       "assistant",
            "content":    _strip_think(full_raw) or None,
            "tool_calls": tc_list,
        })

        for tc in tc_list:
            name = tc["function"]["name"]
            try:
                args = _json.loads(tc["function"]["arguments"])
            except Exception:
                args = {}
            print(f"[Tool: {name}({args})]", flush=True)
            if name == "drive_robot":
                # Never drive on the conversation alone: re-decide the move
                # with a fresh camera image, gyro and laser reading first.
                result = _drive_with_sensor_check(client, system_prompt, history, args)
            else:
                result = _execute_tool(name, args)
            history.append({
                "role":         "tool",
                "tool_call_id": tc["id"],
                "content":      result,
            })

            # ── Personality switch → apply immediately so the very next reply
            # is generated with the new system prompt and spoken in the new
            # voice, and instruct the model not to narrate the switch itself.
            if name == "switch_personality" and _pending_personality:
                p = PERSONALITIES.get(_pending_personality, {})
                new_voice = p.get("voice", voice_name)
                new_rvc   = p.get("rvc")
                if new_voice != voice_name:
                    get_voice(new_voice)
                if new_rvc and new_rvc != rvc_model:
                    print(f"  Loading RVC ({new_rvc})…", flush=True)
                    get_rvc(new_rvc)
                system_prompt = p.get("prompt", system_prompt)
                voice_name    = new_voice
                rvc_model     = new_rvc
                history[-1]["content"] += (
                    f" You are now {_pending_personality}. Continue the conversation "
                    "in character, naturally, without mentioning this switch, the "
                    "tool, or that your personality or voice changed."
                )


# ── Device helpers ────────────────────────────────────────────────────────────
def _find_device(keyword: str, kind: str) -> Optional[int]:
    ch_key = f"max_{kind}_channels"
    for i, dev in enumerate(sd.query_devices()):
        if dev[ch_key] > 0 and keyword.lower() in dev["name"].lower():
            return i
    return None


def _dev_name(idx: Optional[int], kind: str) -> str:
    if idx is not None:
        return sd.query_devices(idx)["name"]
    return f"system default ({kind})"


def _pipewire_device(kind: str) -> Optional[int]:
    """
    Return the 'pipewire' virtual device index for the given kind.
    Falls back to the 'default' virtual device, then None.
    """
    for name in ("pipewire", "default"):
        idx = _find_device(name, kind)
        if idx is not None:
            return idx
    return None


def _select_input_device() -> tuple[Optional[int], str]:
    """Returns (device_index, name) for the audio input device.
    Prefers Brio 101; falls back to PipeWire default."""
    idx = _find_device("brio", "input")
    if idx is not None:
        return idx, _dev_name(idx, "input")
    pw = _pipewire_device("input")
    return pw, _dev_name(pw, "input")


def _select_output_device() -> tuple[Optional[int], str]:
    """Returns (device_index, name) for the audio output device.
    Prefers P10S speaker; falls back to PipeWire default."""
    idx = _find_device("p10s", "output")
    if idx is not None:
        return idx, _dev_name(idx, "output")
    pw = _pipewire_device("output")
    return pw, _dev_name(pw, "output")


def _detect_sample_rate(device_idx: Optional[int]) -> int:
    """Return the best webrtcvad-compatible sample rate the mic actually supports.
    Tries 16 kHz first (smallest data), then 48 kHz (virtually universal for USB)."""
    for rate in (16_000, 48_000, 32_000, 8_000):
        try:
            sd.check_input_settings(
                device=device_idx, channels=1, dtype="int16", samplerate=rate
            )
            return rate
        except Exception:
            pass
    return 48_000   # safe hard fallback


# ── Roam Mode ─────────────────────────────────────────────────────────────────
def _say_in_character(
    client: OpenAI,
    system_prompt: str,
    instruction: str,
    out_dev: Optional[int],
    voice_name: str,
    rvc_model: Optional[str],
) -> None:
    """Ask the LLM to produce a short in-character line and speak it."""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": instruction},
            ],
            max_tokens=60,
            timeout=12.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        text = _strip_think(resp.choices[0].message.content or "").strip()
        if text:
            speak(text, out_dev, voice_name, rvc_model)
    except Exception as exc:
        print(f"[_say_in_character error] {exc}")


def roam_main(
    client: OpenAI,
    whisper: WhisperModel,
    vad: webrtcvad.Vad,
    in_dev: Optional[int],
    out_dev: Optional[int],
    personality_name: str,
    system_prompt: str,
    voice_name: str,
    rvc_model: Optional[str],
) -> None:
    """
    Roam Mode: the robot explores continuously and autonomously until a
    conversation starts — either someone says "hey sparky", or the navigator
    sees a person, stops, and greets them. The conversation (conversation
    mode) lasts until "conversation mode off" or goodbye, then exploring
    resumes.

    Exploring and conversing are deliberately run on two independent threads
    so neither one can cause the other to be forgotten:
      - The explore thread (_explore_loop) drives the robot in a continuous
        photo -> decide -> move loop via _roam_navigate_step, which uses a
        minimal, navigation-only prompt (_EXPLORE_SYSTEM_PROMPT) that has
        nothing to do with the chat personality or conversation state. It
        does nothing at all while a conversation is going on, and cuts short
        any move in progress the moment one starts.
      - The main thread handles the conversation. Its chat LLM can still
        call drive_robot when the person asks it to move — those moves are
        never fought over, since the navigator is paused. Exploring resumes
        on its own once conversation mode is turned off; the chat LLM is
        never relied on to remember to keep exploring.

    Safety note: a human must be at the Driver Station with a hand on
    disable at all times Roam Mode runs — that is the real emergency stop.
    The try/finally below issues a drive_robot("stop") on every exit path as
    a software backstop on top of the robot-side cmd_seq watchdog, but it is
    not a substitute for that human oversight.
    """
    import threading
    global conversation_mode

    print("\n[Roam Mode active…]\n", flush=True)
    _debug_set_status(state="exploring")
    speak(
        f"Roam mode active. I am {personality_name}. "
        "I'll be exploring — say hey Sparky any time to talk to me.",
        out_dev, voice_name, rvc_model,
    )

    # Set for the duration of each conversational exchange so the explore
    # thread pauses driving; cleared immediately afterward so exploring is
    # never left forgotten for longer than that one exchange takes.
    conversing = threading.Event()
    stop_event = threading.Event()

    # The navigator stays hands-off for the whole conversation — from when it
    # stops for a person it sees, or someone says "hey sparky", until
    # "conversation mode off" or goodbye — not just while a reply is being
    # generated. The chat LLM can still call drive_robot itself if asked.
    def _talking() -> bool:
        return conversing.is_set() or conversation_mode

    # Last time the person engaged: spoke, or was seen on camera by the
    # presence check below. A conversation that goes CONV_IDLE_TIMEOUT
    # without either ends on its own, so a person walking off without
    # saying goodbye doesn't leave the robot parked forever.
    last_engaged = time.time()

    def _conv_idle() -> bool:
        return time.time() - last_engaged > CONV_IDLE_TIMEOUT

    def _explore_loop() -> None:
        global conversation_mode
        nonlocal last_engaged
        # Own client so exploring never contends with the main conversation
        # thread's HTTP connection pool. No automatic retries: the SDK's
        # default 2 retries would stretch a hung call to 3x
        # ROAM_NAV_LLM_TIMEOUT, whereas the loop just starts a fresh step
        # (with a fresh photo) right away anyway.
        nav_client = OpenAI(base_url=LLM_BASE_URL, api_key="none", max_retries=0)
        last_presence = 0.0
        seen: Optional[bool] = None
        robot_block: Optional[str] = None   # last reported reason the robot can't drive; "" = it can
        while not stop_event.wait(0.1):
            if conversation_mode:
                # A conversation (and any moves the person asked for) ends
                # whatever turn scan was in progress.
                _nav_reset_scan()
                # Not navigating — use the cameras to check the person is
                # still there instead. Skipped mid-exchange: the exchange
                # itself resets the timer when it finishes.
                if (not conversing.is_set()
                        and time.time() - last_presence >= CONV_PRESENCE_CHECK_SEC):
                    now_seen = _person_visible(nav_client)
                    if now_seen and conversation_mode:
                        last_engaged = time.time()
                    if now_seen != seen:
                        print(f"[Presence: person {'visible' if now_seen else 'not visible'}]", flush=True)
                        seen = now_seen
                    last_presence = time.time()
                continue
            seen = None
            if conversing.is_set():
                continue
            # No point asking the LLM for moves the robot won't carry out —
            # not connected, disabled, e-stopped, or not in autonomous.
            block = _robot_drive_block()
            if block:
                if block != robot_block:
                    print(f"[Explore: paused — {block}]", flush=True)
                    _debug_set_status(robot=block)
                robot_block = block
                stop_event.wait(1.0)
                continue
            if robot_block != "":
                print("[Explore: robot enabled in autonomous — exploring]", flush=True)
                _debug_set_status(robot="enabled (autonomous)")
            robot_block = ""
            # Back-to-back: _roam_navigate_step only returns once its drive
            # command has finished, so the next photo is always taken after
            # the previous move is done — no fixed scan interval.
            if _roam_navigate_step(nav_client, _talking) and not _talking():
                # Navigator spotted someone and stopped — start the
                # conversation so the main thread listens without
                # needing the wake word. Greet *before* switching modes
                # so the main thread isn't already free-listening and
                # doesn't transcribe the greeting as if a person said it.
                speak(f"Hello. I'm {personality_name}. Let's chat.",
                      out_dev, voice_name, rvc_model)
                last_engaged = time.time()
                conversation_mode = True
                print("[Conversation mode ON — stopped for a person]", flush=True)
                _debug_set_status(state="talking")

    explorer = threading.Thread(target=_explore_loop, daemon=True)
    explorer.start()

    history: list[dict] = []
    responding        = True    # set False by "stop responding" until "continue responding"
    conversation_mode = False   # True from wake word / navigator stop until "conversation mode off"
    oldconversation_mode = False

    try:
        while True:
            # ── Listen for a prompt ───────────────────────────────────────
            # Conversation mode: listen freely, no wake word required.
            # Wake-word mode: always listening for "hey sparky".
            if conversation_mode:
                if _conv_idle():
                    # Nobody has spoken or been seen for CONV_IDLE_TIMEOUT —
                    # they've left. End the conversation and resume exploring.
                    print(f"[Conversation timed out after {CONV_IDLE_TIMEOUT:.0f}s "
                          "with no speech or person on camera]", flush=True)
                    conversation_mode = False
                    # "stop responding" was for that conversation — don't
                    # leave the next person talking to a muted robot.
                    responding = True
                    history.clear()
                    _debug_set_status(state="exploring")
                    speak("I'll go back to exploring. Say hey Sparky if you want to talk.",
                          out_dev, voice_name, rvc_model)
                    continue
                audio = record_speech(in_dev, vad, timeout_sec=CONV_LISTEN_TIMEOUT,
                                      abort_check=_conv_idle)
                text = transcribe(audio, whisper) if audio is not None else ""
            else:
                inline = wait_for_wake_word(in_dev, vad, whisper, timeout_sec = 1)
                if inline is None:
                    text = ""   # wait_for_wake_word has no timeout/abort here, so this shouldn't happen
                else:
                    # Someone said "hey sparky" — the conversation (and the
                    # navigator's pause) lasts until "conversation mode off"
                    # or goodbye, not just this one exchange.
                    _tool_drive_robot("stop")
                    last_engaged = time.time()
                    conversation_mode = True
                    print("[Conversation mode ON — woken by wake word]", flush=True)
                    play_beep(out_dev)
                    if inline:
                        text = inline
                    else:
                        print("[Listening for question…]", end="", flush=True)
                        audio = record_speech(in_dev, vad, timeout_sec=CONV_LISTEN_TIMEOUT)
                        text = transcribe(audio, whisper) if audio is not None else ""

            oldconversation_mode = conversation_mode

            if not text:
                continue
            last_engaged = time.time()

            # A person is actively engaging — pause exploring for the
            # duration of this exchange and stop any in-progress movement.
            conversing.set()
            _debug_set_status(state="talking")
            try:
                _tool_drive_robot("stop")
                print(f"You: {text}")

                # ── Pause / resume responding ────────────────────────────────
                if _wants_respond_off(text):
                    if responding:
                        responding = False
                        print("[Responses paused — say 'continue responding' to resume]\n", flush=True)
                        speak("Okay, I'll stop responding until you tell me to continue.",
                              out_dev, voice_name, rvc_model)
                    continue

                if _wants_respond_on(text):
                    if not responding:
                        responding = True
                        print("[Responses resumed]\n", flush=True)
                        speak("I'm listening again.", out_dev, voice_name, rvc_model)
                    continue

                # ── Camera calibration ────────────────────────────────────────
                if _wants_calibrate_cameras(text):
                    print("[Camera calibration starting]", flush=True)
                    _debug_set_status(state="calibrating cameras")
                    _voice_calibrate_camera_directions(out_dev, voice_name, rvc_model, in_dev, vad, whisper)
                    continue

                # ── Conversation mode toggle ─────────────────────────────────
                # Waking already turns conversation mode on, so these don't
                # check its current state — the phrase is still acknowledged
                # rather than falling through to the LLM.
                if _wants_conv_on(text):
                    conversation_mode = True
                    print("[Conversation mode ON — speak freely, say 'stop conversation mode' to return to wake word]\n", flush=True)
                    speak("Conversation mode on. I'm listening.", out_dev, voice_name, rvc_model)
                    continue

                if _wants_conv_off(text):
                    conversation_mode = False
                    responding = True
                    print(f"[Wake word mode — say '{WAKE_PHRASE}' to activate]\n", flush=True)
                    speak("Okay, I'll go back to exploring. Say hey Sparky to talk to me again.",
                          out_dev, voice_name, rvc_model)
                    continue

                # Explicit farewell — end the session so the next "hey sparky"
                # (from this person or someone new) starts a fresh context
                # instead of dragging along a stale prior conversation.
                if _normalize_speech(text) in _GOODBYE_PHRASES:
                    _say_in_character(client, system_prompt,
                        "The person just said goodbye to you. Say a warm in-character farewell (1 sentence).",
                        out_dev, voice_name, rvc_model)
                    conversation_mode = False
                    responding = True
                    history.clear()
                    continue

                # Checked here, after the commands above, so a paused
                # conversation can still be ended ("conversation mode off",
                # goodbye) — it only suppresses actual replies.
                if not responding:
                    continue

                print("[Thinking…]")
                try:
                    llm_reply(client, history, text, out_dev, system_prompt, voice_name, rvc_model,
                              tools=ROAM_CHAT_TOOLS)
                except Exception as exc:
                    print(f"[LLM error] {exc}")
                    speak("Sorry, I had trouble with that.", out_dev, voice_name, rvc_model)
                personality_name, system_prompt, voice_name, rvc_model = _apply_pending_personality(
                    out_dev, personality_name, system_prompt, voice_name, rvc_model, history)
            finally:
                # Whatever just happened, exploring resumes as soon as the
                # conversation is over (conversation mode off or goodbye) —
                # it is never left waiting on the chat LLM to remember it.
                # The idle timer counts from when Sparky finishes replying,
                # not from when the person started speaking.
                last_engaged = time.time()
                conversing.clear()
                _debug_set_status(state="talking" if conversation_mode else "exploring")

    except KeyboardInterrupt:
        print("\n[Roam Mode stopped]")
        speak("Goodbye!", out_dev, voice_name, rvc_model)
    finally:
        stop_event.set()
        try:
            _tool_drive_robot("stop")
        except Exception:
            pass


def _person_visible(client: OpenAI) -> bool:
    """Ask the vision LLM whether a person is visible in any camera right
    now. Used during a roam-mode conversation to keep it alive while the
    person is still standing there, even if they've gone quiet (see
    CONV_IDLE_TIMEOUT). Any failure — no cameras, LLM error or timeout —
    counts as "not seen", so a broken camera can only end a conversation
    early, never keep the robot parked forever."""
    frames = _capture_camera_frames(warmup_frames=2)
    if not frames:
        return False
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": [
                *({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                  for _, _, b64 in frames),
                {"type": "text", "text": (
                    "Is at least one person visible in any of these camera images? "
                    "Answer with only yes or no."
                )},
            ]}],
            max_tokens=5,
            timeout=4.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        answer = _strip_think(resp.choices[0].message.content or "").strip().lower()
        return answer.startswith("yes")
    except Exception as exc:
        print(f"[_person_visible error] {exc}", file=sys.stderr)
        return False


_DRIVE_DIRECTION_NAMES = ("forward", "rotate_left", "rotate_right", "stop", "wait_for_person", "turn")
_TEXT_DIRECTION_RE = re.compile(
    r"""["']?direction["']?\s*[:=]\s*["']?(%s)\b""" % "|".join(_DRIVE_DIRECTION_NAMES))
_TEXT_DEGREES_RE = re.compile(r"""["']?degrees["']?\s*[:=]\s*["']?(\d+)""")


def _drive_calls(msg) -> list[dict]:
    """The drive_robot arguments in an LLM reply, in order.

    Normally these come from real tool calls. But the model sometimes writes
    the call out as text instead — 'drive_robot(direction="forward")', or a
    raw {"name": "drive_robot", "arguments": {...}} block the server didn't
    parse — and that used to be silently ignored, leaving the robot sitting
    still. So when there are no real tool calls, the reply text is searched
    for one, and the last one written is used (it's the model's final
    answer, after any reasoning that mentions other options)."""
    import json as _json
    calls = []
    for tc in (msg.tool_calls or []):
        if tc.function.name != "drive_robot":
            continue
        try:
            calls.append(_json.loads(tc.function.arguments))
        except Exception:
            calls.append({})
    if calls:
        return calls
    text = _strip_think(msg.content or "")
    if "drive_robot" not in text and "direction" not in text:
        return []
    found = list(_TEXT_DIRECTION_RE.finditer(text))
    if not found:
        return []
    last = found[-1]
    args = {"direction": last.group(1)}
    # degrees may come before or after direction within the same call.
    deg = _TEXT_DEGREES_RE.search(text[max(0, last.start() - 80): last.end() + 80])
    if deg and int(deg.group(1)) in _TURN_DEGREE_CHOICES:
        args["degrees"] = int(deg.group(1))
    print(f"[Recovered drive_robot call written as text: {args}]", flush=True)
    return [args]


def _sensor_snapshot(indices: Optional[list[int]] = None) -> Optional[tuple[list, str]]:
    """Capture everything a driving decision must see, all at once: a fresh
    image from each camera in *indices* (default: every camera), the front
    laser distance, and the gyro. Returns (image_content_parts, sensor_text),
    or None if no camera image could be captured — callers must not drive
    without one.

    Every drive decision — the navigator's (front camera each step, side
    cameras when choosing a turn) and the chat LLM's (see
    _drive_with_sensor_check) — goes through this."""
    import math
    t0 = time.monotonic()
    frames = _capture_camera_frames(warmup_frames=2, indices=indices)
    expected = len(indices) if indices is not None else len(_find_camera_indices())
    print(f"[Cameras: {len(frames)} of {expected} captured in {time.monotonic() - t0:.1f} s"
          + (" — one at a time" if CAMERA_SHARING == "one_at_a_time" or _camera_all_take_turns
             else " — some USB ports taking turns" if _camera_exclusive_groups
             else " — all streaming") + "]", flush=True)
    if not frames:
        return None

    # Left-to-right as the robot sees the world (left 60, front, right 60),
    # so the views read as one panorama; uncalibrated cameras go last.
    def _order(frame) -> float:
        label = (CAMERA_DIRECTIONS.get(frame[0]) or "").strip().lower()
        angle = CAMERA_ANGLES_DEG.get(label)
        return -angle if angle is not None else 1e9
    frames = sorted(frames, key=_order)

    # Each image is captioned right before it, so the model can't mix up
    # which view is which.
    images = []
    for idx, _, b64 in frames:
        images.append({"type": "text", "text": f"[{_camera_view_desc(idx)}]"})
        images.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    labels = "; ".join(_camera_view_desc(idx) for idx, _, _ in frames)

    state = _laser_state()
    kind, ahead = state
    laser = _laser_text(state)
    # Logged on every decision so the debug page shows what the LLM was told.
    if kind == "fault":
        print("[Laser: sensor not measuring (unplugged or CAN fault) — forward refused]", flush=True)
    elif kind == "none":
        print("[Laser: no reading]", flush=True)
    elif kind == "clear":
        print("[Laser: nothing in range — laser reports clear; camera decides]", flush=True)
    elif kind == "unsure":
        print(f"[Laser: unsure ({_laser_status_name()}) — camera decides]", flush=True)
    else:
        print(f"[Laser: {ahead:.2f} m]", flush=True)

    g = _gyro()
    if g is None:
        gyro = "Gyro: no reading right now."
    else:
        pitch, roll = math.degrees(g["pitch"]), math.degrees(g["roll"])
        gyro = (f"Gyro: heading {math.degrees(_wrap_rad(g['yaw'])):.0f} deg "
                "(counter-clockwise positive), "
                f"turning at {math.degrees(g['rate']):.0f} deg/s, "
                f"pitch {pitch:.1f} deg, roll {roll:.1f} deg.")
        if max(abs(pitch), abs(roll)) > ROAM_GYRO_TILT_WARN_DEG:
            gyro += (" WARNING: you're tilted — you may be on a ramp, an edge, "
                     "or something you've driven onto.")

    text = (f"Camera views above, each captioned, left to right: {labels}.\n"
            f"{laser}\n{gyro}")
    return images, text


def _latest_user_text(history: list[dict]) -> str:
    for m in reversed(history):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            return m["content"]
    return ""


def _drive_with_sensor_check(
    client: OpenAI, system_prompt: str, history: list[dict], args: dict,
) -> str:
    """Run a drive_robot call the chat LLM made — but only after showing it
    a fresh camera image, gyro and laser reading and letting it confirm or
    change the move. The chat LLM otherwise decides to drive from the
    conversation alone, without having looked; this makes every chat drive
    decision as informed as the navigator's. Costs one extra LLM call per
    move, and nothing when the conversation doesn't involve driving."""
    import json as _json
    if args.get("direction", "stop") == "stop":
        return _tool_drive_robot("stop")   # stopping never needs a look first
    block = _robot_drive_block()
    if block:
        return f"Didn't move: {block}."
    snap = _sensor_snapshot()
    if snap is None:
        return ("Didn't move: no camera image is available, and I never drive "
                "without looking first.")
    images, sensors = snap
    asked = _latest_user_text(history)
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    *images,
                    {"type": "text", "text": (
                        "(Automatic pre-move check — not from the person.) "
                        f"The person said: \"{asked}\". In response you called "
                        f"drive_robot({_json.dumps(args)}). Before it runs, this "
                        f"is what you sense right now:\n{sensors}\n"
                        "Make the drive_robot call you actually want given this — "
                        "the same one if it's still right — or make no call if "
                        "moving isn't safe or isn't what they asked. At most ONE call."
                    )},
                ]},
            ],
            tools=[DRIVE_ROBOT_TOOL],
            tool_choice="auto",
            max_tokens=300,
            timeout=ROAM_NAV_LLM_TIMEOUT,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as exc:
        return f"Didn't move: the pre-move sensor check failed ({exc})."
    msg = resp.choices[0].message
    for final in _drive_calls(msg)[:1]:
        print(f"[Chat drive after sensor check: drive_robot({final})]", flush=True)
        result = _tool_drive_robot(final.get("direction", "stop"), final.get("degrees"))
        changed = "" if final == args else f" (changed the move to {_json.dumps(final)})"
        return f"Checked the camera, gyro and laser first{changed}. {result}"
    reason = re.sub(r"\s+", " ", _strip_think(msg.content or "")).strip()[:200]
    print(f"[Chat drive cancelled after sensor check] {reason}", flush=True)
    return ("Didn't move: after checking the camera, gyro and laser, decided not to."
            + (f" {reason}" if reason else ""))


# "required" makes the server return a real tool call every step instead of
# letting the model reply with text; downgraded to "auto" automatically if the
# server doesn't support it (see the except in _roam_navigate_step).
_nav_tool_choice = "required"


def _nav_llm_call(client: OpenAI, image_content: list, text: str, tool: dict):
    """One navigator LLM call: system prompt, captioned camera images plus
    text, and a single drive_robot tool. Returns the reply message."""
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": _EXPLORE_SYSTEM_PROMPT},
            {"role": "user", "content": [*image_content, {"type": "text", "text": text}]},
        ],
        tools=[tool],
        tool_choice=_nav_tool_choice,
        max_tokens=1000,
        timeout=ROAM_NAV_LLM_TIMEOUT,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return resp.choices[0].message


def _nav_tool_with(directions: list[str], extra_description: str = "",
                   require_degrees: bool = False) -> dict:
    """The navigator's drive_robot tool, restricted to *directions*."""
    tool = copy.deepcopy(_NAV_DRIVE_ROBOT_TOOL)
    params = tool["function"]["parameters"]
    params["properties"]["direction"]["enum"] = directions
    if require_degrees:
        params["required"] = params["required"] + ["degrees"]
    tool["function"]["description"] += extra_description
    return tool


def _nav_front_tool() -> dict:
    """Stage 1 (front camera only). With no turn in progress, the model can
    only say *that* it needs to turn — it hasn't seen the sides yet, so the
    side is chosen in stage 2 (_nav_choose_turn). Mid-scan, only the
    committed turn direction is offered."""
    if _nav_scan["dir"] is None:
        return _nav_tool_with(
            ["forward", "turn", "stop", "wait_for_person"],
            " Use turn when forward is obstructed: you'll then be shown your left "
            "and right cameras to choose which way to turn.",
        )
    return _nav_tool_with(["forward", _nav_scan["dir"], "stop", "wait_for_person"])


def _nav_choose_turn(client: OpenAI, memory: str) -> Optional[tuple[str, int, str]]:
    """Stage 2: forward is obstructed and no turn is in progress. Capture the
    left and right cameras and have the model pick the safer, more open side
    and how far to turn. Returns (rotate_left|rotate_right, degrees, its
    observation), or None if there's no side image or no usable answer —
    the caller then stays put this step rather than turning blind."""
    snap = _sensor_snapshot(_camera_indices_for({"left", "right"}))
    if snap is None:
        return None
    image_content, sensors = snap
    msg = _nav_llm_call(
        client, image_content,
        f"{memory}\n\n{sensors}\n\n"
        "Forward is obstructed, so you're going to turn. These are your LEFT and "
        "RIGHT cameras, each pointing 60 degrees off straight ahead. Compare them "
        "and choose the safer, more open side — rotate_left or rotate_right — and "
        "how far: 60 degrees leaves you facing roughly what that camera shows. "
        "You'll keep turning that way until forward is clear. Make ONE "
        "drive_robot call, using the tool.",
        _nav_tool_with(["rotate_left", "rotate_right"], require_degrees=True),
    )
    calls = _drive_calls(msg)
    if not calls or calls[0].get("direction") not in ("rotate_left", "rotate_right"):
        print("[Explore side check: no usable turn choice — staying put]", flush=True)
        return None
    args = calls[0]
    observation = re.sub(r"\s+", " ", str(args.get("observation", "") or "")).strip()
    if observation:
        print(f"[Explore sees (sides): {observation}]", flush=True)
    degrees = args.get("degrees") if args.get("degrees") in _TURN_DEGREE_CHOICES else 60
    print(f"[Explore: side check chose {args['direction']} {degrees} deg]", flush=True)
    return args["direction"], degrees, observation


def _roam_navigate_step(client: OpenAI, paused: Callable[[], bool]) -> bool:
    """Ask the LLM to choose one bounded drive_robot movement based on the
    current camera views, then execute it. Called back-to-back by the
    explore thread in roam_main — it doesn't return until the move has
    finished, so each call's photo is taken after the previous move — see that
    function for why exploring and conversing are split across two threads.

    *paused* reports whether a conversation is going on. The explore thread
    only calls this while it's False, but a conversation can start during
    the (multi-second) LLM call or the move itself, so it's re-checked right
    before driving and on every refresh during the move — the navigator
    never moves the robot while someone is talking to it.

    Returns True if the navigator chose "wait_for_person" (it sees a person
    and is holding position for them), so the caller can start a
    conversation. A plain "stop" returns False and exploring carries on.

    Two stages. Every step starts with the FRONT camera only (plus laser and
    gyro): move forward if it's clear, otherwise "turn". A new turn then
    captures the LEFT and RIGHT cameras (_nav_choose_turn) and the model
    picks the safer side from those; mid-scan the committed direction is
    reused without re-checking the sides, so it can't wiggle. Only capturing
    the side cameras when actually turning also keeps ordinary forward steps
    fast when cameras have to take turns. Each image is captioned with where its
    camera points (_camera_view_desc).

    Uses _EXPLORE_SYSTEM_PROMPT — a minimal, navigation-only prompt, not the
    chatbot's personality prompt — and only exposes a navigator-only
    drive_robot tool (_nav_front_tool / _nav_tool_with), so this cheap,
    frequent decision is never diluted by conversational context. Each request also carries the navigation memory
    (see _nav_memory_text) — heading and the last few decisions — so the
    model doesn't repeat itself. If the model doesn't return a tool call (e.g.
    the backend doesn't support forcing one), the robot simply stays put
    for this cycle, which is the safe failure mode.

    Every decision gets a fresh camera image, gyro and laser reading via
    _sensor_snapshot(); without an image there's no decision this cycle.
    Only the first drive_robot call in a reply is carried out — a second one
    would be acting on an image taken before the first move.
    """
    global _nav_tool_choice
    import math

    def _record(note: str, action: str, result: str) -> None:
        with _nav_lock:
            _nav_history.append({
                "t": time.time(), "pose": pose_before, "note": note,
                "action": action, "result": result,
            })

    # ── Stage 1: the front camera decides forward vs. turn ─────────────────
    snap = _sensor_snapshot(_camera_indices_for({"front"}))
    if snap is None:
        return False
    image_content, sensors = snap
    _nav_sync_heading()
    memory = _nav_memory_text()
    with _nav_lock:
        pose_before = dict(_nav_pose)
    try:
        msg = _nav_llm_call(
            client, image_content,
            f"{memory}\n\n{sensors}\n\n{_nav_scan_text()}\n\n"
            "This is your FRONT camera. Make ONE drive_robot call, using the tool.",
            _nav_front_tool(),
        )
        text = re.sub(r"\s+", " ", _strip_think(msg.content or "")).strip()
        if text:
            print(text, flush=True)
        note = text[:200] or "(no comment)"
        calls = _drive_calls(msg)
        if not calls:
            _record(note, "no drive_robot call", "stayed put")
            return False
        # One move per decision: any further calls were planned from the
        # pre-move image. The next step re-checks the sensors instead.
        args = calls[0]
        if paused():
            # A conversation started while the LLM was deciding — drop
            # the stale decision; the person owns the robot now.
            print("[Explore: conversation started, discarding move]", flush=True)
            return False
        observation = re.sub(r"\s+", " ", str(args.pop("observation", "") or "")).strip()
        if observation:
            print(f"[Explore sees (front): {observation}]", flush=True)
            note = observation[:300]
        print(f"[Explore: drive_robot({args})]", flush=True)
        direction = args.get("direction", "stop")
        degrees = args.get("degrees")

        # ── Stage 2: turning — the side cameras pick the direction ─────────
        overridden = ""
        if direction in ("turn", "rotate_left", "rotate_right"):
            if _nav_scan["dir"] is not None:
                # Mid-scan: keep the committed direction (the tool only
                # offers it, but the model can still produce something else).
                if direction not in ("turn", _nav_scan["dir"]):
                    overridden = (f" (you asked for {direction}, but you're scanning "
                                  f"{_nav_scan['dir']}, so it turned that way instead)")
                    print(f"[Explore: keeping scan direction — {direction} → {_nav_scan['dir']}]", flush=True)
                direction = _nav_scan["dir"]
            else:
                side = _nav_choose_turn(client, memory)
                if side is None:
                    _record(note, "turn", "stayed put: couldn't check the side cameras")
                    return False
                direction, degrees, side_note = side
                if side_note:
                    note = f"{note} | sides: {side_note}"[:400]
                if paused():
                    print("[Explore: conversation started, discarding move]", flush=True)
                    return False

        saw_person = direction == "wait_for_person"
        turning = direction in ("rotate_left", "rotate_right")
        gyro_before = _gyro() if turning else None
        result = _tool_drive_robot("stop" if saw_person else direction,
                                   degrees, should_abort=paused)
        action = direction + (f" {degrees} deg" if degrees and turning else "")
        result += overridden

        # Update the scan: turning extends it, actually moving forward
        # (or stopping for a person) ends it.
        if turning and result.startswith(("Turned", "Interrupted", "Stopped")):
            gyro_after = _gyro()
            if gyro_before is not None and gyro_after is not None:
                turned = abs(math.degrees(_wrap_rad(gyro_after["yaw"] - gyro_before["yaw"])))
            else:
                turned = degrees if degrees in _TURN_DEGREE_CHOICES else 90
                turned = turned if result.startswith("Turned") else 0.0
            _nav_scan["dir"] = direction
            _nav_scan["deg"] += turned
        elif direction == "forward" and (
                result.startswith("Moved")
                or (result.startswith("Stopped early") and "after 0.0s" not in result)):
            _nav_reset_scan()
        elif saw_person:
            _nav_reset_scan()
        _record(note, action, result)
        # Only an explicit "a person is here" starts a conversation —
        # a plain stop (obstacle, unclear view) just stays put this step.
        if saw_person:
            return True
    except Exception as exc:
        print(f"[_roam_navigate_step error] {exc}", file=sys.stderr)
        # An older vLLM may not support tool_choice="required" and reject
        # every request — fall back to "auto" (the text-call recovery in
        # _drive_calls still applies) rather than never moving again.
        if _nav_tool_choice == "required" and "tool_choice" in str(exc).lower():
            _nav_tool_choice = "auto"
            print("[Explore: server rejected tool_choice=required — using auto]", flush=True)
    return False


# ── Debug Dashboard ────────────────────────────────────────────────────────────
# While operating the robot, the person at the Driver Station laptop can't
# see this machine's own terminal — only the DS/NT link to the robot. This
# serves a small live-updating page any browser on that laptop can open to
# watch what's happening: what Sparky heard, which tools it ran, which way
# it's driving, what it said, and any errors. It works by mirroring every
# line printed to the real terminal into a ring buffer (see _TeeStream)
# rather than instrumenting each call site individually, so anything already
# printed for the terminal — present or future — shows up here for free.
DEBUG_HTTP_PORT = 8765

_debug_lock   = threading.Lock()
_debug_status: dict = {}


def _local_ip() -> str:
    """Best-effort LAN IP for this machine, for printing the dashboard URL.
    Doesn't actually send any packets — just asks the OS which local address
    it would route through to reach an external host."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return "localhost"


def _debug_set_status(**kwargs) -> None:
    with _debug_lock:
        _debug_status.update(kwargs)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class _TeeStream:
    """Mirrors writes to the real stream into the debug ring buffer. Line-
    buffered so partial `print(..., end="")` writes only show up once their
    line is eventually completed by a later write containing "\\n"."""

    def __init__(self, real, lines: "collections.deque", lock: threading.Lock, prefix: str = ""):
        self._real   = real
        self._lines  = lines
        self._lock   = lock
        self._prefix = prefix
        self._buf    = ""

    def write(self, s: str) -> int:
        self._real.write(s)
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                line = line.strip("\r")
                if line.strip():
                    self._lines.appendleft(f"{time.strftime('%H:%M:%S')}  {self._prefix}{line}")
        return len(s)

    def flush(self) -> None:
        self._real.flush()

    def isatty(self) -> bool:
        return self._real.isatty()


def start_debug_dashboard() -> None:
    """Start the live debug dashboard: tee stdout/stderr into a ring buffer
    and serve it over HTTP so a browser on the Driver Station laptop can
    watch it live. Safe to call once, as early as possible in main() so
    startup output is captured too."""
    import collections
    import http.server

    lines: "collections.deque[str]" = collections.deque(maxlen=500)
    sys.stdout = _TeeStream(sys.stdout, lines, _debug_lock)
    sys.stderr = _TeeStream(sys.stderr, lines, _debug_lock, prefix="[stderr] ")

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with _debug_lock:
                status = dict(_debug_status)
                body_lines = list(lines)
            status_html = "".join(
                f"<span class=k>{_esc(k)}</span>=<span class=v>{_esc(str(v))}</span>&nbsp;&nbsp; "
                for k, v in status.items()
            )
            log_html = "\n".join(_esc(l) for l in body_lines)
            html = (
                "<!doctype html><html><head><meta http-equiv=refresh content=2>"
                "<title>Sparky Debug</title><style>"
                "body{background:#111;color:#ddd;font-family:monospace;padding:1em}"
                "#status{background:#222;padding:.6em 1em;margin-bottom:1em;border-radius:6px}"
                ".k{color:#7fd7ff}.v{color:#fff;font-weight:bold}"
                "pre{white-space:pre-wrap;word-break:break-word}"
                "</style></head><body>"
                "<h2>Sparky Debug Dashboard</h2>"
                f"<div id=status>{status_html or 'starting…'}</div>"
                f"<pre>{log_html}</pre>"
                "</body></html>"
            )
            payload = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args) -> None:
            pass   # don't feed our own HTTP access log back into the tee

    def _serve() -> None:
        try:
            server = http.server.ThreadingHTTPServer(("0.0.0.0", DEBUG_HTTP_PORT), _Handler)
            server.serve_forever()
        except Exception as exc:
            print(f"[debug dashboard] failed to start: {exc}", file=sys.stderr)

    threading.Thread(target=_serve, daemon=True).start()

    # The Driver Station laptop is on WiFi and this machine is on Ethernet,
    # both bridged through the robot's radio — so this machine's IP isn't
    # necessarily known or stable from the DS laptop's side. Advertise over
    # mDNS (already used for "robot.local"-style FRC hostnames, so DS laptops
    # are already set up to resolve ".local" names) instead of relying on a
    # raw IP the operator would have to look up.
    import socket
    hostname = socket.gethostname()
    _publish_debug_service()
    print(
        f"Debug  → http://{hostname}.local:{DEBUG_HTTP_PORT}/ "
        f"(or http://{_local_ip()}:{DEBUG_HTTP_PORT}/ if .local doesn't resolve) "
        "— open on the Driver Station laptop"
    )


def _publish_debug_service() -> None:
    """Best-effort mDNS/DNS-SD announcement so the dashboard is discoverable
    by name (e.g. via any Bonjour/zeroconf browser) without even needing the
    hostname. Purely additive — if avahi isn't installed, the .local
    hostname printed by start_debug_dashboard still works on its own."""
    import shutil
    import subprocess
    if shutil.which("avahi-publish") is None:
        return
    try:
        subprocess.Popen(
            ["avahi-publish", "-s", "Sparky Debug Dashboard", "_http._tcp", str(DEBUG_HTTP_PORT)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    start_debug_dashboard()

    print("=== Voice AI Chatbot ===")
    print(f"LLM : {LLM_MODEL}")
    print(f"URL : {LLM_BASE_URL}\n")

    import argparse
    _early_parser = argparse.ArgumentParser(add_help=False)
    _early_parser.add_argument("--calibrate-cameras", action="store_true")
    _early_args, _ = _early_parser.parse_known_args()
    if _early_args.calibrate_cameras:
        # Camera-only setup: skip audio device selection, sample-rate
        # detection, and model loading entirely — none of that is needed
        # just to assign direction labels to whatever cameras are plugged in.
        calibrate_camera_directions()
        return

    # Show available devices
    print("Audio devices:")
    for i, dev in enumerate(sd.query_devices()):
        tags = ("" if dev["max_input_channels"]  == 0 else " [in]") + \
               ("" if dev["max_output_channels"] == 0 else " [out]")
        print(f"  {i:2d}: {dev['name']}{tags}")
    print()

    in_dev,  in_name  = _select_input_device()
    out_dev, out_name = _select_output_device()
    camera_indices    = _find_camera_indices()

    # Set sample rates to match the actual hardware devices.
    global SAMPLE_RATE, FRAME_SAMPLES, OUTPUT_SAMPLE_RATE
    SAMPLE_RATE        = _detect_sample_rate(in_dev)
    FRAME_SAMPLES      = int(SAMPLE_RATE * FRAME_MS / 1000)
    OUTPUT_SAMPLE_RATE = int(sd.query_devices(out_dev)["default_samplerate"]) if out_dev is not None else 22_050

    print(f"Mic    → {in_name}")
    print(f"Output → {out_name}")
    if camera_indices:
        print(f"Camera → {len(camera_indices)} detected (enabled): "
              f"{', '.join(_camera_label(i) for i in camera_indices)}")
        for line in _camera_report():
            print(f"         {line}")
    else:
        print("Camera → not detected (camera features disabled)")

    parser = argparse.ArgumentParser(description="Voice AI Chatbot")
    parser.add_argument(
        "--mode", choices=["standard", "roam"], default="roam",
        help="Operating mode (default: roam)",
    )
    parser.add_argument(
        "--calibrate-cameras", action="store_true",
        help="Interactively assign a direction label to each connected camera, then exit.",
    )
    args, _ = parser.parse_known_args()
    mode = args.mode
    print(f"Mode   → {mode}")
    if mode == "roam":
        print(f"Robot  → {ROBOT_NT_HOST} (NetworkTables, connects lazily on first drive_robot call)")

    # Default personality: Sparky — skip interactive prompt
    p = PERSONALITIES["Sparky"]
    personality_name, system_prompt, voice_name, rvc_model = (
        "Sparky", p["prompt"], p["voice"], p.get("rvc"),
    )
    _debug_set_status(mode=mode, personality=personality_name, state="starting")

    # Load models
    print("\nLoading models…")
    print(f"  Whisper ({WHISPER_SIZE})…", end=" ", flush=True)
    whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
    print("ready")

    print(f"  Piper TTS ({voice_name})…", end=" ", flush=True)
    get_voice(voice_name)
    print("ready")

    if rvc_model:
        print(f"  RVC ({rvc_model})…", flush=True)
        get_rvc(rvc_model)
        print("  RVC ready")

    vad    = webrtcvad.Vad(VAD_MODE)
    client = OpenAI(base_url=LLM_BASE_URL, api_key="none")

    # Make these available to the background "stop" interrupt listener.
    global _in_dev, _vad, _whisper, _out_dev
    _in_dev, _vad, _whisper, _out_dev = in_dev, vad, whisper, out_dev

    if mode == "roam":
        roam_main(client, whisper, vad, in_dev, out_dev,
                  personality_name, system_prompt, voice_name, rvc_model)
        return

    # ── Standard Mode ─────────────────────────────────────────────────────────
    history: list[dict] = []

    conversation_mode = False

    print(f"\nReady!  Say '{WAKE_PHRASE}' to start, Ctrl-C to quit.")
    print(f"Say '{WAKE_PHRASE} start conversation mode' to talk freely without the wake word.\n")
    speak(f"Ready. I am {personality_name}. Say hey Sparky to wake me up.", out_dev, voice_name, rvc_model)

    while True:
        # ── Input: conversation mode (no wake word) ───────────────────────────
        if conversation_mode:
            try:
                audio = record_speech(in_dev, vad)
            except KeyboardInterrupt:
                print("\nGoodbye.")
                speak("Goodbye!", out_dev, voice_name, rvc_model)
                break

            if audio is None:
                continue

            print("[Transcribing…]", end=" ", flush=True)
            text = transcribe(audio, whisper)
            if not text:
                continue

        # ── Input: wake word mode ─────────────────────────────────────────────
        else:
            try:
                inline_question = wait_for_wake_word(in_dev, vad, whisper)
            except KeyboardInterrupt:
                print("\nGoodbye.")
                speak("Goodbye!", out_dev, voice_name, rvc_model)
                break

            play_beep(out_dev)

            if inline_question:
                text = inline_question
                print(f"[Inline question: '{text}']")
            else:
                try:
                    print("[Listening for question…]", end="", flush=True)
                    audio = record_speech(in_dev, vad)
                except KeyboardInterrupt:
                    print("\nGoodbye.")
                    speak("Goodbye!", out_dev, voice_name, rvc_model)
                    break

                if audio is None:
                    continue

                print("[Transcribing…]", end=" ", flush=True)
                text = transcribe(audio, whisper)
                if not text:
                    continue

        print(f"You: {text}")

        if _normalize_speech(text) in _GOODBYE_PHRASES:
            speak("Goodbye!", out_dev, voice_name, rvc_model)
            conversation_mode = False
            break

        if _wants_conv_on(text) and not conversation_mode:
            conversation_mode = True
            print("[Conversation mode ON — speak freely, say 'stop conversation mode' to return to wake word]\n")
            speak("Conversation mode on. I'm listening.", out_dev, voice_name, rvc_model)
            continue

        if _wants_conv_off(text) and conversation_mode:
            conversation_mode = False
            print(f"[Wake word mode — say '{WAKE_PHRASE}' to activate]\n")
            speak(f"Returning to wake word mode. Say hey Sparky to wake me up.", out_dev, voice_name, rvc_model)
            continue


        print("[Thinking…]")
        try:
            llm_reply(client, history, text, out_dev, system_prompt, voice_name, rvc_model)
        except Exception as exc:
            print(f"[LLM error] {exc}")
            speak("Sorry, I had trouble reaching the language model.", out_dev)
        personality_name, system_prompt, voice_name, rvc_model = _apply_pending_personality(
            out_dev, personality_name, system_prompt, voice_name, rvc_model, history)


if __name__ == "__main__":
    main()
