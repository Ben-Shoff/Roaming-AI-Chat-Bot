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
# Run once at startup to set the speaker volume (see _set_speaker_volume):
# the P10S USB speaker's PCM control at 50%, unmuted. Empty list = leave the
# volume alone.
SPEAKER_VOLUME_CMD = ["amixer", "-c", "P10S", "sset", "PCM", "50%", "unmute"]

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

# Continuous motion (see _MotionController). True: the robot keeps rolling
# while the navigator decides its next move, instead of stopping after every
# 2 s forward step. False: the old stop-and-go steps.
ROAM_CONTINUOUS         = True
ROAM_FORWARD_LEASE_SEC  = 2.5    # each forward decision keeps the robot moving this long unless renewed
ROAM_ACCEL_MPS2         = 0.5    # how fast forward speed ramps up (slowing down is immediate)
ROAM_SLOW_M             = 2.0    # laser distance where forward speed starts ramping down
ROAM_CREEP_MPS          = 0.15   # forward speed just above ROAM_LASER_STOP_M
ROAM_UNSURE_MPS         = 0.25   # forward speed while the laser is unsure (noise issue)
ROAM_TURN_TOLERANCE_DEG = 5.0    # a gyro turn is done within this many degrees of its target
ROAM_TURN_SLOW_DEG      = 20.0   # slow the turn down over its last this-many degrees
ROAM_TURN_MIN_RPS       = 0.35   # slowest rotation speed near the end of a gyro turn
ROAM_TURN_TIMEOUT_SEC   = 4.0    # give up on a turn that hasn't finished in this long
ROAM_MOTION_LOG_SEC     = 1.0    # how often the debug page gets a "[Motion: …]" line while moving
# Veering (continuous mode only): forward while turning gently, for steering
# around something off to one side or following a hallway. At 0.5 m/s this is
# a curve about 1.4 m in radius — ~50 degrees over one lease.
ROAM_VEER_RPS           = 0.35   # turn rate while veering, rad/s (~20 deg/s)
ROAM_VEER_MIN_M         = 1.5    # no veering when the laser reads closer than this — turn in place instead
ROAM_VEER_RATE_GAIN     = 0.5    # gyro correction of the veer rate (0 = open loop)
# Turn scans (see _nav_scan): after the side check's turn, at most this many
# more turn steps of at most this many degrees before the navigator has to go
# forward or stop. The scan ends once the robot has rolled this far forward.
ROAM_SCAN_EXTRA_STEPS   = 1
ROAM_SCAN_EXTRA_MAX_DEG = 30
ROAM_SCAN_END_M         = 0.3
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
                            "front camera."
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
# ── Navigator answers: one move word ──────────────────────────────────────────
# The navigator used to answer with a drive_robot tool call. Writing out
# {"name": "drive_robot", "arguments": {"direction": "forward"}} took ~27
# tokens — about 0.5 s of every ~1.3 s decision. It now answers with a single
# move word instead (~3 tokens, read by _nav_parse_move). And with no tool
# definition in the request, the start of every request (the system prompt
# below) is identical, so the server reuses it every time: offering different
# choices per step used to change the tool definition, and each such cache
# miss cost ~0.37 s. The words allowed each step are listed in the request
# text instead, and _roam_navigate_step still enforces them.
#
# wait_for_person is separate from stop: the navigator also stops for walls
# and obstacles, and a stop that means "person" starts a conversation.
#
# EXPLANATIONS OFF — the navigator answers only the move word. To have it
# explain itself again, change _NAV_ANSWER_RULE to ask for "<move word>: <one
# sentence on what the cameras show>" and raise ROAM_NAV_MAX_TOKENS to ~80;
# _nav_parse_move takes the first move word and logs the rest.
ROAM_NAV_MAX_TOKENS = 8
_NAV_ANSWER_RULE = (
    "Answer with only the move word — no explanation, no punctuation, no other text."
)
_NAV_MOVES_TEXT = (
    "Moves — each request lists the words you may use right now: "
    + (f"forward: keep rolling straight ahead for the next {ROAM_FORWARD_LEASE_SEC:.1f} "
       "seconds; choose it again each step to keep going. "
       "veer_left / veer_right: keep rolling but curve gently that way (about "
       f"{ROAM_VEER_RPS * 180 / 3.141592653589793:.0f} degrees per second) — to steer "
       "around something off to one side of your path, or to follow a hallway or wall, "
       f"when the way ahead is open; needs at least {ROAM_VEER_MIN_M:.1f} m of room ahead. "
       if ROAM_CONTINUOUS else
       f"forward: drive straight ahead for {ROAM_MAX_CMD_SEC:.0f} seconds. ")
    + "turn: forward is obstructed — you'll then be shown your left and right cameras "
    "to choose a side. "
    "rotate_left_<degrees> / rotate_right_<degrees>, e.g. rotate_left_60: turn in "
    "place that many degrees — only when a request offers it. "
    "stop: stay still — an obstacle, a blocked or unclear view, or being unsure. "
    "wait_for_person: ONLY when you can actually see a person nearby — it stops the "
    "robot and greets them. "
)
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
    "drive base. Your only output is a single move word (the moves are listed "
    "at the end). "
    "The cameras are your PRIMARY sensor: every decision must be based on "
    "what the camera views show, and a move is only safe if the cameras show a "
    "clear path for it. The laser and gyro are supporting information — they "
    "never make a move safe on their own. "
    "Always look carefully at the camera views before deciding. "
    f"{_NAV_ANSWER_RULE} "
    "Explore by moving FORWARD whenever the cameras show a clear path ahead. "
    "Forward is your default: only turn when forward is obstructed — the "
    "cameras show something in your path, or the laser shows less than "
    f"{ROAM_LASER_STOP_M:.0f} m ahead (forward is refused then anyway). Don't turn just "
    "to look around or to vary your route. "
    "Each step works like this. First you see only your FRONT camera: if the "
    "path ahead is clear, move forward; if forward is obstructed, choose turn. "
    "You'll then be shown your LEFT and RIGHT cameras to pick the safer, more "
    "open side. After that turn, move forward as soon as the way ahead is "
    "clear. If it's still blocked you get at most one more small turn the "
    "same way, then you must go forward or stop — stopping lets you check "
    "both sides again. Never alternate left and right: that just wiggles in "
    "place without ever seeing anything new. Each request tells you your "
    "current turn scan; the other turn direction isn't available until "
    "you've moved forward or stopped. "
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
    "Never run into objects. "
    + ("You move continuously: choosing forward keeps you rolling for the next "
       f"{ROAM_FORWARD_LEASE_SEC:.1f} seconds, and each new forward choice keeps you "
       "going — choose forward every step for as long as the way ahead is clear. "
       "veer_left and veer_right also keep you rolling but curve gently that way: "
       "use them when the way ahead is open but something is off to one side of "
       "your path, or to follow a hallway, instead of stopping to turn. They need "
       f"at least {ROAM_VEER_MIN_M:.1f} m of room ahead; if something is directly "
       "in your path or close, use turn. The curve stays within the left or right "
       "part of your front camera's view, so check that part before veering. "
       "Turning in place and stopping, or not deciding in time, stop you. "
       if ROAM_CONTINUOUS else "A single move command moves about one meter. ")
    +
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
    + (f"You also slow down automatically once the laser reads under {ROAM_SLOW_M:.0f} m. "
       if ROAM_CONTINUOUS else "")
    +
    "The robot also has a gyro. When it's reporting, your heading comes from it "
    "and is accurate, and each turn's result says how many degrees the gyro "
    "actually measured — turns often come up short, so use the measured amount, "
    "not the requested one, when working out which way you're facing. "
    + _NAV_MOVES_TEXT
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
    announce: bool = True,
) -> Optional[str]:
    """
    Block until the wake phrase ('hey sparky') is detected.

    *announce*: print the "Say 'hey sparky'…" prompt. Callers that poll with
    a short timeout pass False after the first call so it isn't repeated
    every poll.
    Uses VAD to capture each utterance, then does a fast Whisper transcription
    (beam_size=1) and checks whether 'sparky' appears in the result.

    Returns any question text that was spoken inline after the wake phrase
    (e.g. "hey sparky, what time is it?" → "what time is it?"), or "" if the
    user paused after the wake phrase and will speak their question separately.

    If timeout_sec is set, returns None after that many seconds of waiting
    without the wake phrase being heard. If abort_check is set, it is polled
    all the time, even mid-utterance, and returns None as soon as it returns
    True, dropping whatever was being said.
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
        if announce:
            print(f"\n[Say '{WAKE_PHRASE}' to activate…]", flush=True)
        while True:
            try:
                frame = q.get(timeout=0.5)
            except queue.Empty:
                frame = None

            # Checked every loop iteration (not just on an empty queue) since
            # the input stream continuously delivers frames, so q.get() rarely
            # times out — abort_check/timeout would otherwise almost never run.
            if abort_check is not None and abort_check():
                return None
            if not in_speech:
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
                        t_whisper = time.monotonic()
                        segs, _ = model.transcribe(
                            _to_whisper_audio(audio), language="en", beam_size=1,
                            best_of=1, temperature=0.0,
                        )
                        # (faster-whisper does the work while segs is read)
                        heard = " ".join(s.text for s in segs).lower().strip()
                        # Whisper shares the Spark's CPU with the model
                        # server — logged so slow navigator calls can be
                        # matched against it (see _nav_llm_call).
                        print(f"[Wake check: {len(audio) / SAMPLE_RATE:.1f} s of sound, "
                              f"transcribed in {time.monotonic() - t_whisper:.2f} s: "
                              f"'{heard[:60]}']", flush=True)
                        # Match on the punctuation-free form so "Hey, Sparky"
                        # counts as well as "hey sparky".
                        padded = f" {_normalize_speech(heard)} "
                        for kw in WAKE_KEYWORDS:
                            if f" {kw} " in padded:
                                # Strip the wake phrase and return any trailing question
                                after = padded[padded.index(f" {kw} ") + len(kw) + 2:].strip()
                                print(f"['{heard}' → wake!]", flush=True)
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

        # Exact article title first. Paths are the title with underscores
        # and a capital first letter ("pi" -> "Pi"). The full-text search
        # ranks list articles and loose matches first ("Pi" found a list of
        # astronomers who are "PIs"), so it's only used when no article has
        # that title.
        entry = None
        q = query.strip()
        titles: list[str] = []
        for t in (q, q[:1].upper() + q[1:], q.title()):
            t = t.replace(" ", "_")
            if t and t not in titles:
                titles.append(t)
        for t in titles:
            for prefix in ("A/", ""):
                try:
                    entry = archive.get_entry_by_path(f"{prefix}{t}")
                    break
                except KeyError:
                    pass
            if entry is not None:
                break

        # Then the full-text search.
        if entry is None and archive.has_fulltext_index:
            s = _Searcher(archive).search(_Query().set_query(query))
            # Newer libzim renamed getResults to get_results and returns
            # SearchResult objects (with .path) instead of plain paths.
            get_results = getattr(s, "get_results", None) or s.getResults
            results = list(get_results(0, 1))
            if results:
                entry = archive.get_entry_by_path(getattr(results[0], "path", results[0]))

        if entry is None:
            return f"No Wikipedia article found for '{query}'."

        # A title like "MIT" is usually a redirect to the real article.
        for _ in range(5):
            if not getattr(entry, "is_redirect", False):
                break
            entry = entry.get_redirect_entry()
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
# measured by the gyro when it's available.
#
# A scan is also capped, because with only "keep turning" on offer the
# navigator kept choosing it — 420 degrees in one scan on 2026-12-21. After
# the side check's turn it gets at most ROAM_SCAN_EXTRA_STEPS more turns of
# at most ROAM_SCAN_EXTRA_MAX_DEG ("extra" counts them); then only forward or
# stop. Stopping ends the scan, so the next step can check both sides afresh.
# "odo" is the motion controller's odometer at the last turn: once the robot
# has rolled ROAM_SCAN_END_M past it, the scan is over. Only touched by the
# explore thread.
_nav_scan: dict = {"dir": None, "deg": 0.0, "extra": 0, "odo": 0.0}


def _nav_reset_scan() -> None:
    _nav_scan["dir"] = None
    _nav_scan["deg"] = 0.0
    _nav_scan["extra"] = 0
    _nav_scan["odo"] = 0.0


def _nav_scan_exhausted() -> bool:
    return _nav_scan["dir"] is not None and _nav_scan["extra"] >= ROAM_SCAN_EXTRA_STEPS


def _nav_scan_text() -> str:
    if _nav_scan["dir"] is None:
        return ("Turn scan: not scanning. If forward is obstructed, choose turn — you'll "
                "then see your left and right cameras to pick the side.")
    way = "RIGHT" if _nav_scan["dir"] == "rotate_right" else "LEFT"
    text = (f"Turn scan: you've just turned {way} about {_nav_scan['deg']:.0f} degrees "
            "to find a clear path. ")
    if _nav_scan_exhausted():
        return text + ("No more turning in this scan: move forward if the way ahead is "
                       "clear, otherwise stop — then you can check both sides again.")
    return text + (f"Move forward if the way ahead is clear now. If it's still blocked, "
                   f"you can turn {way} once more by up to {ROAM_SCAN_EXTRA_MAX_DEG} "
                   "degrees, or stop.")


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

    import math
    lines = [
        "Navigation memory (heading is counter-clockwise, and is the gyro heading "
        "when the gyro is reporting).",
        f"Current {_nav_pose_text(pose)}.",
    ]
    if not history:
        lines.append("No moves yet — you've just started exploring.")
        return "\n".join(lines)

    # Kept compact: every token here is read on every decision. Repeats of
    # the same move that just carried on ("forward" x8 while rolling) become
    # one line, and long results are cut down to what matters.
    runs: list[dict] = []
    for h_ in history:
        result = _nav_short_result(h_["result"])
        note = h_["note"] if h_["note"] != "(no comment)" else ""
        last = runs[-1] if runs else None
        if (last is not None and result == "ok" and last["result"] == "ok"
                and h_["action"] == last["action"] and not note and not last["note"]):
            last["count"] += 1
            last["t"] = h_["t"]
            continue
        runs.append({"t": h_["t"], "heading": h_["pose"]["heading"], "action": h_["action"],
                     "result": result, "note": note, "count": 1})
    now = time.time()
    lines.append("Recent moves, oldest first (how long ago, heading then, move: result):")
    for r in runs:
        move = r["action"] + (f" x{r['count']}" if r["count"] > 1 else "")
        seen = f" (you saw: {r['note']})" if r["note"] else ""
        lines.append(f"  {now - r['t']:.0f}s ago, {math.degrees(r['heading']):.0f} deg: "
                     f"{move}: {r['result']}{seen}")
    return "\n".join(lines)


def _nav_short_result(result: str) -> str:
    """A navigation result cut down for the memory (see _nav_memory_text):
    "ok" for a move that simply carried on, the gyro-measured angle for a
    turn, and the first ~70 characters of anything else (refusals, stops)."""
    if result.startswith(("Started ", "Kept ")) or result == "Stopped.":
        return "ok"
    if result.startswith("Turned"):
        m = re.search(r"gyro measured (-?\d+)", result)
        return f"turned {m.group(1)} deg" if m else "turned"
    return result if len(result) <= 70 else result[:67].rstrip() + "..."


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

    _publish = _nt_publish

    if direction == "stop":
        _motion.stop("told to stop")
        _publish(0.0, 0.0, 0.0)
        return "Stopped."

    # Chat moves (the navigator is paused while anyone's talking) take over
    # from whatever the motion controller was doing, so the two never fight.
    _motion.stop("a drive command took over")
    if ROAM_CONTINUOUS and direction in ("rotate_left", "rotate_right"):
        # Gyro closed-loop turn — lands much closer to the requested angle
        # than the timed turn below.
        return _motion.turn(direction, degrees, should_abort=should_abort)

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


# Set when roam mode is exiting (see _shutdown_background_threads). The
# background threads that call into C++ libraries — the frame grabber
# (OpenCV), the motion thread (ntcore) and camera opens — stop at the next
# chance instead of being abandoned mid-call, which made Python's exit abort
# with "FATAL: exception not rethrown".
_SHUTTING_DOWN = threading.Event()


# Every drive command goes through here — _tool_drive_robot's own loop and
# the motion controller's thread both publish — so cmd_seq always goes up by
# exactly one per command, even with two threads publishing.
_nt_publish_lock = threading.Lock()


def _nt_publish(vx: float, vy: float, omega: float) -> None:
    nt = _init_networktables()
    with _nt_publish_lock:
        nt["seq_n"] += 1
        nt["vx"].set(vx)
        nt["vy"].set(vy)
        nt["omega"].set(omega)
        nt["seq"].set(nt["seq_n"])


def _forward_speed_for(kind: str, d: Optional[float]) -> tuple[float, str]:
    """Forward speed (m/s) allowed by a laser reading (_laser_state), and why.
    0 means forward isn't allowed. Slows down toward things the laser sees
    instead of driving full speed until the last moment — which matters once
    the robot no longer stops to look between decisions."""
    if kind == "fault":
        return 0.0, ("the robot says the front laser isn't measuring (unplugged or a "
                     "CAN fault), so I can't tell what's ahead")
    if d is None:
        return 0.0, "the front laser isn't giving a reading, so I can't tell what's ahead"
    if kind == "clear":
        return ROAM_MAX_LINEAR_MPS, "laser: nothing in range"
    if kind == "unsure":
        return ROAM_UNSURE_MPS, "laser unsure, going slowly"
    if d < ROAM_LASER_STOP_M:
        return 0.0, (f"something is {d:.2f} m straight ahead "
                     f"(the limit is {ROAM_LASER_STOP_M:.2f} m)")
    if d >= ROAM_SLOW_M:
        return ROAM_MAX_LINEAR_MPS, f"laser {d:.2f} m"
    frac = (d - ROAM_LASER_STOP_M) / (ROAM_SLOW_M - ROAM_LASER_STOP_M)
    return (ROAM_CREEP_MPS + frac * (ROAM_MAX_LINEAR_MPS - ROAM_CREEP_MPS),
            f"laser {d:.2f} m, slowing down")


class _MotionController:
    """Drives the robot continuously while the navigator thinks.

    Without this, every navigator step was capture -> LLM -> drive 2 s ->
    stop, so the robot stood still for the ~1-1.5 s of every LLM call. Here a
    thread of its own publishes the drive command every ROAM_CMD_REFRESH_SEC,
    and the navigator only changes what it should be doing:

      - forward(): keep rolling forward for the next ROAM_FORWARD_LEASE_SEC.
        Each new forward decision renews the lease; if none comes in time (the
        LLM is slow, hung, or chose something else) the lease runs out and
        the robot stops on its own. A slow or silent LLM always fails safe.
      - turn(): a gyro closed-loop turn to a target heading (timed if the gyro
        isn't reporting). Blocks until it's done — the next photo has to be
        taken facing the new way.
      - stop().

    The thread itself enforces the safety rules on every tick, whatever was
    decided: the laser (speed ramp and 1 m stop, _forward_speed_for), the
    robot being disabled / not in autonomous, and a conversation starting
    (the pause check, for the navigator's forward moves). The robot-side
    cmd_seq watchdog still stops the robot within 0.25 s if this process dies.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mode = "idle"                     # idle | forward | turn
        self._speed = 0.0                       # current forward speed, m/s (ramped)
        self._veer = 0.0                        # veer turn rate while moving forward, rad/s, CCW+ (0 = straight)
        self._lease_until = 0.0
        self._odometer = 0.0                    # metres rolled forward (commanded speed x time)
        self._turn: Optional[dict] = None
        self._pause_check: Callable[[], bool] = lambda: False
        self._thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()   # only one motion thread, ever
        self._last_log = 0.0
        self._last_stop = "not moving yet"

    # ── API (any thread) ────────────────────────────────────────────────────
    def set_pause_check(self, check: Callable[[], bool]) -> None:
        """True while someone's talking to the robot — forward moves stop."""
        self._pause_check = check

    def odometer(self) -> float:
        with self._lock:
            return self._odometer

    def status_text(self) -> str:
        """The robot's current motion, for the navigator's prompt."""
        with self._lock:
            mode, speed, stop, veer = self._mode, self._speed, self._last_stop, self._veer
        if mode == "forward" and veer:
            way = "left" if veer > 0 else "right"
            return (f"Motion: you are currently moving forward at {speed:.2f} m/s and veering "
                    f"{way}. Choose veer_{way} to keep curving, forward to go straight; "
                    "anything else stops or turns you.")
        if mode == "forward":
            return (f"Motion: you are currently moving forward at {speed:.2f} m/s. Choose "
                    "forward to keep going; anything else stops or turns you.")
        if mode == "turn":
            return "Motion: you are turning."
        return f"Motion: you are stopped ({stop})."

    def forward(self, lease_sec: float = ROAM_FORWARD_LEASE_SEC, veer: float = 0.0) -> str:
        """Keep rolling forward for *lease_sec*. *veer* (rad/s, CCW+) curves
        gently while doing so — veer_left / veer_right; 0 goes straight."""
        block = _robot_drive_block()
        if block:
            return f"Didn't move: {block}."
        kind, d = _laser_state()
        speed, why = _forward_speed_for(kind, d)
        if speed <= 0.0:
            return f"Didn't move forward: {why}."
        if veer and kind == "live" and d < ROAM_VEER_MIN_M:
            # Too close to curve around it — that's what turning in place is for.
            return (f"Didn't veer: something is {d:.2f} m straight ahead, too close to curve "
                    f"around (veering needs {ROAM_VEER_MIN_M:.1f} m). Turn instead.")
        how = ("moving forward" if not veer
               else f"veering {'left' if veer > 0 else 'right'}")
        with self._lock:
            if self._mode == "turn":
                return "Didn't move forward: still turning."
            was = (self._mode, self._veer)
            self._mode = "forward"
            self._veer = veer
            self._lease_until = time.monotonic() + lease_sec
        self._ensure_thread()
        same = was == ("forward", veer)
        if not same:
            _debug_set_status(motion=how)
        return (f"{'Kept' if same else 'Started'} {how} for the next "
                f"{lease_sec:.1f} s ({why}).")

    def turn(self, direction: str, degrees: Optional[int],
             should_abort: Optional[Callable[[], bool]] = None) -> str:
        """Turn rotate_left/rotate_right by *degrees* and wait for it. Result
        strings start with Turned / Interrupted / Stopped / Didn't, like
        _tool_drive_robot's."""
        import math
        block = _robot_drive_block()
        if block:
            return f"Didn't move: {block}."
        sign = 1.0 if direction == "rotate_left" else -1.0
        deg = degrees if degrees in _TURN_DEGREE_CHOICES else 90
        g = _gyro()
        done = threading.Event()
        t = {
            "dir": direction, "sign": sign, "deg": deg, "t0": time.monotonic(),
            "start": g["yaw"] if g else None,
            "target": g["yaw"] + sign * math.radians(deg) if g else None,
            "abort": should_abort, "done": done, "result": None, "integ": 0.0,
        }
        with self._lock:
            self._finish_turn_locked("Interrupted by another turn — stopped.")
            self._mode = "turn"
            self._speed = 0.0
            self._turn = t
        self._ensure_thread()
        _debug_set_status(motion=f"turning {direction.split('_')[1]} {deg} deg")
        done.wait(ROAM_TURN_TIMEOUT_SEC + 2.0)
        if t["result"] is None:   # the thread never finished it — shouldn't happen
            self.stop("turn didn't finish")
        return t["result"] or "Stopped: the turn didn't finish."

    def stop(self, reason: str = "told to stop") -> None:
        with self._lock:
            was = self._mode
            self._halt_locked(reason, log=was != "idle")
            if was != "idle":
                try:
                    _nt_publish(0.0, 0.0, 0.0)
                except Exception:
                    pass

    # ── internals ───────────────────────────────────────────────────────────
    def _ensure_thread(self) -> None:
        with self._thread_lock:
            if _SHUTTING_DOWN.is_set():
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="motion")
                self._thread.start()

    def _halt_locked(self, reason: str, log: bool = True) -> None:
        """Go idle (caller holds the lock and publishes the zero)."""
        if log and self._mode != "idle":
            print(f"[Motion: stopped — {reason}]", flush=True)
        if self._mode == "turn":
            self._finish_turn_locked(f"Interrupted — stopped ({reason}).")
        self._mode = "idle"
        self._speed = 0.0
        self._veer = 0.0
        self._last_stop = reason
        _debug_set_status(motion=f"stopped ({reason})")

    def _finish_turn_locked(self, result: str) -> None:
        t = self._turn
        if t is None:
            return
        import math
        # Heading bookkeeping for the navigation memory: the integrated
        # command, then the gyro's own heading when it's reporting.
        _nav_record_turn(t["integ"])
        _nav_sync_heading()
        g = _gyro()
        elapsed = time.monotonic() - t["t0"]
        way = t["dir"].split("_")[1]
        measured = None
        if t["start"] is not None and g is not None:
            measured = math.degrees(_wrap_rad(g["yaw"] - t["start"])) * t["sign"]
            if result.startswith("Turned"):
                result = result[:-1] + f" (the gyro measured {measured:.0f} degrees)."
        # One line per turn on the debug page, to check turn accuracy.
        how = ("gyro" if t["target"] is not None else "timed, no gyro")
        got = f"gyro measured {measured:.0f}°" if measured is not None else "no gyro reading"
        outcome = "" if result.startswith("Turned") else f" — ended early: {result}"
        print(f"[Motion: turn {way} — asked {t['deg']}°, {got} in {elapsed:.1f} s "
              f"({how}){outcome}]", flush=True)
        if measured is not None:
            # The robot coasts a little after the command stops — log where it
            # actually settles, which is the real accuracy of the turn.
            start, sign, deg = t["start"], t["sign"], t["deg"]

            def _settled() -> None:
                g2 = _gyro()
                if g2 is not None:
                    final = math.degrees(_wrap_rad(g2["yaw"] - start)) * sign
                    print(f"[Motion: turn {way} settled at {final:.0f}° "
                          f"(asked {deg}°, off by {final - deg:+.0f}°)]", flush=True)

            timer = threading.Timer(0.5, _settled)
            timer.daemon = True
            timer.start()
        t["result"] = result
        self._turn = None
        if self._mode == "turn":
            self._mode = "idle"
            self._speed = 0.0
            self._last_stop = "finished turning"
            _debug_set_status(motion="stopped (finished turning)")
        t["done"].set()

    def _run(self) -> None:
        dt = ROAM_CMD_REFRESH_SEC
        while not _SHUTTING_DOWN.is_set():
            time.sleep(dt)
            try:
                # Published under the lock, so a stop() can't slip in between
                # working out a command and sending it.
                with self._lock:
                    mode = self._mode
                    if mode == "idle":
                        continue
                    if mode == "forward":
                        cmd = self._tick_forward_locked(dt)
                    else:
                        cmd = self._tick_turn_locked(dt)
                    _nt_publish(*cmd)
            except Exception as e:
                print(f"[Motion error] {e}", file=sys.stderr, flush=True)
                with self._lock:
                    self._halt_locked(f"error: {e}")
                try:
                    _nt_publish(0.0, 0.0, 0.0)
                except Exception:
                    pass

    def _tick_forward_locked(self, dt: float) -> tuple[float, float, float]:
        import math
        now = time.monotonic()
        stop = None
        if self._pause_check():
            stop = "a conversation started"
        elif now > self._lease_until:
            stop = "no new forward decision in time"
        else:
            stop = _robot_drive_block()
        target = 0.0
        if stop is None:
            kind, d = _laser_state()
            target, why = _forward_speed_for(kind, d)
            if target <= 0.0:
                stop = why
        if stop is not None:
            self._halt_locked(stop)
            return 0.0, 0.0, 0.0
        # Speed up gently; slow down at once.
        self._speed = min(target, self._speed + ROAM_ACCEL_MPS2 * dt)
        self._odometer += self._speed * dt
        omega = 0.0
        if self._veer:
            # Hold the veer rate with the gyro: open-loop rotation while
            # driving comes out off by a varying amount. The correction is
            # clamped so a bad gyro rate can never reverse or run away.
            omega = self._veer
            g = _gyro()
            if g is not None and ROAM_VEER_RATE_GAIN:
                omega += ROAM_VEER_RATE_GAIN * (self._veer - g["rate"])
            lo, hi = sorted((0.0, 2.0 * self._veer))
            omega = max(lo, min(hi, omega))
            omega = max(-ROAM_MAX_ANGULAR_RPS, min(ROAM_MAX_ANGULAR_RPS, omega))
            _nav_record_turn(omega * dt)   # the gyro heading replaces this when it's reporting
        if now - self._last_log >= ROAM_MOTION_LOG_SEC:
            self._last_log = now
            veering = ""
            if self._veer:
                g = _gyro()
                rate = f", gyro {math.degrees(g['rate']):.0f}°/s" if g is not None else ""
                veering = (f", veering {'left' if self._veer > 0 else 'right'} "
                           f"{math.degrees(self._veer):.0f}°/s{rate}")
            print(f"[Motion: forward {self._speed:.2f} m/s{veering}, {why}, lease "
                  f"{self._lease_until - now:.1f} s]", flush=True)
        return self._speed, 0.0, omega

    def _tick_turn_locked(self, dt: float) -> tuple[float, float, float]:
        import math
        t = self._turn
        elapsed = time.monotonic() - t["t0"]
        way = t["dir"].split("_")[1]
        if t["abort"] is not None and t["abort"]():
            self._finish_turn_locked(f"Interrupted after {elapsed:.1f}s of '{t['dir']}' — stopped.")
            return 0.0, 0.0, 0.0
        block = _robot_drive_block()
        if block:
            self._finish_turn_locked(f"Stopped after {elapsed:.1f}s of '{t['dir']}': {block}.")
            return 0.0, 0.0, 0.0
        if elapsed > ROAM_TURN_TIMEOUT_SEC:
            self._finish_turn_locked(f"Stopped after {elapsed:.1f}s of '{t['dir']}': "
                                     "the turn didn't finish in time.")
            return 0.0, 0.0, 0.0
        g = _gyro() if t["target"] is not None else None
        if g is not None:
            # Closed loop: degrees still to go in the turn's direction
            # (negative once it has overshot).
            remaining = math.degrees(_wrap_rad(t["target"] - g["yaw"])) * t["sign"]
            if remaining <= ROAM_TURN_TOLERANCE_DEG:
                self._finish_turn_locked(f"Turned {way} {t['deg']} degrees.")
                return 0.0, 0.0, 0.0
            w = ROAM_MAX_ANGULAR_RPS
            if remaining < ROAM_TURN_SLOW_DEG:
                w = max(ROAM_TURN_MIN_RPS, ROAM_MAX_ANGULAR_RPS * remaining / ROAM_TURN_SLOW_DEG)
        else:
            # No gyro: timed, like the old open-loop turns.
            if elapsed >= math.radians(t["deg"]) / ROAM_MAX_ANGULAR_RPS:
                self._finish_turn_locked(f"Turned {way} {t['deg']} degrees.")
                return 0.0, 0.0, 0.0
            w = ROAM_MAX_ANGULAR_RPS
        t["integ"] += t["sign"] * w * dt
        return 0.0, 0.0, t["sign"] * w


_motion = _MotionController()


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
    """Return the front camera's device index (the first connected camera if
    none is calibrated as front), or None if none are connected. For callers
    that only need a single camera — see _find_camera_indices() for the full
    set."""
    indices = _camera_indices_for({"front"})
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

# The last image captured from each camera for an LLM — a navigation step,
# a side check, a chat drive check or view_camera — exactly as it was sent:
# device index -> (jpeg_bytes, time.time()). Shown on the debug page
# (start_debug_dashboard), so you can see what the AI was looking at.
_debug_captures: dict = {}
_debug_captures_lock = threading.Lock()


def _debug_note_capture(idx: int, jpeg: bytes) -> None:
    with _debug_captures_lock:
        _debug_captures[idx] = (jpeg, time.time())


# Newest frame from each streaming camera, kept current by the frame grabber
# thread (_start_frame_grabber): device index -> (frame, time.monotonic()).
# Lets a navigation snapshot use a frame that's already there instead of
# reading (and discarding) a couple of frames to get a fresh one — that took
# ~0.2 s of every decision. Only touched while holding _camera_lock.
_camera_latest: dict = {}
CAMERA_FRESH_SEC = 0.15   # a grabbed frame at most this old counts as current (15 fps = 0.067 s apart)
_frame_grabber_started = False
_frame_grabber_thread: Optional[threading.Thread] = None   # joined on exit (_shutdown_background_threads)


def _grabbable(idx: int) -> bool:
    """Whether the frame grabber may keep reading camera *idx*: it's open
    and streams alongside the others. Cameras that take turns are opened and
    closed for each capture (see CAMERA_SHARING), so they're left alone.
    Must be called while holding _camera_lock."""
    cap = _camera_captures.get(idx)
    return (cap is not None and not _SHUTTING_DOWN.is_set()
            and CAMERA_SHARING == "auto" and not _camera_all_take_turns
            and _camera_group(idx) not in _camera_exclusive_groups)


def _start_frame_grabber() -> None:
    """Start the thread that keeps _camera_latest current. It only reads
    cameras that are already open (the first snapshot opens them) and never
    opens, closes or re-negotiates one — failures are left to _grab_frame,
    which the snapshot falls back to whenever there's no fresh frame."""
    global _frame_grabber_started, _frame_grabber_thread
    if _frame_grabber_started:
        return
    _frame_grabber_started = True

    def _loop() -> None:
        while not _SHUTTING_DOWN.is_set():
            got_any = False
            with _camera_lock:
                indices = [i for i in list(_camera_captures) if _grabbable(i)]
            for idx in indices:
                # One read per camera per lock hold, so anything else that
                # needs the cameras waits at most one frame (~0.07 s).
                with _camera_lock:
                    if not _grabbable(idx):
                        continue
                    try:
                        ok, frame = _camera_captures[idx].read()
                    except Exception:
                        ok, frame = False, None
                    if ok and frame is not None:
                        _camera_latest[idx] = (frame, time.monotonic())
                        got_any = True
                # Python locks aren't fair: without a pause here this thread
                # could take the lock straight back and keep a snapshot waiting.
                time.sleep(0.01)
            if not got_any:
                time.sleep(0.05)

    _frame_grabber_thread = threading.Thread(target=_loop, daemon=True, name="frame-grabber")
    _frame_grabber_thread.start()


def _shutdown_background_threads(*threads: Optional[threading.Thread]) -> None:
    """Wind down the background threads before Python exits (see
    _SHUTTING_DOWN): wait for the frame grabber, the motion thread and any
    *threads* given (the explore thread) to finish the call they're in, then
    release the cameras. A thread Python abandons at exit while it's inside
    OpenCV or ntcore makes the process abort with "FATAL: exception not
    rethrown" instead of exiting cleanly."""
    _SHUTTING_DOWN.set()
    deadline = time.monotonic() + 5.0
    for t in (*threads, _frame_grabber_thread, _motion._thread):
        if t is not None and t.is_alive():
            t.join(timeout=max(0.1, deadline - time.monotonic()))
    if _camera_lock.acquire(timeout=max(0.1, deadline - time.monotonic())):
        try:
            for cap in _camera_captures.values():
                try:
                    cap.release()
                except Exception:
                    pass
            _camera_captures.clear()
            _camera_latest.clear()
        finally:
            _camera_lock.release()
    stuck = [t.name for t in (*threads, _frame_grabber_thread, _motion._thread)
             if t is not None and t.is_alive()]
    if stuck:
        print(f"[Exit: still running after 5 s: {', '.join(stuck)}]", flush=True)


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
    if _SHUTTING_DOWN.is_set():
        return None   # exiting — the cameras have been (or are being) released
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
    """Capture one JPEG frame from the front camera (see _find_camera_index).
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
    _debug_note_capture(device_idx, raw)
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
            latest = _camera_latest.get(idx)
            if (latest is not None and _grabbable(idx)
                    and time.monotonic() - latest[1] <= CAMERA_FRESH_SEC):
                # The frame grabber already has a current frame — no need to
                # read and discard frames to get one (see _camera_latest).
                frame = latest[0]
            else:
                # _grab_frame releases a camera that fails (so the next cycle
                # retries a fresh open) and makes its USB port take turns if it
                # failed because another camera there was hogging the bandwidth.
                got = _grab_frame(idx, warmup_frames)
                if got is None:
                    continue
                frame = got[0]
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            raw = buf.tobytes()
            _debug_note_capture(idx, raw)
            b64 = base64.b64encode(raw).decode()
            frames.append((idx, raw, b64))
    return frames


def _resolve_camera_index(camera: Optional[str]) -> tuple[Optional[int], Optional[str]]:
    """Resolve a user-facing camera selector — a direction label like
    'front'/'left' (only meaningful once calibrated), a raw device index as
    a string, or None/empty for the default (front) camera — to an
    actual connected device index.

    Returns (index, error_message): index is None and error_message is set
    if nothing matched, so the caller can hand that message straight back
    to the LLM/user instead of silently guessing.
    """
    indices = _find_camera_indices()
    if not indices:
        return None, "No cameras are connected."

    if not camera or not camera.strip():
        return _find_camera_index(), None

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
    _debug_note_capture(device_idx, buf.tobytes())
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
    # Set while the explore thread greets someone it stopped for, until
    # conversation mode is on. The main thread stops its wake-word listener
    # meanwhile: left running, it heard the greeting and then the person's
    # first sentence, and dropped it for not containing "hey sparky".
    greeting = threading.Event()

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
                greeting.set()
                try:
                    speak(f"Hello. I'm {personality_name}. Let's chat.",
                          out_dev, voice_name, rvc_model)
                    last_engaged = time.time()
                    conversation_mode = True
                finally:
                    greeting.clear()
                print("[Conversation mode ON — stopped for a person]", flush=True)
                _debug_set_status(state="talking")

    # Forward moves stop the moment a conversation starts (see _MotionController).
    _motion.set_pause_check(_talking)
    # Keeps the newest frame from each streaming camera ready, so navigation
    # snapshots don't wait for one (see _camera_latest).
    _start_frame_grabber()
    explorer = threading.Thread(target=_explore_loop, daemon=True)
    explorer.start()

    history: list[dict] = []
    responding        = True    # set False by "stop responding" until "continue responding"
    conversation_mode = False   # True from wake word / navigator stop until "conversation mode off"
    oldconversation_mode = False
    wake_announced = False      # "Say 'hey sparky'…" printed since the last conversation

    try:
        while True:
            # ── Listen for a prompt ───────────────────────────────────────
            # Conversation mode: listen freely, no wake word required.
            # Wake-word mode: always listening for "hey sparky".
            if conversation_mode:
                wake_announced = False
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
                # Polled every second, so only say "Say 'hey sparky'…" the
                # first time after each conversation — it used to fill half
                # the debug page.
                inline = wait_for_wake_word(in_dev, vad, whisper, timeout_sec = 1,
                                            abort_check=lambda: greeting.is_set() or conversation_mode,
                                            announce=not wake_announced)
                wake_announced = True
                # Start listening for the person the moment the greeting ends.
                while greeting.is_set():
                    time.sleep(0.02)
                if inline is None:
                    text = ""   # nothing heard this second — listen again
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
        _motion.stop("roam mode ended")
        try:
            _tool_drive_robot("stop")
        except Exception:
            pass
        # Let the explore, motion and frame-grabber threads finish what
        # they're doing and release the cameras, so exiting doesn't abort.
        _shutdown_background_threads(explorer)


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


_DRIVE_DIRECTION_NAMES = ("forward", "veer_left", "veer_right", "rotate_left", "rotate_right",
                          "stop", "wait_for_person", "turn")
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


def _recent_user_texts(history: list[dict], count: int) -> list[str]:
    """The last *count* things the person said, oldest first."""
    texts = [m["content"] for m in history
             if m.get("role") == "user" and isinstance(m.get("content"), str)]
    return texts[-count:]


# The pre-move check for drive commands from a conversation (see
# _drive_with_sensor_check). Its own short prompt rather than the chat
# personality: the answer is one move word, like the navigator's. It used to
# have to repeat the drive_robot call to approve it, and when the model
# answered in words instead ("I've started the 90 degree left turn") that
# counted as a refusal — and the chat model then told the person the turn
# was done when the robot hadn't moved.
_DRIVE_CHECK_SYSTEM_PROMPT = (
    "You are the safety check for a mobile robot on a swerve drive base. A person "
    "talking to the robot asked it to move, and the move it chose is about to run. "
    "You see its cameras, front laser and gyro right now. Approve the move unless "
    "the cameras show it would hit something or it clearly isn't what the person "
    "asked for. "
    "forward drives about one meter straight ahead; the laser stops it "
    f"automatically under {ROAM_LASER_STOP_M:.0f} m, so only refuse forward if the "
    "cameras show an obstacle the laser could miss (off to the side, low, thin). "
    "rotate_left_<degrees> / rotate_right_<degrees> turn in place without driving "
    "anywhere: something close ahead, like a wall, is NOT a reason to refuse a turn "
    "— turning away from it is usually exactly right. "
    "Answer with only one move word — no explanation, no punctuation: the move as "
    "asked to approve it, a different listed move if the asked one is unsafe and "
    "that one isn't, or stop to not move at all."
)

# The strip of floor a one-meter forward move may cover, as fractions of the
# front image's width and height, clockwise from the far left corner. The far
# edge is an estimate, set a little nearer than a wall that the laser read as
# out of range (over about 2 m), whose base showed at height 0.57. Redo it if
# the front camera is moved or tilted.
_FORWARD_PATH_OUTLINE = ((0.285, 0.62), (0.715, 0.62), (1.0, 1.0), (0.0, 1.0))

# The same check for a forward move, which only asks whether the floor right
# ahead is clear. That floor is outlined on the image (_outline_forward_path):
# described in words only, the model refused for anything visible straight
# ahead, like the person who asked standing two meters back. It isn't told
# what the person said, because the answer then depended on the phrasing, or
# given the laser reading, whose warnings made it refuse clear floor; the laser
# limit is enforced in code (_tool_drive_robot).
_FORWARD_CHECK_SYSTEM_PROMPT = (
    "You are the safety check for a mobile robot. It is about to drive about one "
    "meter straight ahead, and you see its front camera right now. Decide whether "
    "that one meter is clear. "
    "The red outline drawn on the image marks the strip of floor the robot may drive "
    "over. Answer forward if the floor inside the red outline is empty. Only what is "
    "inside the outline matters: walls, furniture or people beyond its far edge or "
    "beside it are further away than the robot will drive, and are NOT a reason to "
    "refuse. "
    "Answer stop if anything stands on, lies on or hangs over the floor inside the "
    "outline (furniture, a wheel, a person's feet, a box, a cable, any low or thin "
    "object the laser could miss), if there's a drop or stairs there, or if the image "
    "is too dark or blurred to tell. "
    f"The laser also stops the robot automatically under {ROAM_LASER_STOP_M:.0f} m, "
    "but only for what its narrow beam hits. "
    "Answer with only one word, forward or stop — no explanation, no punctuation."
)


def _outline_forward_path(images: list, front_idx: int) -> list:
    """The front camera's image parts (from _sensor_snapshot) with the floor
    ahead outlined in red. The outlined image is also what the debug page
    shows, since it's what the model saw."""
    import base64
    import cv2
    out = []
    for part in images:
        if part.get("type") == "image_url":
            raw = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            corners = np.array([[round(x * (w - 1)), round(y * (h - 1))]
                                for x, y in _FORWARD_PATH_OUTLINE], np.int32)
            cv2.polylines(img, [corners], True, (0, 0, 255), max(2, round(w / 213)))
            jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            _debug_note_capture(front_idx, jpeg)
            part = {"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"}}
        out.append(part)
    return out


def _drive_with_sensor_check(
    client: OpenAI, system_prompt: str, history: list[dict], args: dict,
) -> str:
    """Run a drive_robot call the chat LLM made — but only after a check that
    sees a fresh camera image, gyro and laser reading and can approve, change
    or stop the move. The chat LLM otherwise decides to drive from the
    conversation alone, without having looked; this makes every chat drive
    decision as informed as the navigator's. Costs one short extra LLM call
    per move (a one-word answer, see _DRIVE_CHECK_SYSTEM_PROMPT
    and _FORWARD_CHECK_SYSTEM_PROMPT), and nothing
    when the conversation doesn't involve driving. *system_prompt* is unused
    (the check has its own) and kept for the caller.

    Whatever the outcome, the result says plainly whether the robot moved, so
    the chat model can't report a move that didn't happen."""
    direction = args.get("direction", "stop")
    if direction == "stop":
        return _tool_drive_robot("stop")   # stopping never needs a look first
    if direction not in ("forward", "rotate_left", "rotate_right"):
        return _tool_drive_robot(direction, args.get("degrees"))   # unknown: let it explain
    block = _robot_drive_block()
    if block:
        return f"Didn't move: {block}."
    # Forward is judged on the front camera alone, like the navigator does:
    # shown the side views too, the check refused open floor because of things
    # beside the robot. Turns get every camera, and so does forward if no
    # camera is calibrated as the front one.
    front = [i for i in _camera_indices_for({"front"})
             if CAMERA_DIRECTIONS.get(i, "").strip().lower() == "front"][:1]
    forward = direction == "forward" and bool(front)
    snap = _sensor_snapshot(front if forward else None)
    if snap is None:
        return ("You did NOT move: no camera image is available, and the robot never "
                "drives without looking first.")
    images, sensors = snap

    degrees = args.get("degrees") if args.get("degrees") in _TURN_DEGREE_CHOICES else 90
    asked_word = direction if direction == "forward" else f"{direction}_{degrees}"
    # No swapping forward for a turn: the sides aren't in view.
    moves = ["forward", "stop"] if forward else (
             ["forward"]
             + [f"rotate_{side}_{d}" for side in ("left", "right") for d in _TURN_DEGREE_CHOICES]
             + ["stop"])
    # A few turns back, so "try that again" comes with what "that" was.
    said = _recent_user_texts(history, 3) or [""]
    earlier = ("Earlier the person said: " + "; ".join(f'"{t}"' for t in said[:-1]) + ". "
               if said[:-1] else "")
    if forward:
        images = _outline_forward_path(images, front[0])
        check_prompt = _FORWARD_CHECK_SYSTEM_PROMPT
        request = "The move about to run: forward.\n"
    else:
        check_prompt = _DRIVE_CHECK_SYSTEM_PROMPT
        request = (f"{earlier}The person just said: \"{said[-1]}\". The move about to run: "
                   f"{asked_word}.\n{sensors}\nAnswer {asked_word} to approve it. ")
    t0 = time.monotonic()
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": check_prompt},
                {"role": "user", "content": [
                    *images,
                    {"type": "text", "text": request + _nav_moves_prompt(moves)},
                ]},
            ],
            max_tokens=ROAM_NAV_MAX_TOKENS,
            temperature=0.0,
            timeout=ROAM_NAV_LLM_TIMEOUT,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as exc:
        return f"You did NOT move: the pre-move sensor check failed ({exc})."
    msg = resp.choices[0].message
    answer = re.sub(r"\s+", " ", _strip_think(msg.content or "")).strip()
    final = _nav_parse_move(msg)
    print(f"[Chat drive check: asked {asked_word}, check answered {answer[:40]!r} "
          f"in {time.monotonic() - t0:.2f} s]", flush=True)

    if final is None or final.get("direction") not in ("forward", "rotate_left", "rotate_right", "stop"):
        return ("You did NOT move: the pre-move sensor check gave no usable answer. "
                "Tell the person you didn't move; they can ask again.")
    if final["direction"] == "stop":
        return ("You did NOT move: after looking at the camera, gyro and laser, the "
                "pre-move check judged it unsafe. Tell the person you didn't move.")
    if final["direction"] != "forward" and final.get("degrees") not in _TURN_DEGREE_CHOICES:
        final["degrees"] = degrees if final["direction"] == direction else 90
    final.pop("observation", None)
    word = (final["direction"] if final["direction"] == "forward"
            else f"{final['direction']}_{final['degrees']}")
    if word not in moves:
        return (f"You did NOT move: the pre-move sensor check answered {word}, which "
                "wasn't one of the choices. Tell the person you didn't move.")
    changed = "" if word == asked_word else f" The check changed the move to {word}."
    result = _tool_drive_robot(final["direction"], final.get("degrees"))
    return f"Checked the camera, gyro and laser first.{changed} {result}"


def _spark_health() -> str:
    """CPU load and the hottest temperature sensor on this machine, for the
    timing log — slow LLM calls that line up with high load or heat point at
    the Spark rather than the code. Empty where they can't be read."""
    import glob
    import os
    parts = []
    try:
        load1 = os.getloadavg()[0]
        parts.append(f"CPU load {load1:.1f}/{os.cpu_count() or '?'}")
    except (OSError, AttributeError):
        pass
    temps = []
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(path) as f:
                temps.append(int(f.read().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    if temps:
        parts.append(f"hottest {max(temps):.0f}°C")
    return ", ".join(parts)


def _nav_llm_call(client: OpenAI, image_content: list, text: str, label: str = "nav"):
    """One navigator LLM call: the system prompt, then the captioned camera
    images plus *text*, answered with a single move word (see
    _NAV_MOVES_TEXT / _nav_parse_move). Returns the reply message.

    No tools are sent and the system prompt never changes, so the server can
    reuse the whole start of the request every time; the reply is capped at
    ROAM_NAV_MAX_TOKENS.

    Logs one "[LLM: …]" line per call — time, prompt and reply size, how much
    of the prompt the server reused from earlier calls, image size, and the
    Spark's load — to track down slow decisions."""
    t0 = time.monotonic()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": _EXPLORE_SYSTEM_PROMPT},
            {"role": "user", "content": [*image_content, {"type": "text", "text": text}]},
        ],
        max_tokens=ROAM_NAV_MAX_TOKENS,
        temperature=0.0,
        timeout=ROAM_NAV_LLM_TIMEOUT,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    elapsed = time.monotonic() - t0
    try:
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None)
        tokens = (f"prompt {u.prompt_tokens} tokens"
                  + (f" ({cached} reused)" if cached is not None else "")
                  + f", reply {u.completion_tokens}")
    except Exception:
        tokens = "no token counts"
    image_kb = sum(len(p.get("image_url", {}).get("url", "")) for p in image_content
                   if p.get("type") == "image_url") * 3 // 4 // 1024
    health = _spark_health()
    print(f"[LLM: {label} {elapsed:.2f} s — {tokens}, images {image_kb} KB"
          f"{', ' + health if health else ''}]", flush=True)
    return resp.choices[0].message


# A move word anywhere in the answer, once it's lower-cased and every run of
# other characters is turned into "_" — so "Forward.", "veer left" and
# "rotate right 30 degrees" all read correctly.
_NAV_MOVE_RE = re.compile(
    r"(?:^|_)(forward|veer_left|veer_right|wait_for_person|stop|turn"
    r"|rotate_(left|right)(?:_(\d+))?)(?=_|$)")


def _nav_parse_move(msg) -> Optional[dict]:
    """The navigator's answer as drive arguments — {"direction": ...} plus
    "degrees" for rotate_left_<n> / rotate_right_<n> — or None if it didn't
    name a move. Anything said besides the word comes back as "observation"
    (only happens if explanations are turned back on, or the model ignores
    the one-word rule). Falls back to a tool call or a call written out as
    text (_drive_calls), in case the model answers that way anyway."""
    raw = re.sub(r"\s+", " ", _strip_think(msg.content or "")).strip()
    norm = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    m = _NAV_MOVE_RE.search(norm)
    if m:
        args: dict = {"direction": f"rotate_{m.group(2)}" if m.group(2) else m.group(1)}
        if m.group(3):
            args["degrees"] = int(m.group(3))
        if norm != m.group(1):
            args["observation"] = raw
        return args
    calls = _drive_calls(msg)
    return calls[0] if calls else None


def _nav_front_moves() -> list[str]:
    """Stage 1 (front camera only): the move words allowed this step. With
    no turn in progress, the model can only say *that* it needs to turn — it
    hasn't seen the sides yet, so the side is chosen in stage 2
    (_nav_choose_turn). Mid-scan, only the committed turn direction is
    offered, and only one small step of it (see _nav_scan); once that's used,
    just forward or stop. In continuous mode veer_left / veer_right are
    offered wherever forward is — they move forward too, so they can't spin
    the robot in place. The list goes in the request text, not the system
    prompt, which has to stay the same every step (see _nav_llm_call)."""
    veer = ["veer_left", "veer_right"] if ROAM_CONTINUOUS else []
    if _nav_scan["dir"] is None:
        return ["forward", *veer, "turn", "stop", "wait_for_person"]
    if _nav_scan_exhausted():
        return ["forward", *veer, "stop", "wait_for_person"]
    small = [f"{_nav_scan['dir']}_{d}" for d in _TURN_DEGREE_CHOICES
             if d <= ROAM_SCAN_EXTRA_MAX_DEG]
    return ["forward", *veer, *small, "stop", "wait_for_person"]


def _nav_moves_prompt(moves: list[str]) -> str:
    return f"Answer with exactly one of: {', '.join(moves)}."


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
        "Then you'll move forward as soon as the way ahead is clear. "
        + _nav_moves_prompt([f"rotate_{side}_{d}" for side in ("left", "right")
                             for d in _TURN_DEGREE_CHOICES]),
        label="sides",
    )
    args = _nav_parse_move(msg)
    if not args or args.get("direction") not in ("rotate_left", "rotate_right"):
        print(f"[Explore side check: no usable turn choice ({(msg.content or '').strip()[:60]!r}) "
              "— staying put]", flush=True)
        return None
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
    chatbot's personality prompt — and the model answers with a single move
    word from the list in the request (_nav_front_moves, _nav_parse_move), so
    this cheap, frequent decision is never diluted by conversational context
    and takes as little time as possible. Each request also carries the
    navigation memory (see _nav_memory_text) — heading and the last few
    decisions — so the model doesn't repeat itself. If the answer names no
    move, the robot simply stays put for this cycle, which is the safe
    failure mode.

    Every decision gets a fresh camera image, gyro and laser reading via
    _sensor_snapshot(); without an image there's no decision this cycle.
    Only the first move word in an answer is carried out.
    """
    import math

    def _record(note: str, action: str, result: str) -> None:
        with _nav_lock:
            _nav_history.append({
                "t": time.time(), "pose": pose_before, "note": note,
                "action": action, "result": result,
            })

    # Rolling forward far enough ends a turn scan (continuous mode: forward
    # returns at once, so this is where the distance is checked).
    if (ROAM_CONTINUOUS and _nav_scan["dir"] is not None
            and _motion.odometer() - _nav_scan["odo"] >= ROAM_SCAN_END_M):
        _nav_reset_scan()

    # ── Stage 1: the front camera decides forward vs. turn ─────────────────
    t_capture = time.monotonic()
    snap = _sensor_snapshot(_camera_indices_for({"front"}))
    if snap is None:
        return False
    image_content, sensors = snap
    _nav_sync_heading()
    memory = _nav_memory_text()
    with _nav_lock:
        pose_before = dict(_nav_pose)
    motion_text = (f"{_motion.status_text()} You keep moving while you decide, so by the "
                   "time your decision takes effect you're about a second further along "
                   "than this image shows.\n\n") if ROAM_CONTINUOUS else ""
    try:
        msg = _nav_llm_call(
            client, image_content,
            f"{memory}\n\n{sensors}\n\n{motion_text}{_nav_scan_text()}\n\n"
            "This is your FRONT camera. " + _nav_moves_prompt(_nav_front_moves()),
            label="front",
        )
        note = "(no comment)"
        args = _nav_parse_move(msg)
        if not args:
            answer = re.sub(r"\s+", " ", _strip_think(msg.content or "")).strip()
            print(f"[Explore: no move word in the answer {answer[:80]!r} — staying put]",
                  flush=True)
            _record(note, "no move", "stayed put")
            return False
        if paused():
            # A conversation started while the LLM was deciding — drop
            # the stale decision; the person owns the robot now.
            print("[Explore: conversation started, discarding move]", flush=True)
            return False
        observation = re.sub(r"\s+", " ", str(args.pop("observation", "") or "")).strip()
        if observation:
            print(f"[Explore sees (front): {observation}]", flush=True)
            note = observation[:300]
        print(f"[Explore: drive_robot({args}) — decided {time.monotonic() - t_capture:.1f} s "
              "after the photo]", flush=True)
        direction = args.get("direction", "stop")
        degrees = args.get("degrees")

        # ── Stage 2: turning — the side cameras pick the direction ─────────
        overridden = ""
        mid_scan_turn = False
        if direction in ("turn", "rotate_left", "rotate_right") and _nav_scan_exhausted():
            # Out of turns for this scan (it wasn't offered, but the
            # model can still produce it): start over with a fresh look at
            # both sides rather than turning blind.
            print("[Explore: scan used up — checking both sides again]", flush=True)
            _nav_reset_scan()
        if direction in ("turn", "rotate_left", "rotate_right"):
            if _nav_scan["dir"] is not None:
                mid_scan_turn = True
                if degrees not in _TURN_DEGREE_CHOICES or degrees > ROAM_SCAN_EXTRA_MAX_DEG:
                    degrees = ROAM_SCAN_EXTRA_MAX_DEG
                # Mid-scan: keep the committed direction (only it is offered,
                # but the model can still answer something else).
                if direction not in ("turn", _nav_scan["dir"]):
                    overridden = (f" (you asked for {direction}, but you're scanning "
                                  f"{_nav_scan['dir']}, so it turned that way instead)")
                    print(f"[Explore: keeping scan direction — {direction} → {_nav_scan['dir']}]", flush=True)
                direction = _nav_scan["dir"]
            else:
                # Forward is blocked: stop now rather than rolling on the
                # last forward lease while the side cameras are checked.
                _motion.stop("forward is blocked — checking the sides")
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
        if not ROAM_CONTINUOUS:
            result = _tool_drive_robot("stop" if saw_person else direction,
                                       degrees, should_abort=paused)
        elif saw_person or direction == "stop":
            _motion.stop("waiting for a person" if saw_person else "the navigator chose stop")
            result = "Stopped."
        elif direction == "forward":
            # Returns at once — the robot keeps rolling while the next step
            # takes its photo and decides.
            result = _motion.forward()
        elif direction in ("veer_left", "veer_right"):
            result = _motion.forward(
                veer=ROAM_VEER_RPS if direction == "veer_left" else -ROAM_VEER_RPS)
        elif turning:
            result = _motion.turn(direction, degrees, should_abort=paused)
        else:
            result = _tool_drive_robot(direction, degrees, should_abort=paused)
        action = direction + (f" {degrees} deg" if degrees and turning else "")
        result += overridden

        # Update the scan: turning extends it, actually moving forward
        # (or stopping) ends it.
        if turning and result.startswith(("Turned", "Interrupted", "Stopped")):
            gyro_after = _gyro()
            if gyro_before is not None and gyro_after is not None:
                turned = abs(math.degrees(_wrap_rad(gyro_after["yaw"] - gyro_before["yaw"])))
            else:
                turned = degrees if degrees in _TURN_DEGREE_CHOICES else 90
                turned = turned if result.startswith("Turned") else 0.0
            _nav_scan["dir"] = direction
            _nav_scan["deg"] += turned
            _nav_scan["odo"] = _motion.odometer()
            if mid_scan_turn:
                _nav_scan["extra"] += 1
        elif not ROAM_CONTINUOUS and direction == "forward" and (
                result.startswith("Moved")
                or (result.startswith("Stopped early") and "after 0.0s" not in result)):
            _nav_reset_scan()
        elif saw_person or direction == "stop":
            _nav_reset_scan()
        _record(note, action, result)
        # Only an explicit "a person is here" starts a conversation —
        # a plain stop (obstacle, unclear view) just stays put this step.
        if saw_person:
            return True
    except Exception as exc:
        print(f"[_roam_navigate_step error] {exc}", file=sys.stderr)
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

    def _captures_html() -> str:
        """The last image the AI got from each camera (see _debug_captures),
        left to right as the robot sees the world, each captioned with its
        direction and how long ago it was taken."""
        with _debug_captures_lock:
            taken = {idx: t for idx, (_, t) in _debug_captures.items()}
        if not taken:
            return "<div id=cams><i>No camera captures yet.</i></div>"

        def _order(idx: int) -> float:
            angle = CAMERA_ANGLES_DEG.get((CAMERA_DIRECTIONS.get(idx) or "").strip().lower())
            return -angle if angle is not None else 1e9

        now = time.time()
        figs = []
        for idx in sorted(taken, key=_order):
            age = now - taken[idx]
            ago = f"{age:.0f} s ago" if age < 120 else f"{age / 60:.0f} min ago"
            stale = " class=stale" if age > 10 else ""
            # The capture time in the URL lets the browser keep using its
            # cached copy until this camera takes a new picture.
            figs.append(
                f"<figure{stale}><img src='/camera/{idx}.jpg?t={int(taken[idx] * 1000)}' "
                f"width=320 height=240 alt='camera {idx}'>"
                f"<figcaption>{_esc(_camera_label(idx))} — {ago}</figcaption></figure>"
            )
        return "<div id=cams>" + "".join(figs) + "</div>"

    class _Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, payload: bytes, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            m = re.fullmatch(r"/camera/(\d+)\.jpg", path)
            if m:
                with _debug_captures_lock:
                    got = _debug_captures.get(int(m.group(1)))
                if got is None:
                    self._send(404, "text/plain", b"no capture from that camera yet")
                else:
                    self._send(200, "image/jpeg", got[0], cache="max-age=3600")
                return
            if path not in ("/", "/index.html"):
                self._send(404, "text/plain", b"not found")
                return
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
                "#cams{display:flex;flex-wrap:wrap;gap:.8em;margin-bottom:1em}"
                "figure{margin:0;background:#222;padding:.4em;border-radius:6px}"
                "figure img{display:block;width:320px;height:240px;object-fit:contain;background:#000}"
                "figcaption{color:#7fd7ff;padding-top:.3em}"
                "figure.stale{opacity:.55}"
                "</style></head><body>"
                "<h2>Sparky Debug Dashboard</h2>"
                f"<div id=status>{status_html or 'starting…'}</div>"
                f"{_captures_html()}"
                f"<pre>{log_html}</pre>"
                "</body></html>"
            )
            self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))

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
def _set_speaker_volume() -> None:
    """Set the speaker volume with SPEAKER_VOLUME_CMD, as was done by hand
    before every run. Never fatal: if amixer or the speaker is missing, say
    so and carry on at whatever volume it's at."""
    import shutil
    import subprocess
    if not SPEAKER_VOLUME_CMD:
        return
    shown = " ".join(SPEAKER_VOLUME_CMD)
    if shutil.which(SPEAKER_VOLUME_CMD[0]) is None:
        print(f"Volume → not set: {SPEAKER_VOLUME_CMD[0]} isn't installed ({shown})")
        return
    try:
        r = subprocess.run(SPEAKER_VOLUME_CMD, capture_output=True, text=True, timeout=5)
    except Exception as e:
        print(f"Volume → not set: {e} ({shown})")
        return
    if r.returncode == 0:
        print(f"Volume → {shown}")
    else:
        why = (r.stderr or r.stdout).strip().splitlines()
        print(f"Volume → not set: {why[0] if why else f'exit code {r.returncode}'} ({shown})")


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
    _set_speaker_volume()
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
