#!/bin/bash
cd ~/workspace/sparky
if [ ! -f .venv/bin/activate ]; then
    echo "No Python environment here yet — this Spark hasn't been set up." >&2
    echo "Run:  bash setup.sh   (or ./deploy.sh --setup from your laptop)" >&2
    exit 1
fi
source .venv/bin/activate
#export PYTHONWARNINGS=ignore
python chatbot_roam.py
