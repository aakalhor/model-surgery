#!/bin/bash
# ev.sh name "k=v,..."
cd "C:/Users/amirali/Desktop/iazz/tts/editor_ws_s1_b"
PYTHONIOENCODING=utf-8 python evalset.py scratch/ev_$1.wav "$2" 2>&1 | grep -v -e Warning -e WeightNorm -e super | cut -c1-200
PYTHONIOENCODING=utf-8 python tools/asr_check.py scratch/ev_$1.wav "$(cat scratch/ev_$1.wav.txt)" 2>&1 | tail -2
