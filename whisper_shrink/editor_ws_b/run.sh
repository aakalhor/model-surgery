#!/bin/bash
# usage: ./run.sh exp/eNN.json  -> runs one measure call, logs to exp/eNN.log, prints the CER line
f=$1
PYTHONIOENCODING=utf-8 python tools/measure.py $f > ${f%.json}.log 2>&1
grep -a -E "CER|Error|error" ${f%.json}.log | head -5
