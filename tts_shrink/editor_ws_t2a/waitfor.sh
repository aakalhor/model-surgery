#!/bin/sh
# usage: sh waitfor.sh <pattern>   waits up to ~165 s for pattern in logs/summary.txt, then prints new result lines
n=0; until grep -q "$1" logs/summary.txt || [ $n -ge 11 ]; do sleep 15; n=$((n+1)); done
grep -E "CER|DISK|QUEUE" logs/summary.txt | tail -n ${2:-6} | sed -E 's/clips stopped at the length cap/cap/; s/speaker similarity/sim/'
