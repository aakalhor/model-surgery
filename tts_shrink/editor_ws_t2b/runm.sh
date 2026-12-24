#!/bin/bash
# usage: runm.sh name1 name2 ...   runs measure.py on runs/<name>.json one at a time, logs to runs/<name>.log
for n in "$@"; do
  python tools/measure.py runs/$n.json > runs/$n.log 2>&1
  echo "$n: $(grep -E '^CER' runs/$n.log || tail -3 runs/$n.log)"
done
