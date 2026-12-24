#!/bin/bash
# run.sh <name>...  : measure exp/<name>.json one after another, keep the full log, print the useful lines
cd "$(dirname "$0")"
for n in "$@"; do
  echo "##### $n"
  python tools/measure.py exp/$n.json > logs/$n.log 2>&1
  grep -v -E "^\[transformers\]|Loading weights" logs/$n.log
done
