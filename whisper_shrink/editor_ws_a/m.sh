#!/bin/sh
# usage: sh m.sh NAME 'SPEC_JSON'   -> builds exp/NAME.json, measures it, logs to exp/NAME.log, appends to exp/results.tsv
cd "$(dirname "$0")"
python build.py "$1" "$2" | tee exp/$1.build || exit 1
python tools/measure.py exp/$1.json > exp/$1.log 2>&1
grep -v -E "^\s*(ref|hyp):|^- cer" exp/$1.log | head -20
echo "$1	$(grep -i -m1 cer exp/$1.log | tr '\n' ' ')	$(cat exp/$1.build)" >> exp/results.tsv
