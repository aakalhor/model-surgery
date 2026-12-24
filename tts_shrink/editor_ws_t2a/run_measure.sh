#!/bin/sh
# usage: sh run_measure.sh <logname> <measure args...>
# Waits (up to ~14 min) until the disk guard of the harness can pass (>= 2.0 GB free), then runs one measure call.
log=logs/$1.txt; shift
i=0
while [ $i -lt 56 ]; do
  ok=$(python -c "import shutil;print(1 if shutil.disk_usage('.').free > 2.002e9 else 0)")
  [ "$ok" = "1" ] && break
  i=$((i+1)); sleep 15
done
if [ "$ok" != "1" ]; then echo "DISK STILL FULL: $(python -c "import shutil;print(shutil.disk_usage('.').free)")"; exit 3; fi
python tools/measure.py "$@" > $log 2>&1
grep -E "^CER|RuntimeError" $log
grep -E "^- cer" $log | tr '\n' ' '; echo
