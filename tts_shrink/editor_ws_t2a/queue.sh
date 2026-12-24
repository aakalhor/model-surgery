#!/bin/sh
# usage: sh queue.sh name1:file1 name2:file2 ...   runs measure calls one at a time, appends to logs/summary.txt
for item in "$@"; do
  name=${item%%:*}; file=${item#*:}
  out=$(sh run_measure.sh $name $file)
  echo "$name | $(echo "$out" | head -1)" >> logs/summary.txt
  echo "   $(echo "$out" | tail -1)" >> logs/summary.txt
done
echo QUEUE_DONE >> logs/summary.txt
