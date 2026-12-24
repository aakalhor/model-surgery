#!/bin/bash
# waitn.sh file nlines [maxsec]: wait until file has at least nlines lines
end=$(( $(date +%s) + ${3:-170} ))
while [ $(wc -l < "$1" 2>/dev/null || echo 0) -lt $2 ] && [ $(date +%s) -lt $end ]; do sleep 5; done
cat "$1"; date
