#!/bin/bash
# wait.sh <name> : wait up to ~170 s for logs/<name>.log to finish, then print all results so far
cd "$(dirname "$0")"
for i in $(seq 1 34); do grep -q -E "^CER|Traceback" logs/$1.log 2>/dev/null && break; sleep 5; done
for f in logs/*.log; do r=$(grep -h -E "^CER" $f | cut -c1-110); t=$(grep -c Traceback $f); echo "$(basename $f .log): $r $([ $t -gt 0 ] && echo CRASH)"; done
