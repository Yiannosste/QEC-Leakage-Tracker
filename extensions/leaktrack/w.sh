#!/bin/bash
# w.sh seconds pattern: wait until no python process matches, or the time is over
for i in $(seq 1 $(($1/5))); do pgrep -f "python .*$2" > /dev/null || exit 0; sleep 5; done
