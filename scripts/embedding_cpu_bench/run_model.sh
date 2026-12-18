#!/bin/bash
# usage: run_model.sh <model> <slug>; HF cache kept until the caller deletes it
B=${BENCH_DIR:?set BENCH_DIR}
export HF_HOME=$B/hf PYTHONPATH=${SPLINTER_SRC:?set SPLINTER_SRC to core/src}
M=$1; S=$2; cd $B; mkdir -p out
for th in 2 4; do
  .venv/bin/python worker.py --model $M --threads $th --tag ${S}_t$th --spawn-ts $(date +%s.%N) 2>&1 | grep -E "^RESULT|Error|Traceback" >> out/$S.jsonl
done
for i in 1 2 3; do for th in 2 4; do
  .venv/bin/python worker.py --model $M --threads $th --cold-only --tag ${S}_cold$th --spawn-ts $(date +%s.%N) 2>&1 | grep -E "^RESULT|Error" >> out/${S}_cold.jsonl
done; done
du -sk $HF_HOME | cut -f1 > out/${S}_cachekb.txt
echo finished >> out/$S.log
