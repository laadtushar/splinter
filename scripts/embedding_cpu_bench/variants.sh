#!/bin/bash
# usage: variants.sh <model> <slug>   (bf16 and torch dynamic int8, 2 threads)
B=${BENCH_DIR:?set BENCH_DIR}; export HF_HOME=$B/hf PYTHONPATH=${SPLINTER_SRC:?set SPLINTER_SRC to core/src}; cd $B
M=$1; S=$2
.venv/bin/python worker.py --model $M --threads 2 --model-kwargs '{"dtype":"bfloat16"}' --tag ${S}_bf16_t2 --spawn-ts $(date +%s.%N) 2>&1 | grep -E "^RESULT|Error|Traceback" >> out/${S}_variants.jsonl

echo vdone >> out/${S}.log
