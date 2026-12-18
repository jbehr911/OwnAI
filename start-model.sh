#!/bin/bash
source ~/envs/vllm/bin/activate
vllm serve Qwen/Qwen3.5-4B --max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs 8 --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --max-lora-rank 32 --port 8000 --reasoning-parser qwen3
