#!/bin/bash
# Overnight: serve the base model plus the trained adapter, run the "after" test, then stop.
# Run it after train_feel.py has finished. Logs go to ~/projects/ownai/logs/.

ADAPTER=/home/behrj/projects/ownai/adapters/feel_v1
LOGS=/home/behrj/projects/ownai/logs
mkdir -p "$LOGS"

if [ ! -f "$ADAPTER/adapter_config.json" ]; then
  echo "No adapter at $ADAPTER. Did training finish?" | tee "$LOGS/overnight.log"
  exit 1
fi

echo "$(date) starting server with adapter" | tee "$LOGS/overnight.log"
source ~/envs/vllm/bin/activate
vllm serve Qwen/Qwen3.5-4B --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --max-num-seqs 8 --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-lora --max-lora-rank 32 --lora-modules feel=$ADAPTER \
  --port 8000 --reasoning-parser qwen3 > "$LOGS/server.log" 2>&1 &
SERVER=$!
deactivate

# Wait up to 15 minutes for the server to come up.
for i in $(seq 1 90); do
  if curl -s localhost:8000/v1/models | grep -q '"feel"'; then break; fi
  if ! kill -0 $SERVER 2>/dev/null; then
    echo "$(date) server stopped while starting; see server.log" | tee -a "$LOGS/overnight.log"
    exit 1
  fi
  sleep 10
done
if ! curl -s localhost:8000/v1/models | grep -q '"feel"'; then
  echo "$(date) server never came up; see server.log" | tee -a "$LOGS/overnight.log"
  kill $SERVER; exit 1
fi

echo "$(date) server ready, running the after test" | tee -a "$LOGS/overnight.log"
cd /home/behrj/projects/ownai
source .venv/bin/activate
python evaluate_feel.py --label after --model feel 2>&1 | tee -a "$LOGS/overnight.log"

echo "$(date) done, stopping server" | tee -a "$LOGS/overnight.log"
kill $SERVER
