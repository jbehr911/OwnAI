#!/bin/bash
# OwnAI control: one window, one command for everything.
# Everything long runs in the background with a log, so closing the window
# never kills it. Type "ownai" with no arguments for help.

P=/home/behrj/projects/ownai
LOGS=$P/logs
ADAPTERS=$P/adapters
SERVER_PID=$LOGS/server.pid
JOB_PID=$LOGS/job.pid
JOB_NAME=$LOGS/job.name
mkdir -p "$LOGS"

server_up() { curl -s localhost:8000/v1/models >/dev/null 2>&1; }
job_running() { [ -f "$JOB_PID" ] && kill -0 "$(cat "$JOB_PID")" 2>/dev/null; }

served_models() {
  curl -s localhost:8000/v1/models | python3 -c \
    "import sys,json; print(', '.join(m['id'] for m in json.load(sys.stdin)['data']))" 2>/dev/null
}

start_server() {
  if server_up; then echo "Server is already running: $(served_models)"; return 0; fi
  local lora=""
  for d in "$ADAPTERS"/*/; do
    [ -f "$d/adapter_config.json" ] && lora="$lora $(basename "$d")=${d%/}"
  done
  local args="--max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs 8"
  args="$args --limit-mm-per-prompt '{\"image\":0,\"video\":0}' --enable-lora --max-lora-rank 32"
  args="$args --port 8000 --reasoning-parser qwen3"
  [ -n "$lora" ] && args="$args --lora-modules$lora"
  echo "Starting the model server (log: logs/server.log)..."
  nohup bash -c "source ~/envs/vllm/bin/activate; exec vllm serve Qwen/Qwen3.5-4B $args" \
    > "$LOGS/server.log" 2>&1 &
  echo $! > "$SERVER_PID"
  for i in $(seq 1 120); do
    if server_up; then echo; echo "Server ready. Models: $(served_models)"; return 0; fi
    if ! kill -0 "$(cat "$SERVER_PID")" 2>/dev/null; then
      echo; echo "The server stopped while starting. Last lines of its log:"
      tail -20 "$LOGS/server.log"; return 1
    fi
    printf "."; sleep 5
  done
  echo; echo "Still not ready after 10 minutes. Check: ownai log server"; return 1
}

stop_server() {
  if ! server_up && ! pgrep -f "vllm serve" >/dev/null; then echo "Server is not running."; return 0; fi
  echo "Stopping the model server..."
  [ -f "$SERVER_PID" ] && kill -INT "$(cat "$SERVER_PID")" 2>/dev/null
  for i in $(seq 1 30); do pgrep -f "vllm serve" >/dev/null || break; sleep 1; done
  pkill -9 -f "vllm serve" 2>/dev/null || true
  rm -f "$SERVER_PID"
  echo "Stopped. GPU memory is free."
}

# run_job NAME ENV_ACTIVATE COMMAND: background job with a log, then follow the log.
run_job() {
  local name=$1 env=$2 cmd=$3
  if job_running; then
    echo "A job is already running: $(cat "$JOB_NAME"). Use 'ownai watch' or 'ownai cancel'."; return 1
  fi
  local log="$LOGS/$name.log"
  nohup bash -c "export PYTHONUNBUFFERED=1; cd $P && source $env && $cmd" > "$log" 2>&1 &
  echo $! > "$JOB_PID"; echo "$name" > "$JOB_NAME"
  echo "Started '$name' in the background (log: logs/$name.log)."
  echo "Showing its output. Ctrl+C stops WATCHING, not the job."
  echo "--------------------------------------------------------------"
  tail -n +1 -f --pid="$(cat "$JOB_PID")" "$log"
  echo "--------------------------------------------------------------"
  echo "'$name' finished."
}

need_server() { server_up || { echo "The server isn't running. Run: ownai start"; exit 1; }; }

case "$1" in
  start) start_server ;;
  stop) stop_server ;;
  restart) stop_server; start_server ;;

  app)  # ownai app / ownai app stop: the web app on http://localhost:7860
    if [ "$2" = "stop" ]; then
      pkill -f "python -u app.py" && echo "App stopped." || echo "App wasn't running."; exit 0
    fi
    if curl -s localhost:7860/api/status >/dev/null 2>&1; then echo "App is already running: http://localhost:7860"; exit 0; fi
    nohup bash -c "cd $P && source .venv/bin/activate && exec python -u app.py" > "$LOGS/app.log" 2>&1 &
    for i in $(seq 1 20); do
      curl -s localhost:7860/api/status >/dev/null 2>&1 && { echo "App running: open http://localhost:7860"; exit 0; }
      sleep 1
    done
    echo "The app didn't start. Last lines of logs/app.log:"; tail -15 "$LOGS/app.log"; exit 1 ;;

  status)
    if server_up; then echo "Server:   running ($(served_models))"; else echo "Server:   stopped"; fi
    if job_running; then
      echo "Job:      $(cat "$JOB_NAME") (running)"
      echo "          last line: $(tail -1 "$LOGS/$(cat "$JOB_NAME").log")"
    elif [ -f "$JOB_NAME" ]; then
      echo "Job:      none running (last was: $(cat "$JOB_NAME"))"
    else
      echo "Job:      none"
    fi
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total \
      --format=csv,noheader | awk -F', ' '{print "GPU:      " $1 " busy, " $2 " of " $3 " used"}'
    echo "Adapters: $(ls "$ADAPTERS" 2>/dev/null | tr '\n' ' ')"
    ;;

  data) need_server; run_job data "$P/.venv/bin/activate" "python make_feel_data.py" ;;

  chatdata)  # ownai chatdata [N]: chat-format training data (default 400 questions)
    need_server; run_job chatdata "$P/.venv/bin/activate" "python make_chat_data.py ${2:-400}" ;;

  pipeline)  # ownai pipeline N NAME LR DATA...: chat data -> train -> serve -> test, unattended
    [ -z "$5" ] && { echo "Usage: ownai pipeline N NAME LR DATA...  (e.g. ownai pipeline 1200 feel_v4 5e-5 feel chat)"; exit 1; }
    run_job pipeline "$P/.venv/bin/activate" "bash $HOME/ownai.sh _pipeline $2 $3 $4 ${*:5}" ;;

  _pipeline)  # the steps behind "ownai pipeline" (runs inside the background job)
    set -e
    n=$2; name=$3; lr=$4; shift 4; data="$*"
    echo "== Step 1/4: build chat data from $n questions =="
    server_up || start_server
    (cd "$P" && source .venv/bin/activate && python make_chat_data.py "$n")
    echo "== Step 2/4: train $name (lr $lr, data: $data) =="
    stop_server
    (cd "$P" && source "$HOME/envs/train/bin/activate" && UNSLOTH_LORA_BASE_INT8=0 python train_feel.py --name "$name" --lr "$lr" --data $data)
    echo "== Step 3/4: start the server with $name =="
    start_server
    echo "== Step 4/4: test $name =="
    (cd "$P" && source .venv/bin/activate && python evaluate_chat.py --label "$name" --model "$name" && python evaluate_feel.py --label "$name" --model "$name")
    echo "== Pipeline finished =="
    ;;

  eval)  # ownai eval LABEL [MODEL]
    need_server
    [ -z "$2" ] && { echo "Usage: ownai eval LABEL [adapter-name]"; exit 1; }
    model=${3:+--model $3}
    run_job "eval_$2" "$P/.venv/bin/activate" "python evaluate_feel.py --label $2 $model" ;;

  compare)  # ownai compare ADAPTER: base model, then the adapter, same tests
    need_server
    [ -z "$2" ] && { echo "Usage: ownai compare ADAPTER (e.g. feel_v1)"; exit 1; }
    run_job "compare_$2" "$P/.venv/bin/activate" \
      "python evaluate_feel.py --label base && python evaluate_feel.py --label $2 --model $2" ;;

  train)  # ownai train NAME [extra args for train_feel.py]
    [ -z "$2" ] && { echo "Usage: ownai train NAME (e.g. feel_v2)"; exit 1; }
    name=$2; shift 2
    stop_server
    run_job "train_$name" "$HOME/envs/train/bin/activate" \
      "UNSLOTH_LORA_BASE_INT8=0 python train_feel.py --name $name $*"
    echo "Run 'ownai start' to serve it (the server picks up every adapter in adapters/)." ;;

  run)  # ownai run "any command", in the project env
    [ -z "$2" ] && { echo "Usage: ownai run \"python something.py\""; exit 1; }
    run_job run "$P/.venv/bin/activate" "$2" ;;

  watch)
    [ -f "$JOB_NAME" ] || { echo "No job has run yet."; exit 0; }
    log="$LOGS/$(cat "$JOB_NAME").log"
    if job_running; then tail -n 40 -f --pid="$(cat "$JOB_PID")" "$log"; else tail -n 40 "$log"; fi ;;

  cancel)
    if job_running; then kill "$(cat "$JOB_PID")"; pkill -P "$(cat "$JOB_PID")" 2>/dev/null
      echo "Cancelled $(cat "$JOB_NAME")."; else echo "No job running."; fi ;;

  log)
    case "$2" in
      server) tail -n 40 "$LOGS/server.log" ;;
      "") ls -t "$LOGS"/*.log 2>/dev/null | head -10 ;;
      *) tail -n 60 "$LOGS/$2.log" ;;
    esac ;;

  *)
    cat <<'EOF'
ownai: one command for the whole project.

  ownai app [stop]        start (or stop) the web app: http://localhost:7860
  ownai status            what's running, GPU use, adapters
  ownai start / stop      start or stop the model server (serves every adapter)
  ownai restart           stop, then start

  ownai data              build quiz-format training data   (server must be on)
  ownai chatdata [N]      build chat-format training data   (server must be on)
  ownai pipeline N NAME LR DATA...   chat data -> train -> serve -> test, unattended
  ownai train NAME        train an adapter, e.g. feel_v2 (stops the server)
  ownai eval LABEL [AD]   run the test, e.g. ownai eval base / ownai eval x feel_v1
  ownai compare AD        test the base model, then adapter AD

  ownai watch             show the running job's output (Ctrl+C only stops watching)
  ownai cancel            stop the running job
  ownai log [NAME]        list logs, or show one (e.g. ownai log server)
  ownai run "CMD"         run any command in the project env, in the background
EOF
    ;;
esac
