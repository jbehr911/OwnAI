# OwnAI: rebuild guide

Everything needed to set the project up again on a fresh Windows install.
These scripts are clean copies (written in Claude's workspace, not taken from the old PC).

## What's in this backup

| File | What it does |
| --- | --- |
| ownai.sh | One command for everything. Copy to `~/ownai.sh`, then `echo "alias ownai='bash ~/ownai.sh'" >> ~/.bashrc` |
| start-model.sh | Starts vLLM by hand (ownai.sh does this for you) |
| app.py, web/index.html | The web workbench: `ownai app`, then http://localhost:7860 |
| awake.py | Research: SearXNG search, page reading, researched answer, start/end pairs |
| chat.py | Chat in the terminal; also the state measurement the app and data use |
| calibrate.py | Calibration questions (TruthfulQA + ARC) and confidence signals |
| make_feel_data.py | Quiz-format milestone 1 training data |
| make_chat_data.py | Chat-format training data (TriviaQA, its own 3 candidates) |
| train_feel.py | Trains a LoRA adapter (Unsloth, bf16) |
| evaluate_feel.py | Quiz-format tests: tag test, link test, laziness, plain accuracy |
| evaluate_chat.py | Chat-format tests |
| sleep_beliefs.py, sleep_score.py | Milestone 2 groundwork (claim-level beliefs; word-level scoring kept for reference) |
| overnight.sh | Old one-off overnight runner (superseded by `ownai pipeline`) |

Not in this backup (they lived only on the PC, and can all be regenerated):
`memory/` (training data, pairs, eval results, state caches), `adapters/` (feel_v1–v3),
`logs/`, the Python environments, and the model weights (re-downloaded automatically).

## Hardware notes

- RTX 5060 Ti 16 GB (Blackwell: needs CUDA 12.8+ builds of everything), 48 GB RAM.
- WSL was installed on the D: drive (Lexar NM790, "AI") at D:\WSL\Ubuntu.
- `C:\Users\<you>\.wslconfig`:
  ```
  [wsl2]
  memory=36GB
  ```

## Rebuild steps

1. **WSL + Ubuntu 24.04.** In an admin PowerShell: `wsl --install -d Ubuntu-24.04`.
   To keep it on D:, export/import it there (`wsl --export` / `wsl --import`).
   Then `nvidia-smi` inside Ubuntu should show the GPU.
2. **Tools.** `sudo apt update && sudo apt install -y docker.io curl git build-essential python3.12-venv`
   and install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. **Model cache location.** Add to `~/.bashrc`: `export HF_HOME=~/models/hf`
4. **vLLM environment.**
   ```
   uv venv ~/envs/vllm --python 3.12 && source ~/envs/vllm/bin/activate
   uv pip install vllm --torch-backend=auto
   deactivate
   ```
5. **Project environment.**
   ```
   mkdir -p ~/projects/ownai && cd ~/projects/ownai
   (copy this backup's files here; web/index.html into web/)
   uv venv .venv --python 3.12 && source .venv/bin/activate
   uv pip install torch --torch-backend=auto
   uv pip install httpx trafilatura datasets fastapi uvicorn numpy sentence-transformers
   ```
6. **Training environment.**
   ```
   uv venv ~/envs/train --python 3.12 && source ~/envs/train/bin/activate
   uv pip install unsloth --torch-backend=auto
   ```
7. **SearXNG (search for research).** Runs in Docker on port 8888 with JSON output enabled:
   ```
   mkdir -p ~/searxng
   sudo docker run -d --name searxng --restart unless-stopped -p 8888:8080 \
     -v ~/searxng:/etc/searxng searxng/searxng
   ```
   Then edit `~/searxng/settings.yml`: under `search:` → `formats:` add `- json`, and
   `sudo docker restart searxng`. Test: `curl "localhost:8888/search?q=test&format=json"`.
8. **Control script.** `cp ownai.sh ~/ && echo "alias ownai='bash ~/ownai.sh'" >> ~/.bashrc && source ~/.bashrc`

## Getting back to where we were

```
ownai start                       # first start downloads Qwen3.5-4B
ownai app                         # http://localhost:7860
```
Then regenerate data and adapters (all from the app's Train & test tab, or by command):
```
ownai data                        # quiz-format data (~1 h)
ownai train feel_v2 --lr 5e-5     # quiz-only adapter, the milestone 1 result
ownai pipeline 1200 feel_v4 5e-5 feel chat   # chat data + train + test (~2 h)
```
Test the base model too, so the Results tab has its reference column:
`ownai start`, then `ownai run "python evaluate_chat.py --label base && python evaluate_feel.py --label base"`.

## Where the project stood (Dec 18, 2026)

- Milestone 1 works: after training, behavior follows the `<state>` block
  (tag sensitivity +33–37% vs about 0% for the base model).
- feel_v2 (quiz data, lr 5e-5): best balance; carries over to chat format (+37%).
- feel_v3 (quiz + 273 chat examples): rarely bluffs, but over-researches in chat
  (45% wasted research), partly from too few confident-and-right chat examples.
- Next: feel_v4 with 1,200 chat questions (`ownai pipeline 1200 feel_v4 5e-5 feel chat`).
- Full roadmap: the "OwnAI: roadmap and design" doc in Claude.
