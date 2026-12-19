# Agent Workspace Rules

<RULE>
When modifying code, always append a human-but-precise explanation of the change to `explanations.md` in the format: 'we encountered this issue: fixed like that' or 'we needed to fix that: so did that'
</RULE>

<RULE>
Do not make unsolicited changes or execute proactive code adjustments without the user's explicit permission.
</RULE>

<RULE>
Before each conversation or task, always read `.agents/notes.md` to recall past user decisions, experimental setups, hyperparameter preferences, and project context. Keep `.agents/notes.md` updated with key decisions.
</RULE>

## Remote Experiment Management (IUST GPU & Kaggle)

<RULE>
When picking up, checking, or dispatching remote experiments, always read `docs/experiment_progress.md` first and update it after every status check, download, or new wave push.
</RULE>

### IUST University JupyterLab A100 MIG Operations (Primary Compute)
- **Endpoint & Auth**: `https://colab.iust.ac.ir/user/m_yavari84` (JupyterLab REST + WebSocket API). API token is stored at `~/.iust_gpu/token` (`chmod 600`; send via `Authorization: token <TOKEN>` header, `origin="https://colab.iust.ac.ir"` on WebSockets). Internal university TLS cert requires `ssl._create_unverified_context()` / `sslopt={"cert_reqs": ssl.CERT_NONE}`.
- **NAC Captive Portal & 424 Respawn**: If a request returns HTML containing `nac.iust.ac.ir:1003/fgtauth`, ask the user to log into the IUST NAC portal in their browser first. If `/api/kernels` returns `HTTP 424 Failed Dependency`, respawn the server via `POST https://colab.iust.ac.ir/hub/api/users/m_yavari84/server` (`data=b"{}"`).
- **Hardware & Quotas**: Single `NVIDIA A100-SXM4-80GB` partitioned into 7× `MIG 1g.10gb` slices (`9.7 GB` VRAM max per CUDA process), 80 CPU cores, 503 GB RAM, **90.0 GB disk quota**, and tracked compute credit visible at `/user/m_yavari84/portal/`. Always inspect `nvidia-smi` before launching to pick MIG slices with enough free VRAM (`≥5 GB` for Dual-LoRA `K≤100`, `≥3.5 GB` for ARL / `res_only`). Use at most 3 slices in parallel so other lab users are not OOMed.
- **Anti-Idle-Cull Heartbeat (Mandatory)**: NEVER rely on detached `nohup` alone—IUST JupyterHub culls servers whose kernels stay `idle` or emit no IOPub activity for ~1h. Always run each worker script synchronously inside its own Jupyter kernel (`m_yavari84`) with a **60-second IOPub heartbeat**:
  ```python
  while proc.poll() is None:
      time.sleep(60)
      print(".", end="", flush=True)
  ```
- **Workspace & Environment**: Remote workspace is `/home/m_yavari84/clip_lora/` (`my_impl/`, `data/`, `experiments_output/`, `checkpoints/`, `models/`). Conda Python is `/home/m_yavari84/.conda/envs/m_yavari84/bin/python` with pinned `torch==2.5.1+cu124`, `torchvision==0.20.1+cu124`, `numpy==1.26.4` (do NOT upgrade `torch` or `numpy`—driver is CUDA 12.4 and `pandas` requires `numpy<2`). `ViT-B-16.pt` and `openai/clip-vit-base-patch32` tokenizer are cached locally.
- **Strict JSON-Only Sync Policy**: Walk `/api/contents/clip_lora/experiments_output` and download **only** `.json` files (skipping `images/`, `checkpoints/`, `.png`), merging `all_shots_summary.json` by `(dataset, r, alpha, seed, shots)` so partial summaries never clobber existing local entries.
- **No Automatic Heavy Downloads/Uploads**: Do **not** automatically download or upload large datasets (`>100 MB`, e.g., UCF-101, SUN397, Food-101) over the local connection—provide the exact shell command(s) (copied via `wl-copy`) for the user to run on a cheaper network.
- **Offline LLM Prompts**: `Qwen2.5-32B-Instruct-Q4_K_M.gguf` (19.85 GB) is cached at `/home/m_yavari84/clip_lora/models/` and runs on 40 CPU threads (`0` VRAM) via `llama-cpp-python`. 8 ADK prompt banks (`bloodmnist, pathmnist, ham10000, eurosat, dtd, oxford_pets, fgvc, oxford_flowers`) are already generated and synced to `my_impl/llm_prompts/`.

### Kaggle Single-Account Operations (`emmwhy` Only — Reserved for High-VRAM `K=1000` ImageNet)
- **CLI & SDK**: `kaggle` (`2.2.5`) and `kagglesdk` (`0.1.38`) are installed via `uv` at `/home/emmwhy/.local/bin/kaggle` (Python: `/home/emmwhy/.local/share/uv/tools/kaggle/bin/python`).
- **Active Account**: Use **only** `emmwhy` (`~/.kaggle/emmwhy/access_token`, `chmod 600`; authenticate via `KAGGLE_API_TOKEN=$(cat ~/.kaggle/emmwhy/access_token)`). `emmwhy1`–`emmwhy3` are disabled (`401 Unauthorized`); do not use or automate multiple Kaggle accounts.
- **Notebook Slug**: `emmwhy/clip-lora` (code from `emmwhy/my-code`, 15 GB T4, 30.00h/week resetting Saturday 00:00 UTC). Pull with `-m` before pushing to preserve `kernel-metadata.json` and `dataset_sources`.
- **Quota & Status Checks**: Use `kagglesdk` (`ApiGetAcceleratorQuotaStatisticsRequest`, `ApiGetKernelSessionStatusRequest` with `version_label="vN"`). Never push when `0.00h` remaining. Only fetch `get_kernel_session_logs_stream` on finished/errored/cancelled versions.
- **Strict JSON-Only Download Policy**: NEVER bulk-download `kaggle kernels output`. Paginate `ApiListKernelSessionOutputRequest` (`page_size=200`, stopping once `file_name > "experiments_output~"`) and download **only** `experiments_output/**/*.json` via `f.url` (or stream JSONs via HTTP `Range` requests if Kaggle packs `_output_.zip`). Merge `all_shots_summary.json` by `(dataset, r, alpha, seed, shots)`.
- **Notebook Safety Rules**: Put `set -e` at the top of every `%%bash` cell; chunk heavy jobs well under Kaggle's 12h cap and remaining weekly quota.

### Pickup / Sync / Continue Priority Order (Pruned IVC Extension Plan)
When the user says **"pick up, sync, and continue runs"**:
1. Check `emmwhy` latest Kaggle version + quota, download JSONs, and dispatch next `K=1000` ImageNet job if quota allows.
2. Check IUST `/api/kernels` + `/user/m_yavari84/portal/` (compute credit & disk), sync all new `experiments_output/**/*.json`, update `docs/experiment_progress.md`.
3. Dispatch next highest-priority unfinished workstream on idle IUST MIG slices (with 60s heartbeat):
   1) **Phase 4.1:** Remaining Base-to-Novel (11 datasets, 16-shot × 3 seeds)
   2) **Phase 6 / WS7:** **CLIP-AST (CVPR 2025)** matched 4-DS few-shot + B2N + `benchmark_efficiency.py`
   3) **Phase 3.1 (pruned):** `arl_llm_{mean,min,softmin}_kg{0,10}_{fgvc,dtd,eurosat,food101}` using `my_impl/llm_prompts/`
   4) **Phase 3.2:** Remaining `coop_then_arl_kg10_{eurosat,food101}` & **Phase 4.2:** `cross_dataset_forgetting_imagenet.json`
   5) **Phase 5.1 (pruned 6-DS SigLIP)** & **Phase 5.2–5.3 (BiomedCLIP + `OrganAMNIST` CT & `OCTMNIST` OCT)**.
