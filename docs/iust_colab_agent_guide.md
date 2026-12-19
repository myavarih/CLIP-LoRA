# IUST Colab / JupyterLab GPU Server — Agent Operations Guide

Give this file (or paste it) to any agent working on a new notebook or project on the IUST University JupyterLab GPU server (`colab.iust.ac.ir`).

---

## 1. Endpoint, API Key & TLS Setup

- **Base URL:** `https://colab.iust.ac.ir/user/m_yavari84`
- **Hub API Base:** `https://colab.iust.ac.ir/hub/api/users/m_yavari84`
- **Where to get the API key (JupyterHub Token):**
  - Already stored locally on this machine at: **`~/.iust_gpu/token`** (`chmod 600 ~/.iust_gpu/token`).
  - If you ever need to mint a new one: open `https://colab.iust.ac.ir/hub/token` in a browser (after logging into IUST), generate a token, and save it to `~/.iust_gpu/token` with `chmod 600`.
  - **Never** hardcode or commit the token into any repo or notebook.
- **Auth Headers:**
  - HTTP REST: `Authorization: token <TOKEN>`
  - WebSocket: `header=["Authorization: token <TOKEN>"]`, **`origin="https://colab.iust.ac.ir"`** (required, otherwise WebSocket handshake fails).
- **Self-Signed / Internal TLS:**
  - Python `urllib`: pass `context=ssl._create_unverified_context()`.
  - `websocket-client`: pass `sslopt={"cert_reqs": ssl.CERT_NONE}`.

---

## 2. Common Gatekeepers (NAC Portal & 424 Respawn)

1. **NAC Captive Portal:**
   - If any request returns HTML containing `nac.iust.ac.ir:1003/fgtauth`, the host's campus/VPN session expired.
   - **Action:** Stop and ask the user to log into the IUST NAC portal in their browser, then retry once they confirm.
2. **Server Culled (`HTTP 424 Failed Dependency`):**
   - JupyterHub culls idle servers. If `/api/kernels` returns `HTTP 424`:
   - **Action:** Respawn the server via `POST https://colab.iust.ac.ir/hub/api/users/m_yavari84/server` with body `b"{}"` and `Content-Type: application/json`, then poll `GET /api/kernels` every 5s until it returns `200`.

---

## 3. Hardware, Quotas & Shared-Lab Etiquette

- **GPU:** Single `NVIDIA A100-SXM4-80GB` partitioned into **7× `MIG 1g.10gb` slices** (**`9.7 GB` (`9728 MiB`) VRAM max per CUDA process**).
  - Run `nvidia-smi` and `nvidia-smi -L` before launching to pick MIG UUIDs with enough free VRAM (`CUDA_VISIBLE_DEVICES=MIG-...`).
  - **Concurrency cap:** Use **at most 3 MIG slices in parallel** so other lab users are not OOMed.
  - Do **not** launch jobs that need `> 9.7 GB` VRAM on a single process (no multi-GPU/NVLink across MIG slices).
- **CPU & RAM:** 80 CPU cores, ~503 GB RAM (great for CPU preprocessing / local GGUF inference with `0` VRAM).
- **Disk & Compute Credit:**
  - **90.0 GB total disk quota** (shared across `/home/m_yavari84/`). Check live disk usage and remaining compute credit anytime at `GET /user/m_yavari84/portal/`.
  - Keep each new project in its own subfolder (e.g., `/home/m_yavari84/<project_name>/`), and clean up old checkpoints/temp tars when done.

---

## 4. Python Environment & Network Quirks

- **Conda Python:** `/home/m_yavari84/.conda/envs/m_yavari84/bin/python` (kernel name: **`m_yavari84`**).
- **Pinned Packages:** `torch==2.5.1+cu124`, `torchvision==0.20.1+cu124`, `numpy==1.26.4`.
  - **Do NOT upgrade `torch` or `numpy`** (CUDA driver is `12.4`, and `pandas` in this env requires `numpy<2`).
  - Create a new conda env or `venv` only if a new project strictly needs different versions (watch the 90 GB disk quota).
- **Network / Offline Caveat:**
  - Outbound internet from IUST compute nodes is restricted/firewalled (`huggingface.co`, `hf-mirror.com`, `github.com`, `kaggle.com`, `pypi.org`, etc. may return `[Errno 101]` / HTTP `000`, while select academic mirrors like `robots.ox.ac.uk` have worked).
  - **Recommended transfer pattern for datasets/weights:** Download on your local machine (or Kaggle) and upload to `/home/m_yavari84/<project>/` via chunked base64 `PUT /api/contents/...` (~15 MB chunks, then `cat part* > archive` inside a kernel). For very large datasets (`>10 GB` like SUN397/ImageNet), run directly on Kaggle instead of transferring over local bandwidth.

---

## 5. Starting a New Notebook or Project (Copy-Paste Patterns)

Use `uv run --with websocket-client python3` locally if `websocket` is not installed in your local Python.

### A. Create a Directory or Upload a File / Notebook (`.ipynb`)
```python
import os, ssl, json, urllib.request

tok = open(os.path.expanduser("~/.iust_gpu/token")).read().strip()
ctx = ssl._create_unverified_context()
base = "https://colab.iust.ac.ir/user/m_yavari84"

def api_put(remote_path, payload_dict):
    req = urllib.request.Request(
        f"{base}/api/contents/{remote_path}",
        data=json.dumps(payload_dict).encode("utf-8"),
        method="PUT",
        headers={"Authorization": f"token {tok}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
        return r.status

# 1. Create a new project folder
api_put("my_new_project", {"type": "directory"})

# 2. Create a starter notebook in that folder
nb = {
    "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import torch; print(torch.__version__, torch.cuda.is_available())"]}],
    "metadata": {"kernelspec": {"display_name": "m_yavari84", "language": "python", "name": "m_yavari84"}},
    "nbformat": 4, "nbformat_minor": 5,
}
api_put("my_new_project/run.ipynb", {"type": "notebook", "format": "json", "content": nb})
```
*(For binary files like `.tar.gz` or model weights, use `{"type": "file", "format": "base64", "content": base64.b64encode(raw_bytes).decode()}` — keep single PUTs reasonably sized, or chunk/tar).*

### B. Start a Kernel & Run Jobs with Mandatory 60s Heartbeat
**Critical Rule:** NEVER rely on detached `nohup` alone. IUST JupyterHub culls servers whose kernels stay `idle` or emit no IOPub activity for ~1h. Always run long scripts **synchronously inside a kernel** (`POST /api/kernels` with `{"name": "m_yavari84"}`) with a **60-second IOPub heartbeat**:

```python
import os, ssl, json, urllib.request, uuid, websocket

tok = open(os.path.expanduser("~/.iust_gpu/token")).read().strip()
ctx = ssl._create_unverified_context()
base = "https://colab.iust.ac.ir/user/m_yavari84"

# 1. Start a kernel
kreq = urllib.request.Request(
    f"{base}/api/kernels",
    data=json.dumps({"name": "m_yavari84"}).encode("utf-8"),
    method="POST",
    headers={"Authorization": f"token {tok}", "Content-Type": "application/json"},
)
kid = json.loads(urllib.request.urlopen(kreq, context=ctx, timeout=20).read())["id"]

# 2. Launch script synchronously with 60s heartbeat
ws = websocket.create_connection(
    f"wss://colab.iust.ac.ir/user/m_yavari84/api/kernels/{kid}/channels",
    header=[f"Authorization: token {tok}"],
    origin="https://colab.iust.ac.ir",
    sslopt={"cert_reqs": ssl.CERT_NONE},
    timeout=30,
)
code = """
import subprocess, time
logf = open("/home/m_yavari84/my_new_project/train.log", "w")
proc = subprocess.Popen(
    ["bash", "/home/m_yavari84/my_new_project/run.sh"],
    stdout=logf, stderr=subprocess.STDOUT,
)
print(f"LAUNCHED PID={proc.pid}", flush=True)
while proc.poll() is None:
    time.sleep(60)
    print(".", end="", flush=True)
logf.close()
print(f"\\nFINISHED rc={proc.returncode}", flush=True)
"""
msg_id = str(uuid.uuid4())
ws.send(json.dumps({
    "header": {"msg_id": msg_id, "username": "m_yavari84", "session": str(uuid.uuid4()), "msg_type": "execute_request", "version": "5.3"},
    "parent_header": {}, "metadata": {},
    "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False},
}))
# Wait for LAUNCHED line, then close WS (kernel keeps executing!)
while True:
    m = json.loads(ws.recv())
    if m.get("parent_header", {}).get("msg_id") == msg_id and m.get("msg_type") == "stream":
        if "LAUNCHED" in m["content"]["text"]:
            print(m["content"]["text"].strip())
            break
ws.close()
```

### C. Monitor Progress & Fast-Sync Results
- **Check kernel state:** `GET /api/kernels` (`busy` = running, `idle` = finished).
- **Tail a remote log without downloading the whole file:**
  `GET /files/my_new_project/train.log` with header `Range: bytes=-4000`.
- **Fast-download results:** Instead of walking hundreds of subdirectories over REST, run `tar -czf _sync.tar.gz ...` inside a kernel and download `/files/my_new_project/_sync.tar.gz` in a single HTTP GET, then delete the remote tar.
- **Parallel workers:** If running multiple workers in parallel on different MIG slices, isolate each worker's working directory (`cwd`) so they don't overwrite each other's temp/output folders.
