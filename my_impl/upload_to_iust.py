"""Chunked uploader for large archives from a local machine to IUST JupyterLab."""
import argparse
import base64
import json
import os
import ssl
import time
import urllib.error
import urllib.request


def _exists_remote(base, tok, ctx, remote_path):
    req = urllib.request.Request(
        f"{base}/api/contents/{remote_path}?content=0",
        headers={"Authorization": f"token {tok}"},
    )
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=15) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def main():
    parser = argparse.ArgumentParser(description="Resumable chunked uploader for large files to IUST JupyterLab.")
    parser.add_argument("--local", required=True, help="Local file path")
    parser.add_argument("--remote_prefix", required=True, help="Remote path prefix under /api/contents/ (e.g. clip_lora/data/food101.part)")
    parser.add_argument("--chunk_mb", type=int, default=25, help="Chunk size in MB (default: 25)")
    args = parser.parse_args()

    tok = open(os.path.expanduser("~/.iust_gpu/token")).read().strip()
    ctx = ssl._create_unverified_context()
    base = "https://colab.iust.ac.ir/user/m_yavari84"
    chunk_sz = args.chunk_mb * 1024 * 1024
    total_sz = os.path.getsize(args.local)
    n_chunks = (total_sz + chunk_sz - 1) // chunk_sz

    with open(args.local, "rb") as f:
        for i in range(n_chunks):
            chunk = f.read(chunk_sz)
            rpath = f"{args.remote_prefix}{i:03d}"
            if _exists_remote(base, tok, ctx, rpath):
                print(f"Skipping {i+1}/{n_chunks} (already exists)", flush=True)
                continue
            payload = json.dumps({
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(chunk).decode("ascii"),
            }).encode("utf-8")
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        f"{base}/api/contents/{rpath}",
                        data=payload,
                        method="PUT",
                        headers={"Authorization": f"token {tok}", "Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, context=ctx, timeout=120) as r:
                        print(f"Uploaded {i+1}/{n_chunks}: HTTP {r.status}", flush=True)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    print(f"Retry {attempt+1} on chunk {i+1}/{n_chunks}: {e}", flush=True)
                    time.sleep(3)


if __name__ == "__main__":
    main()
