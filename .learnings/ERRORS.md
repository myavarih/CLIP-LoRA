# Errors Log

## [ERR-001] eval.ram_oom_large_test_set
- **Command / Context**: Running few-shot evaluation on large test sets (e.g. Food-101 with 25,250 test images) on Kaggle GPU instances.
- **Root Cause**: `evaluate_coop` and `evaluate_lora` accumulated raw pixel tensors for all test samples in host RAM before concatenating them with `torch.cat(all_images)`. For 25,250 images, raw tensors consume ~15.2 GB, and `torch.cat` requested another ~15.2 GB contiguous buffer (>30 GB RAM). Combined with 8 DataLoader worker processes, this exceeded Kaggle's 30 GB host memory ceiling, causing the kernel OOM killer to silently send `SIGKILL` (exit code -9/137) to the child process.
- **Recovery Steps**:
  1. Cap visualization image buffer in `evaluate_coop` and `evaluate_lora` to 50 samples (`max_vis_images = 50`).
  2. Slice target/prediction arrays accordingly when indexing visualization batches while evaluating full metric tensors.
  3. Subsample feature embeddings to 1,000 points in `plot_embeddings`.
  4. Dynamically set DataLoader `num_workers = min(4, os.cpu_count() or 4)`.

## [ERR-20261105-01] `npx skills find` Interactive Prompt & Multi-Repo Clone Timeout

**Logged**: 2026-11-05T14:29:30+03:30
**Priority**: low
**Status**: resolved
**Area**: config

### Summary
Running `npx skills find` without `-y` waited for interactive confirmation, and `npx -y skills add` on large multi-skill repositories (`bahayonghang/academic-writing-skills`, `k-dense-ai/scientific-agent-skills`) intermittently failed git clone over HTTPS or exited non-zero when one of the 22 agent target directories (`PromptScript`) lacked global install support.

### Error
```
Ok to proceed? (y)
error: RPC failed; curl 56 OpenSSL SSL_read: unexpected eof while reading
```

### Context
- Command: `npx skills find ...` and `npx -y skills add https://github.com/k-dense-ai/scientific-agent-skills --skill scientific-writing -g -y`

### Fix
- Always pass `-y` to `npx` (`npx -y skills ...`).
- For large multi-skill repositories, use shallow sparse checkout (`git clone --depth 1 --filter=blob:none --sparse <repo>`) and copy the target skill folders into `~/.agents/skills/` and `~/.gemini/config/skills/`.

---
