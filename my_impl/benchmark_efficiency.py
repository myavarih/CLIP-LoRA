"""
Hardware Efficiency Benchmark: Dual-Tower CLIP-LoRA vs. Anchored Residual LoRA (ARL).
Measures median/mean step latency (ms), throughput (iters/sec), trainable parameters,
and peak GPU memory (allocated & reserved MB) across class counts K in {10, 100, 397, 1000}.
"""
import argparse
import json
import os
import statistics
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from backbone_loader import load_backbone
from loralib.utils import apply_lora, mark_only_lora_as_trainable, get_lora_parameters
from prompt_learner import FeatureResidualPromptLearner


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _benchmark_method(backbone_name, method_name, num_classes, batch_size, warmup, steps, r=2, alpha=1.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = load_backbone(backbone_name, resize_mode="crop")
    model = model.float().to(device)

    args_ns = SimpleNamespace(
        backbone=backbone_name,
        encoder="both" if method_name in ("dual_lora", "clip_ast") else "vision",
        position="all",
        params=["q", "k", "v"],
        r=r,
        alpha=alpha,
        dropout_rate=0.25,
    )
    if method_name == "clip_ast":
        trainable_params = []
        for name, p in model.named_parameters():
            if p.ndim >= 2 and (name.startswith("visual.") or name.startswith("transformer.") or name.startswith("token_embedding") or name == "text_projection") and "bn" not in name.lower():
                p.requires_grad_(True)
                trainable_params.append(p)
            else:
                p.requires_grad_(False)
    else:
        apply_lora(args_ns, model)
        mark_only_lora_as_trainable(model)
        trainable_params = list(get_lora_parameters(model))
    model = model.to(device)

    images = torch.randn(batch_size, 3, 224, 224, device=device)
    targets = torch.randint(0, num_classes, (batch_size,), device=device)
    class_texts = [f"a photo of class {k}" for k in range(num_classes)]
    tokenize_fn = getattr(model, "tokenize")
    tokens = tokenize_fn(class_texts).to(device)

    prompt_learner = None
    zs_anchor = None

    if method_name == "arl":
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    emb = model.encode_text(tokens)
            else:
                emb = model.encode_text(tokens)
            zs_anchor = F.normalize(emb.float(), dim=-1).detach()
        prompt_learner = FeatureResidualPromptLearner(base_features=zs_anchor).to(device)
        trainable_params.append(prompt_learner.feature_deltas)

    num_trainable = sum(p.numel() for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    step_times_ms = []

    for step in range(warmup + steps):
        _sync()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                img_f = model.encode_image(images)
                img_f = img_f / img_f.norm(dim=-1, keepdim=True)
                if method_name in ("dual_lora", "clip_ast"):
                    tok_step = tokenize_fn(class_texts).to(device)
                    txt_f = model.encode_text(tok_step)
                    txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
                    logits = 100.0 * (img_f @ txt_f.t())
                    loss = F.cross_entropy(logits, targets)
                else:
                    txt_f = prompt_learner.encode_text().to(img_f.dtype)
                    logits = 100.0 * (img_f @ txt_f.t())
                    ce = F.cross_entropy(logits, targets)
                    kg = (1.0 - F.cosine_similarity(txt_f.float(), zs_anchor, dim=-1)).mean()
                    loss = ce + 10.0 * kg
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            img_f = model.encode_image(images)
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            if method_name in ("dual_lora", "clip_ast"):
                tok_step = tokenize_fn(class_texts).to(device)
                txt_f = model.encode_text(tok_step)
                txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
                logits = 100.0 * (img_f @ txt_f.t())
                loss = F.cross_entropy(logits, targets)
            else:
                txt_f = prompt_learner.encode_text()
                logits = 100.0 * (img_f @ txt_f.t())
                ce = F.cross_entropy(logits, targets)
                kg = (1.0 - F.cosine_similarity(txt_f.float(), zs_anchor, dim=-1)).mean()
                loss = ce + 10.0 * kg
            loss.backward()
            optimizer.step()

        _sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if step >= warmup:
            step_times_ms.append(elapsed_ms)

    peak_alloc_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    peak_res_mb = (torch.cuda.max_memory_reserved(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    del model, prompt_learner, optimizer, images, targets, tokens
    if device.type == "cuda":
        torch.cuda.empty_cache()

    med_ms = statistics.median(step_times_ms)
    mean_ms = statistics.mean(step_times_ms)
    return {
        "method": method_name,
        "num_classes": num_classes,
        "batch_size": batch_size,
        "trainable_params": num_trainable,
        "median_step_ms": round(med_ms, 3),
        "mean_step_ms": round(mean_ms, 3),
        "iters_per_sec": round(1000.0 / max(med_ms, 1e-6), 2),
        "peak_alloc_vram_mb": round(peak_alloc_mb, 2),
        "peak_reserved_vram_mb": round(peak_res_mb, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark ARL vs Dual-Tower CLIP-LoRA Latency & VRAM")
    parser.add_argument("--backbone", type=str, default="ViT-B/16")
    parser.add_argument("--classes", type=int, nargs="+", default=[10, 100, 397, 1000])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--r", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--output_json", type=str, default="experiments_output/efficiency_benchmark.json")
    args = parser.parse_args()

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Benchmarking on: {device_name} | Backbone: {args.backbone} | Batch: {args.batch_size}")

    rows = []
    for k in args.classes:
        print(f"\n--- K = {k} classes ---")
        res_dual = _benchmark_method(args.backbone, "dual_lora", k, args.batch_size, args.warmup, args.steps, args.r, args.alpha)
        res_ast = _benchmark_method(args.backbone, "clip_ast", k, args.batch_size, args.warmup, args.steps, args.r, args.alpha)
        res_arl = _benchmark_method(args.backbone, "arl", k, args.batch_size, args.warmup, args.steps, args.r, args.alpha)
        speedup = round(res_dual["median_step_ms"] / max(res_arl["median_step_ms"], 1e-6), 2)
        speedup_vs_ast = round(res_ast["median_step_ms"] / max(res_arl["median_step_ms"], 1e-6), 2)
        vram_saved_mb = round(res_dual["peak_alloc_vram_mb"] - res_arl["peak_alloc_vram_mb"], 2)
        vram_saved_vs_ast_mb = round(res_ast["peak_alloc_vram_mb"] - res_arl["peak_alloc_vram_mb"], 2)
        entry = {
            "num_classes": k,
            "dual_lora": res_dual,
            "clip_ast": res_ast,
            "arl": res_arl,
            "speedup_x": speedup,
            "speedup_vs_ast_x": speedup_vs_ast,
            "vram_saved_mb": vram_saved_mb,
            "vram_saved_vs_ast_mb": vram_saved_vs_ast_mb,
        }
        rows.append(entry)
        print(
            f"Dual-LoRA: {res_dual['median_step_ms']:.2f} ms ({res_dual['peak_alloc_vram_mb']:.1f} MB) | "
            f"CLIP-AST: {res_ast['median_step_ms']:.2f} ms ({res_ast['peak_alloc_vram_mb']:.1f} MB) | "
            f"ARL: {res_arl['median_step_ms']:.2f} ms ({res_arl['peak_alloc_vram_mb']:.1f} MB) | "
            f"Speedup vs Dual/AST: {speedup:.2f}x / {speedup_vs_ast:.2f}x"
        )

    out_dir = os.path.dirname(args.output_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump({"device": device_name, "backbone": args.backbone, "results": rows}, f, indent=4)
    print(f"\nSaved benchmark report to {args.output_json}")


if __name__ == "__main__":
    main()
