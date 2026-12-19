"""
Catastrophic Forgetting & Cross-Dataset Transfer Evaluator.
Loads a vision/dual LoRA checkpoint trained on a source dataset (e.g., ImageNet 16-shot)
and evaluates zero-shot accuracy across target datasets, computing both transfer accuracy
and forgetting delta relative to unadapted zero-shot CLIP.
"""
import argparse
import json
import os
from types import SimpleNamespace

import torch

from backbone_loader import load_backbone
from datasets import build_dataset
from datasets.utils import build_data_loader
from loralib.utils import apply_lora, load_lora, sanitize_backbone_name
from utils import clip_classifier, load_llm_prompts


def _eval_zero_shot_loader(model, loader, text_feats):
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    img_f = model.encode_image(images)
            else:
                img_f = model.encode_image(images)
            img_f = img_f.float() / img_f.float().norm(dim=-1, keepdim=True)
            preds = (img_f @ text_feats).argmax(dim=-1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / max(total, 1)


def _find_checkpoint_encoder(ckpt_dir, backbone, source_dataset, shots, seed, filename="lora_weights"):
    bclean = sanitize_backbone_name(backbone)
    path = os.path.join(ckpt_dir, bclean, source_dataset, f"{shots}shots", f"seed{seed}", f"{filename}.pt")
    if not os.path.exists(path):
        return None, None
    data = torch.load(path, map_location="cpu")
    return path, data.get("metadata", {})


def main():
    parser = argparse.ArgumentParser(description="Cross-Dataset Transfer & Catastrophic Forgetting Evaluation")
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="ViT-B/16")
    parser.add_argument("--resize_mode", type=str, default="crop", choices=["pad", "crop", "direct"])
    parser.add_argument("--source_dataset", type=str, default="imagenet")
    parser.add_argument("--target_datasets", type=str, nargs="+", required=True)
    parser.add_argument("--checkpoint_dirs", type=str, nargs="+", required=True)
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--seed", type=int, nargs="+", default=[31, 32, 33])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--llm_prompts_dir", type=str, default=None, help="Optional dir with <dataset>.json LLM prompts")
    parser.add_argument("--output_json", type=str, default="experiments_output/cross_dataset_forgetting.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, preprocess, _ = load_backbone(args.backbone, resize_mode=args.resize_mode)
    base_model = base_model.float().to(device)

    # Pre-build target loaders and unadapted zero-shot baseline
    num_workers = min(4, os.cpu_count() or 4)
    target_cache = {}
    zs_baseline = {}
    for tgt in args.target_datasets:
        ds = build_dataset(tgt, args.root_path, 1, preprocess)
        if tgt == "imagenet":
            loader = torch.utils.data.DataLoader(ds.test, batch_size=args.batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
        else:
            loader = build_data_loader(data_source=ds.test, batch_size=args.batch_size, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers)
        llm_path = os.path.join(args.llm_prompts_dir, f"{tgt}.json") if args.llm_prompts_dir else None
        eval_tpl = load_llm_prompts(llm_path, ds.classnames, fallback_template=ds.template) if llm_path else ds.template
        if eval_tpl is None:
            eval_tpl = ds.template
        zs_text = clip_classifier(ds.classnames, eval_tpl, base_model).float().to(device)  # [D, K]
        zs_acc = _eval_zero_shot_loader(base_model, loader, zs_text)
        zs_baseline[tgt] = round(zs_acc, 4)
        target_cache[tgt] = (ds, loader, eval_tpl, zs_text)
        print(f"[Zero-Shot Baseline] {tgt}: {zs_acc:.2f}%")

    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    report = {
        "backbone": args.backbone,
        "source_dataset": args.source_dataset,
        "shots": args.shots,
        "seeds": args.seed,
        "zero_shot_baseline": zs_baseline,
        "checkpoints": {},
    }

    for ckpt_dir in args.checkpoint_dirs:
        ckpt_results = {}
        for seed in args.seed:
            ckpt_path, meta = _find_checkpoint_encoder(ckpt_dir, args.backbone, args.source_dataset, args.shots, seed)
            if ckpt_path is None:
                print(f"⚠️ Skipping missing checkpoint: {ckpt_dir} (seed={seed})")
                continue
            model, _, _ = load_backbone(args.backbone, resize_mode=args.resize_mode)
            model = model.float().to(device)
            load_ns = SimpleNamespace(
                backbone=args.backbone,
                dataset=args.source_dataset,
                shots=args.shots,
                seed=seed,
                save_path=ckpt_dir,
                filename="lora_weights",
                r=meta.get("r", 2),
                alpha=meta.get("alpha", 1.0),
                encoder=meta.get("encoder", "vision"),
                params=meta.get("params", ["q", "k", "v"]),
                position=meta.get("position", "all"),
                dropout_rate=0.25,
            )
            lora_layers = apply_lora(load_ns, model)
            load_lora(load_ns, lora_layers, filename="lora_weights")
            model = model.to(device)
            model.eval()

            seed_res = {}
            for tgt, (ds, loader, eval_tpl, zs_text) in target_cache.items():
                # If text encoder was adapted (dual-LoRA), re-encode target prompts with adapted text tower
                if load_ns.encoder in ("text", "both"):
                    txt_feats = clip_classifier(ds.classnames, eval_tpl, model).float().to(device)
                else:
                    txt_feats = zs_text
                acc = _eval_zero_shot_loader(model, loader, txt_feats)
                delta = acc - zs_baseline[tgt]
                seed_res[tgt] = {"acc": round(acc, 4), "delta_vs_zs": round(delta, 4)}
                print(f"[{ckpt_dir} | s{seed}] -> {tgt}: {acc:.2f}% (delta {delta:+.2f} pp)")

            ckpt_results[f"seed{seed}"] = seed_res
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        report["checkpoints"][ckpt_dir] = ckpt_results

    out_dir = os.path.dirname(args.output_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(report, f, indent=4)
    print(f"\nSaved cross-dataset forgetting report to {args.output_json}")


if __name__ == "__main__":
    main()
