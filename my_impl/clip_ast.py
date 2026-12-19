"""
CLIP-AST (Adaptive Selective Tuning for Vision-Language Models, Zhang et al., CVPR 2025).
Implements dual-tower adaptive sparse selective fine-tuning using AdamW's second-moment
estimates (exp_avg_sq) to select the top-k% most critical parameters without adding
extra adapter parameters, while still requiring full dual-tower backpropagation.
"""
import os
import time
import torch
import torch.nn.functional as F
from tqdm import tqdm
import clip

from utils import cls_acc, clip_classifier, Logger, save_run_info
from lora import evaluate_lora


def _collect_ast_params(clip_model, encoder="both"):
    """Select 2D+ weight tensors inside vision and/or text transformer blocks."""
    params = []
    for name, p in clip_model.named_parameters():
        is_text = name.startswith("transformer.") or name.startswith("token_embedding") or name == "text_projection"
        is_vision = name.startswith("visual.")
        if encoder == "vision" and not is_vision:
            p.requires_grad_(False)
            continue
        if encoder == "text" and not is_text:
            p.requires_grad_(False)
            continue
        if p.ndim >= 2 and (is_vision or is_text) and ("bn" not in name.lower()):
            p.requires_grad_(True)
            params.append(p)
        else:
            p.requires_grad_(False)
    return params


def _update_ast_masks(params, optimizer, keep_ratio=0.1):
    """Compute per-parameter binary mask keeping top keep_ratio entries by AdamW second moment."""
    masks = {}
    for p in params:
        st = optimizer.state.get(p, {})
        v = st.get("exp_avg_sq", None)
        if v is None:
            if p.grad is not None:
                score = p.grad.detach().float().pow(2)
            else:
                continue
        else:
            score = v.detach().float()
        flat = score.view(-1)
        k = max(1, int(flat.numel() * keep_ratio))
        if k >= flat.numel():
            masks[p] = torch.ones_like(p, dtype=torch.bool)
        else:
            thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
            masks[p] = score >= thresh
    return masks


def run_clip_ast(args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader,
                 train_eval_loader=None, novel_test_loader=None, novel_classnames=None):
    clip_model = clip_model.float().cuda()
    clip_model.eval()

    textual_features = clip_classifier(dataset.classnames, dataset.template, clip_model)
    zs_acc = evaluate_lora(args, clip_model, test_loader, dataset)[0]
    Logger.success(f"Zero-shot CLIP's test accuracy: {zs_acc:.2f}%")

    ast_params = _collect_ast_params(clip_model, encoder=getattr(args, "encoder", "both"))
    keep_ratio = getattr(args, "ast_keep_ratio", 0.1)
    warmup_iters = getattr(args, "ast_warmup_iters", 25)
    update_freq = getattr(args, "ast_update_freq", 20)

    total_iters = args.n_iters * args.shots
    optimizer = torch.optim.AdamW(ast_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iters, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    tokenize_fn = getattr(clip_model, "tokenize", None) or (lambda t: clip.tokenize(t, truncate=True))
    template = dataset.template[0]
    texts = [template.format(c.replace("_", " ")) for c in dataset.classnames]
    cached_tokens = tokenize_fn(texts).cuda() if args.encoder in ("text", "both") else None

    if hasattr(train_loader, "generator") and train_loader.generator is not None:
        train_loader.generator.manual_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    masks = {}
    count_iters = 0
    start_train_time = time.time()

    while count_iters < total_iters:
        clip_model.train()
        acc_train = 0.0
        tot_samples = 0
        loss_epoch = 0.0
        if args.encoder == "vision":
            text_features = textual_features.t().half()

        for images, target in tqdm(train_loader):
            images, target = images.cuda(), target.cuda()
            if args.encoder in ("text", "both"):
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    if cached_tokens.shape[0] >= 256:
                        chunks = [
                            torch.utils.checkpoint.checkpoint(
                                clip_model.encode_text,
                                cached_tokens[j:j + 128],
                                use_reentrant=False,
                            )
                            for j in range(0, cached_tokens.shape[0], 128)
                        ]
                        class_embeddings = torch.cat(chunks, dim=0)
                    else:
                        class_embeddings = clip_model.encode_text(cached_tokens)
                text_features = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)

            if args.encoder in ("vision", "both"):
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    image_features = clip_model.encode_image(images)
            else:
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        image_features = clip_model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            logits = logit_scale * image_features @ text_features.t()
            loss = F.cross_entropy(logits, target)

            acc_train += cls_acc(logits, target) * target.shape[0]
            loss_epoch += loss.item() * target.shape[0]
            tot_samples += target.shape[0]

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            if count_iters >= warmup_iters and (count_iters == warmup_iters or count_iters % update_freq == 0):
                masks = _update_ast_masks(ast_params, optimizer, keep_ratio=keep_ratio)

            if masks:
                for p in ast_params:
                    if p.grad is not None and p in masks:
                        p.grad.mul_(masks[p])

            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scale_before <= scaler.get_scale():
                scheduler.step()

            count_iters += 1
            if count_iters == total_iters:
                break

        if tot_samples > 0:
            Logger.metric(
                f"Iters Left: {total_iters - count_iters}, LR: {scheduler.get_last_lr()[0]:.6f}, "
                f"Acc: {acc_train / tot_samples:.4f}, Loss: {loss_epoch / tot_samples:.4f}"
            )

    train_time = time.time() - start_train_time
    Logger.info(f"Training completed in {train_time:.2f} seconds.")

    os.makedirs("visualizations", exist_ok=True)
    eval_loader_train = train_eval_loader if train_eval_loader is not None else train_loader
    acc_train_final = evaluate_lora(args, clip_model, eval_loader_train, dataset)[0] if eval_loader_train is not None else 0.0
    acc_test = evaluate_lora(args, clip_model, test_loader, dataset)[0]
    Logger.success(f"Final Train accuracy: {acc_train_final:.2f}% | Final Test accuracy: {acc_test:.2f}%")

    extra_metrics = {
        "ast_keep_ratio": keep_ratio,
        "ast_trainable_params": sum(int(m.sum().item()) for m in masks.values()) if masks else sum(p.numel() for p in ast_params),
    }
    if val_loader is not None and getattr(args, "log_drift", False):
        extra_metrics["final_val_acc"] = evaluate_lora(args, clip_model, val_loader, dataset)[0]
    if novel_test_loader is not None and novel_classnames is not None:
        novel_acc = evaluate_lora(args, clip_model, novel_test_loader, dataset, classnames_override=novel_classnames)[0]
        hm = (2.0 * acc_test * novel_acc / (acc_test + novel_acc)) if (acc_test + novel_acc) > 0 else 0.0
        extra_metrics["novel_test_acc"] = novel_acc
        extra_metrics["harmonic_mean"] = hm
        Logger.success(f"Base-to-Novel | Base: {acc_test:.2f}% | Novel: {novel_acc:.2f}% | HM: {hm:.2f}%")

    save_run_info(args, zs_acc, acc_train_final, acc_test, train_time, extra_metrics=extra_metrics)
    Logger.info("Run summary saved in visualizations/run_summary.json.")
