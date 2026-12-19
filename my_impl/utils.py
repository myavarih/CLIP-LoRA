from tqdm import tqdm
import numpy as np
import torch
import clip

def cls_acc(output, target, topk=1):
    pred = output.topk(topk, 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = correct[: topk].reshape(-1).float().sum().item()
    acc = 100 * acc / target.shape[0]
    
    return acc


def load_llm_prompts(json_path, classnames, fallback_template=None):
    """
    Load per-class LLM visual descriptions from a JSON file mapping classname -> list[str].
    Gracefully matches raw, lowercase, and underscore/space-normalized class names.
    """
    import os, json
    if not json_path or not os.path.exists(json_path):
        return None
    with open(json_path, 'r') as f:
        raw_dict = json.load(f)
    norm_lookup = {}
    for k, v in raw_dict.items():
        if isinstance(v, list) and len(v) > 0:
            norm_lookup[k] = v
            norm_lookup[k.lower()] = v
            norm_lookup[k.replace('_', ' ').lower()] = v
            norm_lookup[k.replace('-', ' ').lower()] = v

    resolved = {}
    for cname in classnames:
        clean = cname.replace('_', ' ')
        prompts = (
            norm_lookup.get(cname)
            or norm_lookup.get(cname.lower())
            or norm_lookup.get(clean.lower())
            or norm_lookup.get(clean.replace('-', ' ').lower())
        )
        if prompts is None:
            if isinstance(fallback_template, (list, tuple)) and len(fallback_template) > 0:
                prompts = [t.format(clean) for t in fallback_template]
            else:
                prompts = [f"a photo of a {clean}."]
        resolved[cname] = prompts
    return resolved


def clip_classifier(classnames, template, clip_model, return_bank=False):
    device = next(clip_model.parameters()).device
    tokenize_fn = getattr(clip_model, 'tokenize', None)
    if tokenize_fn is None:
        tokenize_fn = lambda texts: clip.tokenize(texts, truncate=True)

    with torch.no_grad():
        clip_weights = []
        per_class_banks = []
        max_m = 0
        for classname in classnames:
            clean_name = classname.replace('_', ' ')
            if isinstance(template, dict):
                texts = template.get(classname, template.get(clean_name, template.get(clean_name.lower(), None)))
                if texts is None:
                    texts = [f"a photo of a {clean_name}"]
            elif isinstance(template, (list, tuple)):
                texts = [t.format(clean_name) for t in template]
            else:
                texts = [str(template).format(clean_name)]

            tokens = tokenize_fn(texts).to(device)
            class_embeddings = clip_model.encode_text(tokens).float()
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            if return_bank:
                per_class_banks.append(class_embeddings)
                max_m = max(max_m, class_embeddings.size(0))

            class_embedding = class_embeddings.mean(dim=0)
            class_embedding = class_embedding / class_embedding.norm()
            clip_weights.append(class_embedding)

        clip_weights = torch.stack(clip_weights, dim=1).to(device)  # [D, K]

        if not return_bank:
            return clip_weights

        K = len(classnames)
        D = clip_weights.size(0)
        bank = torch.zeros(K, max_m, D, device=device, dtype=torch.float32)
        mask = torch.zeros(K, max_m, device=device, dtype=torch.bool)
        for k, emb in enumerate(per_class_banks):
            m = emb.size(0)
            bank[k, :m] = emb
            mask[k, :m] = True
        return clip_weights, bank, mask


def compute_prototype_drift(adapted_features, anchor_features, anchor_bank=None, anchor_mask=None, feature_deltas=None):
    """
    Computes prototype drift diagnostics between adapted prototypes w_k and zero-shot anchors f_k^(0).
    """
    with torch.no_grad():
        w = adapted_features.float()
        w = w / w.norm(dim=-1, keepdim=True)
        f0 = anchor_features.float().to(w.device)
        f0 = f0 / f0.norm(dim=-1, keepdim=True)
        cos_mean_anchor = (w * f0).sum(dim=-1)  # [K]

        stats = {
            "mean_anchor_cos": float(cos_mean_anchor.mean().item()),
            "min_anchor_cos": float(cos_mean_anchor.min().item()),
            "max_anchor_cos": float(cos_mean_anchor.max().item()),
            "mean_angular_drift_deg": float(torch.rad2deg(torch.acos(cos_mean_anchor.clamp(-1.0, 1.0))).mean().item()),
        }
        if anchor_bank is not None:
            bank = anchor_bank.float().to(w.device)
            sims = torch.einsum('kd,kmd->km', w, bank)
            if anchor_mask is not None:
                sims = sims.masked_fill(~anchor_mask.to(w.device).bool(), -1e9)
            closest_cos = sims.max(dim=-1)[0]
            stats["mean_closest_anchor_cos"] = float(closest_cos.mean().item())
            stats["min_closest_anchor_cos"] = float(closest_cos.min().item())
        if feature_deltas is not None:
            norms = feature_deltas.detach().float().norm(dim=-1)
            stats["mean_delta_norm"] = float(norms.mean().item())
            stats["max_delta_norm"] = float(norms.max().item())
        return stats



def pre_load_features(clip_model, loader):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    features, labels = [], []
    with torch.no_grad():
        for i, (images, target) in enumerate(tqdm(loader)):
            images, target = images.to(device), target.to(device)
            if device == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    image_features = clip_model.encode_image(images)
            else:
                image_features = clip_model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            features.append(image_features.float().cpu())
            labels.append(target.cpu())
        features, labels = torch.cat(features), torch.cat(labels)
    return features, labels


class Logger:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

    @staticmethod
    def info(msg):
        print(f"{Logger.OKCYAN}ℹ️ {msg}{Logger.ENDC}")

    @staticmethod
    def success(msg):
        print(f"\n{Logger.OKGREEN}{Logger.BOLD}✅ {msg}{Logger.ENDC}\n")
        
    @staticmethod
    def step(msg):
        print(f"\n{Logger.OKBLUE}{Logger.BOLD}🚀 {msg}{Logger.ENDC}")
        
    @staticmethod
    def metric(msg):
        print(f"{Logger.OKCYAN}📊 {msg}{Logger.ENDC}")

def compute_ordinal_metrics(preds, targets, cost_matrix=None):
    """
    Computes exact accuracy, mean cost penalty, MAE, MSE, and 1-off tolerance accuracy.
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()

    exact_acc = 100.0 * np.mean(preds == targets)
    mae = float(np.mean(np.abs(preds - targets)))
    mse = float(np.mean((preds - targets) ** 2))
    
    metrics = {
        "acc": exact_acc,
        "mae": mae,
        "mse": mse
    }

    if cost_matrix is not None:
        if isinstance(cost_matrix, torch.Tensor):
            cost_matrix = cost_matrix.cpu().numpy()
        sample_costs = cost_matrix[targets, preds]
        mean_cost = float(np.mean(sample_costs))
        # Tolerance accuracy: prediction is exact or within mild cost <= 1.0
        acc_tol = 100.0 * float(np.mean(sample_costs <= 1.0))
        metrics["mean_cost"] = mean_cost
        metrics["acc_tolerance_1off"] = acc_tol
    else:
        # Default 1-off accuracy
        acc_1off = 100.0 * np.mean(np.abs(preds - targets) <= 1)
        metrics["acc_tolerance_1off"] = float(acc_1off)

    return metrics


def save_run_info(args, zs_acc, final_train_acc, final_test_acc, train_time, extra_metrics=None):
    import os, json, datetime
    os.makedirs('visualizations', exist_ok=True)
    results_dict = {
        "zero_shot_test_acc": zs_acc,
        "final_train_acc": final_train_acc,
        "final_test_acc": final_test_acc,
        "training_time_seconds": train_time
    }
    if extra_metrics is not None:
        results_dict.update(extra_metrics)

    info = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "arguments": vars(args),
        "results": results_dict
    }
    with open('visualizations/run_summary.json', 'w') as f:
        json.dump(info, f, indent=4)

