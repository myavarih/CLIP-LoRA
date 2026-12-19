"""
Unified Backbone Loader for OpenAI CLIP, OpenCLIP (e.g., SigLIP), and HuggingFace Hub (e.g., BiomedCLIP).
Exposes a consistent interface:
    model.encode_image(images)
    model.encode_text(tokens)
    model.tokenize(texts)
    model.logit_scale
    model.logit_bias  (None for CLIP/BiomedCLIP, Parameter for SigLIP)
    model.dtype
"""
import torch
import torch.nn as nn
import clip


def sanitize_backbone_name(name: str) -> str:
    return (
        name.replace("open_clip:", "")
        .replace("hf-hub:", "")
        .replace("/", "_")
        .replace(":", "_")
        .replace("-", "")
        .lower()
    )


class OpenCLIPWrapper(nn.Module):
    """Thin wrapper around an open_clip model exposing OpenAI CLIP-compatible methods."""

    def __init__(self, inner_model, tokenizer, is_siglip: bool = False):
        super().__init__()
        self.inner = inner_model
        self._tokenizer = tokenizer
        self.is_siglip = is_siglip
        # Expose standard attributes for LoRA injection & inspection
        self.visual = getattr(inner_model, "visual", None)
        self.transformer = getattr(inner_model, "transformer", None)
        self.text = getattr(inner_model, "text", None)

    @property
    def dtype(self):
        return next(self.inner.parameters()).dtype

    @property
    def logit_scale(self):
        if hasattr(self.inner, "logit_scale"):
            return self.inner.logit_scale
        return torch.tensor(4.605170186, device=next(self.inner.parameters()).device)

    @property
    def logit_bias(self):
        return getattr(self.inner, "logit_bias", None)

    def tokenize(self, texts):
        return self._tokenizer(texts)

    def encode_image(self, images):
        return self.inner.encode_image(images)

    def encode_text(self, tokens):
        return self.inner.encode_text(tokens)

    def forward(self, images, tokens):
        return self.inner(images, tokens)


def _extract_norm_stats(preprocess):
    """Extract (mean, std) from a torchvision Compose pipeline if present."""
    default_mean = (0.48145466, 0.4578275, 0.40821073)
    default_std = (0.26862954, 0.26130258, 0.27577711)
    transforms_list = getattr(preprocess, "transforms", None)
    if transforms_list is not None:
        for t in transforms_list:
            if hasattr(t, "mean") and hasattr(t, "std"):
                return tuple(t.mean), tuple(t.std)
    return default_mean, default_std


def load_backbone(backbone_name: str, resize_mode: str = "pad"):
    """
    Load either a local OpenAI CLIP backbone or an open_clip / hf-hub backbone.

    Supported formats:
      - OpenAI CLIP: 'ViT-B/16', 'ViT-B/32', 'ViT-L/14', 'RN50', ...
      - OpenCLIP:    'open_clip:<model_name>:<pretrained>' (e.g., 'open_clip:ViT-B-16-SigLIP:webli')
      - HF Hub:      'hf-hub:<org/repo>' (e.g., 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')

    Returns:
      (model, preprocess, meta)
    """
    is_open_clip = backbone_name.startswith("open_clip:") or backbone_name.startswith("hf-hub:")
    if not is_open_clip:
        model, preprocess = clip.load(backbone_name, resize_mode=resize_mode)
        model = model.float()
        model.eval()
        # Attach tokenizer helper for uniform downstream calls
        model.tokenize = lambda texts: clip.tokenize(texts, truncate=True)
        meta = {
            "is_open_clip": False,
            "is_siglip": False,
            "mean": (0.48145466, 0.4578275, 0.40821073),
            "std": (0.26862954, 0.26130258, 0.27577711),
            "input_size": 224,
        }
        return model, preprocess, meta

    try:
        import open_clip
    except ImportError as exc:
        raise ImportError(
            "open_clip_torch is required for SigLIP / BiomedCLIP backbones. "
            "Install it via: pip install open_clip_torch timm"
        ) from exc

    if backbone_name.startswith("open_clip:"):
        parts = backbone_name.split(":")
        model_arch = parts[1]
        pretrained = parts[2] if len(parts) > 2 else None
        inner_model, _, preprocess = open_clip.create_model_and_transforms(
            model_arch, pretrained=pretrained
        )
        tokenizer = open_clip.get_tokenizer(model_arch)
        is_siglip = "siglip" in model_arch.lower()
    else:
        # hf-hub:<repo_id>
        inner_model, _, preprocess = open_clip.create_model_and_transforms(backbone_name)
        tokenizer = open_clip.get_tokenizer(backbone_name)
        is_siglip = "siglip" in backbone_name.lower()

    inner_model = inner_model.float()
    inner_model.eval()
    wrapper = OpenCLIPWrapper(inner_model, tokenizer, is_siglip=is_siglip)
    mean, std = _extract_norm_stats(preprocess)
    meta = {
        "is_open_clip": True,
        "is_siglip": is_siglip,
        "mean": mean,
        "std": std,
        "input_size": 224,
    }
    return wrapper, preprocess, meta
