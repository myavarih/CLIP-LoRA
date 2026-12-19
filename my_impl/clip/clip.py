import hashlib
import os
import urllib
import warnings
from typing import Any, Union, List

import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from tqdm import tqdm

from .model import build_model
from transformers import CLIPTokenizerFast as _CLIPTokenizerFast

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

__all__ = ["available_models", "load", "tokenize", "SquarePad", "RandomCropSquarePad", "AddGaussianNoise", "AddSaltAndPepperNoise"]
try:
    _tokenizer = _CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
except Exception:
    _tokenizer = _CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")

_MODELS = {
    "RN50": "https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt",
    "RN101": "https://openaipublic.azureedge.net/clip/models/8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94fab599/RN101.pt",
    "RN50x4": "https://openaipublic.azureedge.net/clip/models/7e526bd135e493cef0776de27d5f42653e6b4c8bf9e0f653bb11773263205fdd/RN50x4.pt",
    "RN50x16": "https://openaipublic.azureedge.net/clip/models/52378b407f34354e150460fe41077663dd5b39c54cd0bfd2b27167a4a06ec9aa/RN50x16.pt",
    "ViT-B/32": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
    "ViT-B/16": "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
"ViT-L/14": "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
}


def _download(url: str, root: str):
    os.makedirs(root, exist_ok=True)
    filename = os.path.basename(url)

    expected_sha256 = url.split("/")[-2]
    download_target = os.path.join(root, filename)

    if os.path.exists(download_target) and not os.path.isfile(download_target):
        raise RuntimeError(f"{download_target} exists and is not a regular file")

    if os.path.isfile(download_target):
        if hashlib.sha256(open(download_target, "rb").read()).hexdigest() == expected_sha256:
            return download_target
        else:
            warnings.warn(f"{download_target} exists, but the SHA256 checksum does not match; re-downloading the file")

    with urllib.request.urlopen(url) as source, open(download_target, "wb") as output:
        with tqdm(total=int(source.info().get("Content-Length")), ncols=80, unit='iB', unit_scale=True, unit_divisor=1024) as loop:
            while True:
                buffer = source.read(8192)
                if not buffer:
                    break

                output.write(buffer)
                loop.update(len(buffer))

    if hashlib.sha256(open(download_target, "rb").read()).hexdigest() != expected_sha256:
        raise RuntimeError(f"Model has been downloaded but the SHA256 checksum does not not match")

    return download_target


def _convert_image_to_rgb(image):
    return image.convert("RGB")


class SquarePad(object):
    """
    Pads an image to a square shape (max(W, H) x max(W, H))
    preserving original aspect ratio and eliminating any cropping.
    """
    def __init__(self, fill=0, padding_mode='constant'):
        self.fill = fill
        self.padding_mode = padding_mode

    def __call__(self, image):
        import torchvision.transforms.functional as F
        if isinstance(image, torch.Tensor):
            h, w = image.shape[-2:]
        else:
            w, h = image.size
        max_wh = max(w, h)
        hp = (max_wh - w) // 2
        vp = (max_wh - h) // 2
        padding = (hp, vp, max_wh - w - hp, max_wh - h - vp)
        return F.pad(image, padding, fill=self.fill, padding_mode=self.padding_mode)


class RandomCropSquarePad(object):
    """
    Randomly crops an image according to area scale range (scale_min, scale_max),
    pads the cropped patch symmetrically to a square to preserve its natural aspect ratio
    without stretching/squashing distortion, and resizes it to target resolution.
    """
    def __init__(self, size=(224, 224), scale=(0.8, 1.0), ratio=(3.0/4.0, 4.0/3.0), interpolation=BICUBIC, fill=0):
        self.size = size if isinstance(size, (tuple, list)) else (size, size)
        self.scale = scale
        self.ratio = ratio
        self.interpolation = interpolation
        self.pad = SquarePad(fill=fill)

    def __call__(self, img):
        import torchvision.transforms.functional as F
        from torchvision.transforms import RandomResizedCrop
        if not isinstance(img, Image.Image) and not torch.is_tensor(img):
            img = Image.fromarray(img)
        i, j, h, w = RandomResizedCrop.get_params(img, scale=self.scale, ratio=self.ratio)
        cropped = F.crop(img, i, j, h, w)
        padded = self.pad(cropped)
        return F.resize(padded, self.size, interpolation=self.interpolation)

    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size}, scale={self.scale}, ratio={self.ratio}, interpolation={self.interpolation})"


class AddGaussianNoise(object):
    """
    Adds zero-mean Gaussian noise to a tensor in [0, 1] range,
    clamped to maintain valid pixel values.
    """
    def __init__(self, mean=0.0, std=0.015, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.is_tensor(tensor) and self.std > 0:
            if torch.rand(1).item() < self.p:
                noise = torch.randn_like(tensor) * self.std + self.mean
                return torch.clamp(tensor + noise, 0.0, 1.0)
        return tensor

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std}, p={self.p})"


class AddSaltAndPepperNoise(object):
    """
    Adds Salt and Pepper (impulse) noise to a tensor in [0, 1] range.
    Randomly sets a small fraction of pixels to 0 (pepper) or 1 (salt).
    """
    def __init__(self, amount=0.005, salt_ratio=0.5, p=0.5):
        self.amount = amount          # Fraction of pixels to corrupt
        self.salt_ratio = salt_ratio  # Ratio of salt vs pepper
        self.p = p                    # Probability of applying to an image

    def __call__(self, tensor):
        if not torch.is_tensor(tensor) or self.amount <= 0 or torch.rand(1).item() >= self.p:
            return tensor

        tensor = tensor.clone()
        c, h, w = tensor.shape[-3:]
        rand_matrix = torch.rand(h, w, device=tensor.device)
        salt_mask = rand_matrix < (self.amount * self.salt_ratio)
        pepper_mask = (rand_matrix >= (self.amount * self.salt_ratio)) & (rand_matrix < self.amount)

        tensor[..., :, salt_mask] = 1.0
        tensor[..., :, pepper_mask] = 0.0
        return tensor

    def __repr__(self):
        return f"{self.__class__.__name__}(amount={self.amount}, salt_ratio={self.salt_ratio}, p={self.p})"


def _transform(n_px, mode='pad'):
    if mode == 'crop':
        return Compose([
            Resize(n_px, interpolation=BICUBIC),
            CenterCrop(n_px),
            _convert_image_to_rgb,
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
    elif mode == 'direct':
        return Compose([
            _convert_image_to_rgb,
            Resize((n_px, n_px), interpolation=BICUBIC),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
    else:  # 'pad' (Option 2 - default: letterbox padding to square, zero cropping)
        return Compose([
            _convert_image_to_rgb,
            SquarePad(),
            Resize((n_px, n_px), interpolation=BICUBIC),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])


def available_models() -> List[str]:
    """Returns the names of available CLIP models"""
    return list(_MODELS.keys())


def load(name: str, device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu", jit: bool = False, download_root: str = None, resize_mode: str = 'pad'):
    """Load a CLIP model

    Parameters
    ----------
    name : str
        A model name listed by `clip.available_models()`, or the path to a model checkpoint containing the state_dict

    device : Union[str, torch.device]
        The device to put the loaded model

    jit : bool
        Whether to load the optimized JIT model or more hackable non-JIT model (default).

    download_root: str
        path to download the model files; by default, it uses "~/.cache/clip"

    resize_mode: str
        Image resize mode: 'pad' (Option 2: letterbox to square, zero cropping), 'crop' (legacy center crop), or 'direct' (stretch/squash)

    Returns
    -------
    model : torch.nn.Module
        The CLIP model

    preprocess : Callable[[PIL.Image], torch.Tensor]
        A torchvision transform that converts a PIL image into a tensor that the returned model can take as its input
    """
    if name in _MODELS:
        model_path = _download(_MODELS[name], download_root or os.path.expanduser("~/.cache/clip"))
    elif os.path.isfile(name):
        model_path = name
    else:
        raise RuntimeError(f"Model {name} not found; available models = {available_models()}")

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location=device if jit else "cpu").eval()
        state_dict = None
    except RuntimeError:
        # loading saved state dict
        if jit:
            warnings.warn(f"File {model_path} is not a JIT archive. Loading as a state dict instead")
            jit = False
        state_dict = torch.load(model_path, map_location="cpu")

    if not jit:
        model = build_model(state_dict or model.state_dict()).to(device)
        if str(device) == "cpu":
            model.float()
        return model, _transform(model.visual.input_resolution, mode=resize_mode)

    # patch the device names
    device_holder = torch.jit.trace(lambda: torch.ones([]).to(torch.device(device)), example_inputs=[])
    device_node = [n for n in device_holder.graph.findAllNodes("prim::Constant") if "Device" in repr(n)][-1]

    def patch_device(module):
        try:
            graphs = [module.graph] if hasattr(module, "graph") else []
        except RuntimeError:
            graphs = []

        if hasattr(module, "forward1"):
            graphs.append(module.forward1.graph)

        for graph in graphs:
            for node in graph.findAllNodes("prim::Constant"):
                if "value" in node.attributeNames() and str(node["value"]).startswith("cuda"):
                    node.copyAttributes(device_node)

    model.apply(patch_device)
    patch_device(model.encode_image)
    patch_device(model.encode_text)

    # patch dtype to float32 on CPU
    if str(device) == "cpu":
        float_holder = torch.jit.trace(lambda: torch.ones([]).float(), example_inputs=[])
        float_input = list(float_holder.graph.findNode("aten::to").inputs())[1]
        float_node = float_input.node()

        def patch_float(module):
            try:
                graphs = [module.graph] if hasattr(module, "graph") else []
            except RuntimeError:
                graphs = []

            if hasattr(module, "forward1"):
                graphs.append(module.forward1.graph)

            for graph in graphs:
                for node in graph.findAllNodes("aten::to"):
                    inputs = list(node.inputs())
                    for i in [1, 2]:  # dtype can be the second or third argument to aten::to()
                        if inputs[i].node()["value"] == 5:
                            inputs[i].node().copyAttributes(float_node)

        model.apply(patch_float)
        patch_float(model.encode_image)
        patch_float(model.encode_text)

        model.float()

    return model, _transform(model.input_resolution.item(), mode=resize_mode)


def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> torch.LongTensor:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length]
    """
    if isinstance(texts, str):
        texts = [texts]

    enc = _tokenizer(texts, padding=False, truncation=truncate, max_length=context_length if truncate else None)
    result = torch.zeros(len(texts), context_length, dtype=torch.long)

    for i, ids in enumerate(enc["input_ids"]):
        if len(ids) > context_length:
            if truncate:
                ids = ids[:context_length]
                ids[-1] = _tokenizer.eos_token_id
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(ids)] = torch.tensor(ids)

    return result
