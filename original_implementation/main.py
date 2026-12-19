import torch
import torchvision.transforms as transforms
import clip
from datasets import build_dataset
from datasets.utils import build_data_loader

from utils import *
from run_utils import *
from lora import run_lora


class SquarePad(object):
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
    def __init__(self, size=(224, 224), scale=(0.8, 1.0), ratio=(3.0/4.0, 4.0/3.0), interpolation=transforms.InterpolationMode.BICUBIC, fill=0):
        self.size = size if isinstance(size, (tuple, list)) else (size, size)
        self.scale = scale
        self.ratio = ratio
        self.interpolation = interpolation
        self.pad = SquarePad(fill=fill)

    def __call__(self, img):
        import torchvision.transforms.functional as F
        from PIL import Image
        if not isinstance(img, Image.Image) and not torch.is_tensor(img):
            img = Image.fromarray(img)
        i, j, h, w = transforms.RandomResizedCrop.get_params(img, scale=self.scale, ratio=self.ratio)
        cropped = F.crop(img, i, j, h, w)
        padded = self.pad(cropped)
        return F.resize(padded, self.size, interpolation=self.interpolation)


class AddGaussianNoise(object):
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


def main():

    # Load config file
    args = get_arguments()
    
    set_random_seed(args.seed)
    
    # CLIP
    clip_model, preprocess = clip.load(args.backbone)
    clip_model = clip_model.float()
    clip_model.eval()
    logit_scale = 100

    # Prepare dataset
    print("Preparing dataset.")
        
    dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
    
    if args.dataset == 'imagenet':
        val_loader = torch.utils.data.DataLoader(dataset.val, batch_size=256, num_workers=8, shuffle=False, pin_memory=True)
        test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=256, num_workers=8, shuffle=False, pin_memory=True)
    else:
        val_loader = build_data_loader(data_source=dataset.val, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=8)
        test_loader = build_data_loader(data_source=dataset.test, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=8)
        
    train_loader = None
    if not args.eval_only:
        scale_presets = {
            '0.08': (0.08, 1.0),
            '0.5': (0.5, 1.0),
            '0.8': (0.8, 1.0),
        }
        crop_scale = scale_presets.get(str(args.crop_scale), (0.8, 1.0))
        aug_list = [
            transforms.Lambda(lambda img: img.convert('RGB')),
            RandomCropSquarePad(size=(224, 224), scale=crop_scale, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
        color_jitter = getattr(args, 'color_jitter', 0.1)
        if color_jitter > 0:
            aug_list.append(transforms.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
                hue=min(0.5, color_jitter / 2.0)
            ))
        aug_list.append(transforms.ToTensor())
        aug_list.append(AddGaussianNoise(std=0.015, p=0.5))
        aug_list.append(transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)))
        train_tranform = transforms.Compose(aug_list)
        
        if args.dataset == 'imagenet':
            dataset.train_x.transform = train_tranform
            train_loader = torch.utils.data.DataLoader(dataset.train_x, batch_size=args.batch_size, num_workers=8, shuffle=True, pin_memory=True)
        else:
            train_loader = build_data_loader(data_source=dataset.train_x, batch_size=args.batch_size, tfm=train_tranform, is_train=True, shuffle=True, num_workers=8)

    run_lora(args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader)

if __name__ == '__main__':
    main()