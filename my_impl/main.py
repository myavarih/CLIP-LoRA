import torch
import torchvision.transforms as transforms
import clip
from datasets import build_dataset
from datasets.utils import build_data_loader, apply_base_novel_split

import os
import shutil
from utils import Logger
from run_utils import get_arguments, set_random_seed
from backbone_loader import load_backbone
from lora import run_lora
from train_coop import run_coop_lora
from clip_ast import run_clip_ast


def main():

    # Load config file
    args = get_arguments()
    
    if args.clear_vis:
        if os.path.exists('visualizations'):
            Logger.info("Clearing old visualizations directory...")
            shutil.rmtree('visualizations')
    
    set_random_seed(args.seed)
    
    # Backbone (OpenAI CLIP, SigLIP via open_clip, or BiomedCLIP via hf-hub)
    clip_model, preprocess, backbone_meta = load_backbone(args.backbone, resize_mode=args.resize_mode)
    logit_scale = 100

    # Prepare dataset
    Logger.step("Preparing dataset.")
        
    dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)

    novel_test_loader = None
    novel_classnames = None
    if getattr(args, 'split_mode', 'all') == 'base_novel':
        Logger.step("Applying deterministic 50/50 Base-to-Novel class split...")
        novel_test_src, novel_classnames = apply_base_novel_split(dataset)
        Logger.info(f"Base classes: {len(dataset.classnames)} | Novel classes: {len(novel_classnames)}")
    else:
        novel_test_src = None
    
    num_workers = min(4, os.cpu_count() if os.cpu_count() else 4)
    if args.dataset == 'imagenet':
        val_loader = torch.utils.data.DataLoader(dataset.val, batch_size=args.batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
        test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=args.batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
        if novel_test_src is not None:
            novel_test_loader = torch.utils.data.DataLoader(novel_test_src, batch_size=args.batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
    else:
        val_loader = build_data_loader(data_source=dataset.val, batch_size=args.batch_size, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers)
        test_loader = build_data_loader(data_source=dataset.test, batch_size=args.batch_size, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers)
        if novel_test_src is not None:
            novel_test_loader = build_data_loader(data_source=novel_test_src, batch_size=args.batch_size, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers)
        
    train_loader = None
    if not args.eval_only:
        aug_list = [transforms.Lambda(lambda img: img.convert('RGB'))]

        if args.resize_mode == 'crop':
            scale_presets = {
                '0.08': (0.08, 1.0),
                '0.5': (0.5, 1.0),
                '0.8': (0.8, 1.0),
            }
            crop_scale = scale_presets.get(str(args.crop_scale), (0.8, 1.0))
            Logger.info(f"Using RandomCropSquarePad with scale range: {crop_scale}")
            aug_list.append(clip.RandomCropSquarePad(size=(224, 224), scale=crop_scale, interpolation=transforms.InterpolationMode.BICUBIC))
        elif args.resize_mode == 'pad':
            aug_list.append(clip.SquarePad())
            aug_list.append(transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC))
        elif args.resize_mode == 'direct':
            aug_list.append(transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC))

        # Horizontal flip
        aug_list.append(transforms.RandomHorizontalFlip(p=0.5))

        # Vertical flip (natural for agricultural/unoriented objects, auto-skipped for cars)
        if getattr(args, 'vflip', True) and args.dataset not in ['stanford_cars', 'cars']:
            aug_list.append(transforms.RandomVerticalFlip(p=0.5))

        # Color shift (ColorJitter: brightness, contrast, saturation, hue)
        color_jitter = getattr(args, 'color_jitter', 0.1)
        if color_jitter > 0:
            aug_list.append(transforms.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
                hue=min(0.5, color_jitter / 2.0)
            ))

        # Slight translation movement (~5px, only when not already cropping)
        shift_px = getattr(args, 'shift_px', 5)
        if shift_px > 0 and args.resize_mode != 'crop':
            max_trans = shift_px / 224.0
            aug_list.append(transforms.RandomAffine(
                degrees=0,
                translate=(max_trans, max_trans),
                interpolation=transforms.InterpolationMode.BICUBIC,
                fill=0
            ))

        aug_list.append(transforms.ToTensor())

        # Subtle Gaussian noise
        noise_std = getattr(args, 'noise_std', 0.015)
        if noise_std > 0:
            aug_list.append(clip.AddGaussianNoise(std=noise_std, p=0.5))

        # Salt and Pepper impulse noise
        sp_amount = getattr(args, 'sp_noise_amount', 0.005)
        if sp_amount > 0:
            aug_list.append(clip.AddSaltAndPepperNoise(amount=sp_amount, p=0.5))

        aug_list.append(transforms.Normalize(mean=backbone_meta['mean'], std=backbone_meta['std']))
        train_tranform = transforms.Compose(aug_list)
        
        train_generator = torch.Generator()
        train_generator.manual_seed(args.seed)

        if args.dataset == 'imagenet':
            if hasattr(dataset.train_x, 'base_ds'):
                dataset.train_x.base_ds.transform = train_tranform
            else:
                dataset.train_x.transform = train_tranform
            train_loader = torch.utils.data.DataLoader(dataset.train_x, batch_size=args.batch_size, num_workers=num_workers, shuffle=True, pin_memory=True, generator=train_generator)
            train_eval_loader = torch.utils.data.DataLoader(dataset.train_x, batch_size=args.batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
        else:
            train_loader = build_data_loader(data_source=dataset.train_x, batch_size=args.batch_size, tfm=train_tranform, is_train=True, shuffle=True, num_workers=num_workers, generator=train_generator)
            train_eval_loader = build_data_loader(data_source=dataset.train_x, batch_size=args.batch_size, is_train=False, tfm=preprocess, shuffle=False, num_workers=num_workers)
    else:
        train_eval_loader = None

    if args.method == 'clip_ast':
        run_clip_ast(
            args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader,
            train_eval_loader=train_eval_loader,
            novel_test_loader=novel_test_loader,
            novel_classnames=novel_classnames,
        )
    elif args.method in ['coop_lora', 'coop_only', 'rt_lora', 'csc_lora', 'coop_csc', 'res_cls_lora', 'plain_lora_res_cls', 'mllm_feat_lora', 'template_feat_lora', 'res_only', 'coop_then_arl']:
        run_coop_lora(
            args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader,
            train_eval_loader=train_eval_loader,
            novel_test_loader=novel_test_loader,
            novel_classnames=novel_classnames,
        )
    else:
        run_lora(
            args, clip_model, logit_scale, dataset, train_loader, val_loader, test_loader,
            train_eval_loader=train_eval_loader,
            novel_test_loader=novel_test_loader,
            novel_classnames=novel_classnames,
        )

if __name__ == '__main__':
    main()