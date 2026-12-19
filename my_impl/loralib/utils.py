import os

import torch
import torch.nn as nn

from typing import Dict

from .layers import LoRALayer, PlainMultiheadAttentionLoRA, LinearLoRA


def sanitize_backbone_name(backbone: str) -> str:
    return (
        backbone.replace('open_clip:', '')
        .replace('hf-hub:', '')
        .replace('/', '')
        .replace(':', '_')
        .replace('-', '')
        .lower()
    )


def _resolve_block_indices(num_blocks: int, position: str):
    if position == 'all':
        return list(range(num_blocks))
    if position == 'top1' or position == 'top':
        return [num_blocks - 1]
    if position == 'top2':
        return list(range(max(0, num_blocks - 2), num_blocks))
    if position == 'top3':
        return list(range(max(0, num_blocks - 3), num_blocks))
    if position == 'half-up':
        return list(range(num_blocks // 2, num_blocks))
    if position == 'half-bottom':
        return list(range(0, num_blocks // 2))
    third = max(1, num_blocks // 3)
    if position == 'bottom':
        return list(range(0, third))
    if position == 'mid':
        return list(range(third, 2 * third))
    if position == 'up':
        return list(range(2 * third, num_blocks))
    return list(range(num_blocks))

INDEX_POSITIONS_TEXT = {
    'top1': [11],
    'top2': [10, 11],
    'top3': [9, 10, 11],
    'bottom': [0, 1, 2, 3],
    'mid': [4, 5, 6, 7],
    'up': [8, 9, 10, 11],
    'half-up': [6, 7, 8, 9, 10, 11],
    'half-bottom': [0, 1, 2, 3, 4, 5],
    'all': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]}


INDEX_POSITIONS_VISION = {
    'ViT-B/16': {
        'top': [11],
        'top3': [9, 10, 11],
        'bottom': [0, 1, 2, 3],
        'mid': [4, 5, 6, 7],
        'up': [8, 9, 10, 11],
        'half-up': [6, 7, 8, 9, 10, 11],
        'half-bottom': [0, 1, 2, 3, 4, 5],
        'all': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},
    'ViT-B/32': {
        'bottom': [0, 1, 2, 3],
        'mid': [4, 5, 6, 7],
        'up': [8, 9, 10, 11],
        'half-up': [6, 7, 8, 9, 10, 11],
        'half-bottom': [0, 1, 2, 3, 4, 5],
        'all': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]},

    'ViT-L/14': {
        'half-up': [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
        'half-bottom': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        'all': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]}
}


def mark_only_lora_as_trainable(model: nn.Module, bias: str = 'none') -> None:
    for n, p in model.named_parameters():
        if 'lora_' not in n:
            p.requires_grad = False
    if bias == 'none':
        return
    elif bias == 'all':
        for n, p in model.named_parameters():
            if 'bias' in n:
                p.requires_grad = True
    elif bias == 'lora_only':
        for m in model.modules():
            if isinstance(m, LoRALayer) and \
                    hasattr(m, 'bias') and \
                    m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError


def lora_state_dict(model: nn.Module, bias: str = 'none') -> Dict[str, torch.Tensor]:
    my_state_dict = model.state_dict()
    if bias == 'none':
        return {k: my_state_dict[k] for k in my_state_dict if 'lora_' in k}
    elif bias == 'all':
        return {k: my_state_dict[k] for k in my_state_dict if 'lora_' in k or 'bias' in k}
    elif bias == 'lora_only':
        to_return = {}
        for k in my_state_dict:
            if 'lora_' in k:
                to_return[k] = my_state_dict[k]
                bias_name = k.split('lora_')[0]+'bias'
                if bias_name in my_state_dict:
                    to_return[bias_name] = my_state_dict[bias_name]
        return to_return
    else:
        raise NotImplementedError


def get_lora_parameters(model, bias='none'):
    params = []
    for name, param in model.named_parameters():
        if bias == 'none':
            if 'lora_' in name:
                params.append(param)
        elif bias == 'all':
            if 'lora_' in name or 'bias' in name:
                params.append(param)
        elif bias == 'lora_only':
            if 'lora_' in name:
                params.append(param)
                bias_name = name.split('lora_')[0] + 'bias'
                if bias_name in model.state_dict():
                    bias_param = dict(model.named_parameters())[bias_name]
                    params.append(bias_param)
        else:
            raise NotImplementedError
    return params


def apply_lora(args, clip_model):
    list_lora_layers = []
    if args.encoder == 'text' or args.encoder == 'both':
        text_encoder = getattr(clip_model, 'transformer', None)
        if text_encoder is not None and hasattr(text_encoder, 'resblocks'):
            indices = INDEX_POSITIONS_TEXT.get(args.position, _resolve_block_indices(len(text_encoder.resblocks), args.position))
            for i, block in enumerate(text_encoder.resblocks):
                if i in indices:
                    for name, submodule in block.named_children():
                        if isinstance(submodule, nn.MultiheadAttention):
                            new_multi_head_lora = PlainMultiheadAttentionLoRA(
                                submodule, enable_lora=args.params, r=args.r, lora_alpha=args.alpha, dropout_rate=args.dropout_rate)
                            setattr(block, name, new_multi_head_lora)
                            list_lora_layers.append(new_multi_head_lora)
        elif getattr(clip_model, 'text', None) is not None:
            text_mod = clip_model.text
            # OpenCLIP standard text transformer (e.g. SigLIP text tower)
            if hasattr(text_mod, 'transformer') and hasattr(text_mod.transformer, 'resblocks'):
                resblocks = text_mod.transformer.resblocks
                indices = _resolve_block_indices(len(resblocks), args.position)
                for i, block in enumerate(resblocks):
                    if i in indices:
                        for name, submodule in block.named_children():
                            if isinstance(submodule, nn.MultiheadAttention):
                                new_mha = PlainMultiheadAttentionLoRA(
                                    submodule, enable_lora=args.params, r=args.r, lora_alpha=args.alpha, dropout_rate=args.dropout_rate)
                                setattr(block, name, new_mha)
                                list_lora_layers.append(new_mha)
            # HuggingFace BERT-style text encoder (e.g. BiomedCLIP PubMedBERT)
            elif hasattr(text_mod, 'transformer') and hasattr(text_mod.transformer, 'encoder') and hasattr(text_mod.transformer.encoder, 'layer'):
                layers = text_mod.transformer.encoder.layer
                indices = _resolve_block_indices(len(layers), args.position)
                proj_map = {'q': 'query', 'k': 'key', 'v': 'value'}
                for i, layer in enumerate(layers):
                    if i in indices and hasattr(layer, 'attention') and hasattr(layer.attention, 'self'):
                        attn_self = layer.attention.self
                        for p in args.params:
                            attr = proj_map.get(p)
                            if attr and hasattr(attn_self, attr) and isinstance(getattr(attn_self, attr), nn.Linear):
                                new_lin = LinearLoRA(getattr(attn_self, attr), r=args.r, lora_alpha=args.alpha, dropout_rate=args.dropout_rate)
                                setattr(attn_self, attr, new_lin)
                                list_lora_layers.append(new_lin)

    if args.encoder == 'vision' or args.encoder == 'both':
        visual = getattr(clip_model, 'visual', None)
        if visual is not None and hasattr(visual, 'transformer') and hasattr(visual.transformer, 'resblocks'):
            resblocks = visual.transformer.resblocks
            if args.backbone in INDEX_POSITIONS_VISION and args.position in INDEX_POSITIONS_VISION[args.backbone]:
                indices = INDEX_POSITIONS_VISION[args.backbone][args.position]
            else:
                indices = _resolve_block_indices(len(resblocks), args.position)
            for i, block in enumerate(resblocks):
                if i in indices:
                    for name, submodule in block.named_children():
                        if isinstance(submodule, nn.MultiheadAttention):
                            new_multi_head_lora = PlainMultiheadAttentionLoRA(
                                submodule, enable_lora=args.params, r=args.r, lora_alpha=args.alpha, dropout_rate=args.dropout_rate)
                            setattr(block, name, new_multi_head_lora)
                            list_lora_layers.append(new_multi_head_lora)
        elif visual is not None and hasattr(visual, 'trunk') and hasattr(visual.trunk, 'blocks'):
            # timm VisionTransformer (SigLIP, BiomedCLIP)
            blocks = visual.trunk.blocks
            indices = _resolve_block_indices(len(blocks), args.position)
            for i, block in enumerate(blocks):
                if i in indices and hasattr(block, 'attn'):
                    attn = block.attn
                    if hasattr(attn, 'qkv') and isinstance(attn.qkv, nn.Linear) and any(p in args.params for p in ['q', 'k', 'v']):
                        new_qkv = LinearLoRA(attn.qkv, r=args.r, lora_alpha=args.alpha, dropout_rate=args.dropout_rate)
                        attn.qkv = new_qkv
                        list_lora_layers.append(new_qkv)
                    if 'o' in args.params and hasattr(attn, 'proj') and isinstance(attn.proj, nn.Linear):
                        new_proj = LinearLoRA(attn.proj, r=args.r, lora_alpha=args.alpha, dropout_rate=args.dropout_rate)
                        attn.proj = new_proj
                        list_lora_layers.append(new_proj)
    return list_lora_layers


def save_lora(args, list_lora_layers, filename=None):
    weights = {}
    for i, layer in enumerate(list_lora_layers):
        layer_weights = {}
        if isinstance(layer, LinearLoRA):
            layer_weights['linear'] = {
                'w_lora_A': layer.w_lora_A.data.cpu(),
                'w_lora_B': layer.w_lora_B.data.cpu(),
            }
        else:
            if 'q' in args.params and hasattr(layer, 'q_proj'):
                layer_weights['q_proj'] = {
                    'w_lora_A': layer.q_proj.w_lora_A.data.cpu(),
                    'w_lora_B': layer.q_proj.w_lora_B.data.cpu()
                }
            if 'k' in args.params and hasattr(layer, 'k_proj'):
                layer_weights['k_proj'] = {
                    'w_lora_A': layer.k_proj.w_lora_A.data.cpu(),
                    'w_lora_B': layer.k_proj.w_lora_B.data.cpu()
                }
            if 'v' in args.params and hasattr(layer, 'v_proj'):
                layer_weights['v_proj'] = {
                    'w_lora_A': layer.v_proj.w_lora_A.data.cpu(),
                    'w_lora_B': layer.v_proj.w_lora_B.data.cpu()
                }
            if 'o' in args.params and hasattr(layer, 'proj'):
                layer_weights['proj'] = {
                    'w_lora_A': layer.proj.w_lora_A.data.cpu(),
                    'w_lora_B': layer.proj.w_lora_B.data.cpu()
                }

        weights[f'layer_{i}'] = layer_weights

    metadata = {
        'r': args.r,
        'alpha': args.alpha,
        'encoder': args.encoder,
        'params': args.params,
        'position': args.position
    }

    save_data = {
        'weights': weights,
        'metadata': metadata
    }

    backbone = sanitize_backbone_name(args.backbone)
    save_dir = f'{args.save_path}/{backbone}/{args.dataset}/{args.shots}shots/seed{args.seed}'
    os.makedirs(save_dir, exist_ok=True)

    if filename is None:
        filename = args.filename
    save_path = f'{save_dir}/{filename}.pt'
    torch.save(save_data, save_path)
    print(f'LoRA weights saved to {save_path}')


def load_lora(args, list_lora_layers, filename=None):
    backbone = sanitize_backbone_name(args.backbone)
    if filename is None:
        filename = args.filename
    load_path = f'{args.save_path}/{backbone}/{args.dataset}/{args.shots}shots/seed{args.seed}/{filename}.pt'

    if not os.path.exists(load_path):
        raise FileNotFoundError(f'File {load_path} does not exist.')

    loaded_data = torch.load(load_path, map_location='cpu')

    metadata = loaded_data['metadata']
    if metadata['r'] != args.r:
        raise ValueError(
            f"r mismatch: expected {args.r}, found {metadata['r']}")
    if metadata['alpha'] != args.alpha:
        raise ValueError(
            f"alpha mismatch: expected {args.alpha}, found {metadata['alpha']}")
    if metadata['encoder'] != args.encoder:
        raise ValueError(
            f"Encoder mismatch: expected {args.encoder}, found {metadata['encoder']}")
    if metadata['params'] != args.params:
        raise ValueError(
            f"Params mismatch: expected {args.params}, found {metadata['params']}")
    if metadata['position'] != args.position:
        raise ValueError(
            f"Position mismatch: expected {args.position}, found {metadata['position']}")

    weights = loaded_data['weights']
    for i, layer in enumerate(list_lora_layers):
        layer_weights = weights[f'layer_{i}']
        if isinstance(layer, LinearLoRA) and 'linear' in layer_weights:
            layer.w_lora_A.data.copy_(layer_weights['linear']['w_lora_A'].to(layer.w_lora_A.device))
            layer.w_lora_B.data.copy_(layer_weights['linear']['w_lora_B'].to(layer.w_lora_B.device))
            continue
        if 'q' in args.params and 'q_proj' in layer_weights:
            layer.q_proj.w_lora_A.data.copy_(
                layer_weights['q_proj']['w_lora_A'].to(layer.q_proj.w_lora_A.device))
            layer.q_proj.w_lora_B.data.copy_(
                layer_weights['q_proj']['w_lora_B'].to(layer.q_proj.w_lora_B.device))
        if 'k' in args.params and 'k_proj' in layer_weights:
            layer.k_proj.w_lora_A.data.copy_(
                layer_weights['k_proj']['w_lora_A'].to(layer.k_proj.w_lora_A.device))
            layer.k_proj.w_lora_B.data.copy_(
                layer_weights['k_proj']['w_lora_B'].to(layer.k_proj.w_lora_B.device))
        if 'v' in args.params and 'v_proj' in layer_weights:
            layer.v_proj.w_lora_A.data.copy_(
                layer_weights['v_proj']['w_lora_A'].to(layer.v_proj.w_lora_A.device))
            layer.v_proj.w_lora_B.data.copy_(
                layer_weights['v_proj']['w_lora_B'].to(layer.v_proj.w_lora_B.device))
        if 'o' in args.params and 'proj' in layer_weights:
            layer.proj.w_lora_A.data.copy_(layer_weights['proj']['w_lora_A'].to(layer.proj.w_lora_A.device))
            layer.proj.w_lora_B.data.copy_(layer_weights['proj']['w_lora_B'].to(layer.proj.w_lora_B.device))

    print(f'LoRA weights loaded from {load_path}')
