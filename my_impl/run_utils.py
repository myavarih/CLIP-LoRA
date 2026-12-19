
import random
import argparse  
import numpy as np 
import torch

    

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_arguments():

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', default=1, type=int)
    # Dataset arguments
    parser.add_argument('--root_path', type=str, default='')
    parser.add_argument('--dataset', type=str, default='dtd')
    parser.add_argument('--shots', default=16, type=int)
    # Model arguments
    parser.add_argument('--backbone', default='ViT-B/16', type=str)
    parser.add_argument('--resize_mode', default='pad', choices=['pad', 'crop', 'direct'], help="Image resize mode: 'pad' (Option 2: square letterbox padding, zero cropping), 'crop' (legacy center/random crop), or 'direct' (stretch/squash)")
    parser.add_argument('--crop_scale', default='0.8', choices=['0.08', '0.5', '0.8'], help="RandomCropSquarePad lower scale bound when resize_mode='crop': '0.8' (default: 0.8 to 1.0, conservative crop), '0.5' (0.5 to 1.0, Tip-Adapter style), or '0.08' (0.08 to 1.0, standard CoOp/CLIP-LoRA)")
    # Augmentation arguments
    parser.add_argument('--vflip', default=True, action=argparse.BooleanOptionalAction, help='Enable random vertical flip augmentation (default: True, auto-disabled for stanford_cars)')
    parser.add_argument('--color_jitter', default=0.1, type=float, help='Factor for random ColorJitter (brightness, contrast, saturation, hue) (default: 0.1, 0 to disable)')
    parser.add_argument('--shift_px', default=5, type=int, help='Maximum pixel translation movement in each direction (default: 5, 0 to disable)')
    parser.add_argument('--noise_std', default=0.015, type=float, help='Standard deviation of additive Gaussian noise (default: 0.015, 0 to disable)')
    parser.add_argument('--sp_noise_amount', default=0.005, type=float, help='Fraction of pixels corrupted by Salt and Pepper impulse noise (default: 0.005, 0 to disable)')
    # Training arguments
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--n_iters', '--num_iter', '--num_iters', default=250, type=int, help='Number of iterations per shot (default: 250)')
    parser.add_argument('--batch_size', default=32, type=int)
    # LoRA arguments
    parser.add_argument('--position', type=str, default='all', choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'], help='where to put the LoRA modules')
    parser.add_argument('--encoder', type=str, choices=['text', 'vision', 'both'], default='both')
    parser.add_argument('--params', metavar='N', type=str, nargs='+', default=['q', 'k', 'v'], help='list of attention matrices where putting a LoRA') 
    parser.add_argument('--r', default=2, type=int, help='the rank of the low-rank matrices')
    parser.add_argument('--alpha', default=1.0, type=float, help='scaling (see LoRA paper)')
    parser.add_argument('--dropout_rate', default=0.25, type=float, help='dropout rate applied before the LoRA module')
    
    parser.add_argument('--save_path', default=None, help='path to save the lora modules after training, not saved if None')
    parser.add_argument('--filename', default='lora_weights', help='file name to save the lora weights (.pt extension will be added)')
    
    parser.add_argument('--eval_only', default=False, action='store_true', help='only evaluate the LoRA modules (save_path should not be None)')
    parser.add_argument('--clear_vis', default=False, action='store_true', help='delete old visualizations folder before running')
    
    # Method Selection
    parser.add_argument('--method', type=str, default='coop_lora', choices=['lora', 'coop_lora', 'coop_only', 'rt_lora', 'csc_lora', 'coop_csc', 'res_cls_lora', 'plain_lora_res_cls', 'mllm_feat_lora', 'template_feat_lora', 'res_only', 'coop_then_arl', 'clip_ast'], help='Training method: legacy LoRA, CoOp Text + Vision LoRA, CoOp Only, Residual-Template Dual-LoRA (rt_lora), Class-Specific Context (csc_lora), Plain LoRA with Residual Class Tokens (res_cls_lora), MLLM Feature-Space Residual + Vision LoRA (mllm_feat_lora), Template Feature-Space Residual + Vision LoRA (template_feat_lora), Residual-Only Classifier (res_only), Two-Stage CoOp->ARL (coop_then_arl), or CLIP-AST (clip_ast)')
    parser.add_argument('--ast_keep_ratio', type=float, default=0.1, help='Fraction of parameters kept trainable in CLIP-AST (default: 0.1)')
    parser.add_argument('--ast_warmup_iters', type=int, default=25, help='Warmup iterations before applying AST second-moment mask (default: 25)')
    parser.add_argument('--ast_update_freq', type=int, default=20, help='Iterations between AST mask updates (default: 20)')
    
    # Prompt Tuning & Multi-Prompt Anchor Arguments
    parser.add_argument('--n_ctx', type=int, default=4, help='Number of learnable context tokens M (default: 4)')
    parser.add_argument('--csc', default=False, action='store_true', help='Use Class-Specific Context (CSC) where each class learns its own context vectors separately')
    parser.add_argument('--csc_iters', '--n_iters_csc', type=int, default=None, help='Number of iterations per shot to train CSC prompt before freezing it (default: full n_iters)')
    parser.add_argument('--stage1_iters', type=int, default=100, help='Iterations per shot for Stage 1 CoOp warm-up in coop_then_arl (default: 100)')
    parser.add_argument('--prompt_pos', type=str, default='end', choices=['end', 'middle', 'front'], help='Class token position in prompt')
    parser.add_argument('--ctx_init', type=str, default='', help='Context token initialization text (e.g. "a photo of a")')
    parser.add_argument('--learn_class_tokens', default=False, action='store_true', help='Make class descriptor tokens learnable')
    parser.add_argument('--class_token_mode', type=str, default='residual', choices=['residual', 'full'], help='Class token learning mode: residual shift or full trainable embedding')
    parser.add_argument('--learn_template_tokens', default=True, action='store_true', help='Make template token embeddings learnable via residual (rt_lora)')
    parser.add_argument('--lr_class', type=float, default=1e-3, help='Learning rate for class residual tokens (default: 1e-3)')
    parser.add_argument('--lr_template', type=float, default=1e-4, help='Learning rate for template residual tokens (default: 1e-4)')
    parser.add_argument('--use_mllm_prompts', default=False, action='store_true', help='Use MLLM fine-grained prompt ensembles (UniFGVC CDV-Captioner)')
    parser.add_argument('--llm_prompts_path', type=str, default=None, help='Path to JSON file mapping classname -> list of LLM visual descriptions')
    parser.add_argument('--anchor_mode', type=str, default='mean', choices=['mean', 'min', 'softmin'], help='Anchor aggregation mode: mean (single centroid), min (hard closest prompt), or softmin (smooth closest prompt)')
    parser.add_argument('--anchor_temp', type=float, default=0.05, help='Temperature for softmin closest-anchor loss (default: 0.05)')
    parser.add_argument('--lr_prompt', type=float, default=1e-4, help='Learning rate for feature-space prompt residual delta_w (default: 1e-4)')
    
    # Evaluation & Diagnostics Arguments
    parser.add_argument('--split_mode', type=str, default='all', choices=['all', 'base_novel'], help='Evaluation split mode: all classes or 50/50 base_novel generalization split')
    parser.add_argument('--log_drift', default=False, action='store_true', help='Log prototype cosine drift, residual norms, and validation accuracy into run_summary.json')
    parser.add_argument('--skip_vis', default=False, action='store_true', help='Skip slow t-SNE/PCA/EigenCAM plotting during large sweeps')
    
    # Loss Arguments
    parser.add_argument('--base_loss', type=str, default='ce', choices=['ce', 'contrastive', 'sigmoid'], help='Base classification loss')
    parser.add_argument('--use_ordinal', default=False, action='store_true', help='Enable semantic / partial ordinal cost matrix loss')
    parser.add_argument('--ordinal_loss_type', type=str, default='expected_cost', choices=['expected_cost', 'soft_kl'], help='Ordinal loss type')
    parser.add_argument('--lambda_ord', type=float, default=1.0, help='Weight for ordinal cost loss (default: 1.0)')
    parser.add_argument('--use_promptsrc', default=False, action='store_true', help='Enable PromptSRC self-consistency and feature regularization')
    parser.add_argument('--lambda_src', type=float, default=1.0, help='Weight for PromptSRC loss')
    parser.add_argument('--src_temp', type=float, default=2.0, help='Distillation temperature for PromptSRC KL loss')
    parser.add_argument('--use_kgcoop', default=False, action='store_true', help='Enable kgCoOp knowledge-guided anchor consistency regularizer')
    parser.add_argument('--lambda_kg', type=float, default=2.0, help='Weight for kgCoOp anchor loss (default: 2.0)')
    parser.add_argument('--use_delta_reg', default=False, action='store_true', help='Enable explicit L2 regularization on class token residuals to anchor to zero-shot embeddings')
    parser.add_argument('--lambda_delta', type=float, default=1.0, help='Weight for class residual regularization loss (default: 1.0)')

    
    args = parser.parse_args()

    return args
    

        
