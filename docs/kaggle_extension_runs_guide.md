# Kaggle Execution Guide: ARL Paper Extension Runs

This guide provides copy-pasteable Kaggle notebook cells for the full ARL extension campaign. Runs are split into **Part I (Runnable Immediately on Current `my_impl/`)** and **Part II (Queued for Updated `my_impl/` v2)**.

> **Companion Plan:** See [extension_improvements_plan.md](file:///home/emmwhy/Projects/CV_Lab/CLIP-LoRA/docs/extension_improvements_plan.md) for the rationale and experimental matrix.

---

## 0. Standard Kaggle Setup Cell (Paste at Top of Every Notebook)

```python
# [Cell 1: Environment & Workspace Initialization]
!pip install -q ftfy regex tqdm scikit-learn open_clip_torch timm

import os, zipfile

for candidate in ["/kaggle/input/my_impl.zip", "/kaggle/working/my_impl.zip"]:
    if os.path.exists(candidate):
        with zipfile.ZipFile(candidate, "r") as zf:
            zf.extractall("/kaggle/working/")
        print(f"✅ Unpacked {candidate}")
        break
else:
    assert os.path.isdir("/kaggle/working/my_impl"), "Upload my_impl.zip first!"
    print("✅ /kaggle/working/my_impl already present.")

os.makedirs("/kaggle/working/data", exist_ok=True)
os.makedirs("/kaggle/working/experiments_output", exist_ok=True)
os.makedirs("/kaggle/working/checkpoints", exist_ok=True)
```

### Dataset Setup Quick Reference
Run the matching setup script for whichever dataset is attached to the Kaggle notebook:
```bash
# Public 11:
bash /kaggle/working/my_impl/setup_fgvc.sh
bash /kaggle/working/my_impl/setup_dtd.sh
bash /kaggle/working/my_impl/setup_eurosat.sh
bash /kaggle/working/my_impl/setup_oxford_flowers.sh
bash /kaggle/working/my_impl/setup_food101.sh
bash /kaggle/working/my_impl/setup_oxford_pets.sh
bash /kaggle/working/my_impl/setup_caltech101.sh
bash /kaggle/working/my_impl/setup_sun397.sh
bash /kaggle/working/my_impl/setup_ucf101.sh
bash /kaggle/working/my_impl/setup_imagenet.sh
python /kaggle/working/my_impl/setup_stanford_cars.py

# Medical (already implemented):
python /kaggle/working/my_impl/setup_ham10000.py
python /kaggle/working/my_impl/setup_bloodmnist.py
python /kaggle/working/my_impl/setup_pathmnist.py
```

**Orientation Policy Reminder:**
- `--no-vflip` (Mandatory): `fgvc`, `stanford_cars`, `oxford_pets`, `food101`, `caltech101`, `sun397`, `ucf101`, `imagenet`
- `--vflip` (Allowed): `dtd`, `eurosat`, `oxford_flowers`, `ham10000`, `bloodmnist`, `pathmnist`

---

# PART I — Runnable NOW (Current `my_impl/` Codebase)

You can launch all cells in Part I immediately on Kaggle without waiting for code updates.

---

## Phase 1A: Complete Missing Legacy Runs (3 Quick Runs)

### 1. Missing `ablation_lora_crop05_eurosat` (Vision-LoRA Only)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset eurosat \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method lora \
    --encoder vision \
    --r 2 --alpha 1.0 --lr 2e-4 \
    --resize_mode crop --crop_scale 0.5 --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_lora_crop05_eurosat \
    --checkpoints_dir checkpoints/ablation_lora_crop05_eurosat
```

### 2. Remaining ImageNet-1k 32-Shot Seeds (`32` and `33`)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset imagenet \
    --shots 32 \
    --seed 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 --alpha 1.0 \
    --use_kgcoop --lambda_kg 10.0 \
    --lr 2e-4 --lr_prompt 2e-4 \
    --resize_mode crop --crop_scale 0.5 --no-vflip \
    --batch_size 32 \
    --output_dir experiments_output/run6_template_feat_lora_kg10_crop05_imagenet \
    --checkpoints_dir checkpoints/run6_template_feat_lora_kg10_crop05_imagenet
```

---

## Phase 1B: Matched-Protocol Dual-Tower CLIP-LoRA (All 11 Public Datasets)

This is the **#1 highest-priority ablation** from the paper review: reproducing Dual-Tower CLIP-LoRA (`--method lora --encoder both`) under the **exact same seeds (`31 32 33`), support splits, and augmentations** as ARL.

Run **both** regimes on each dataset:
1. **Matched ARL Augmentation (`crop 0.5` + default jitter/noise)** — directly pairs with our existing Run 6 ARL numbers.
2. **Clean Literature Augmentation (`crop 0.08`, zero jitter/noise/shift)** — run for BOTH Dual-LoRA and ARL to completely eliminate augmentation confounding.

### Template Cell — Swap `DATASET` and `VFLIP_FLAG` per Notebook
```bash
%%bash
DATASET="fgvc"          # fgvc | dtd | eurosat | oxford_flowers | food101 | oxford_pets | caltech101 | stanford_cars | sun397 | ucf101 | imagenet
VFLIP_FLAG="--no-vflip" # use --vflip for dtd, eurosat, oxford_flowers

# (1) Matched Dual-Tower CLIP-LoRA under ARL Augmentation (Crop 0.5)
python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset "$DATASET" \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method lora \
    --encoder both \
    --r 2 --alpha 1.0 --lr 2e-4 \
    --resize_mode crop --crop_scale 0.5 $VFLIP_FLAG \
    --batch_size 32 \
    --output_dir "experiments_output/matched_duallora_crop05_${DATASET}" \
    --checkpoints_dir "checkpoints/matched_duallora_crop05_${DATASET}"

# (2) Clean Literature Augmentation (Crop 0.08, NO jitter/noise/shift): Dual-Tower CLIP-LoRA
python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset "$DATASET" \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method lora \
    --encoder both \
    --r 2 --alpha 1.0 --lr 2e-4 \
    --resize_mode crop --crop_scale 0.08 --no-vflip \
    --color_jitter 0 --shift_px 0 --noise_std 0 --sp_noise_amount 0 \
    --batch_size 32 \
    --output_dir "experiments_output/clean_lit_duallora_${DATASET}" \
    --checkpoints_dir "checkpoints/clean_lit_duallora_${DATASET}"

# (3) Clean Literature Augmentation (Crop 0.08, NO jitter/noise/shift): ARL (lambda_kg = 10.0)
python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset "$DATASET" \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 --alpha 1.0 \
    --use_kgcoop --lambda_kg 10.0 \
    --lr 2e-4 --lr_prompt 2e-4 \
    --resize_mode crop --crop_scale 0.08 --no-vflip \
    --color_jitter 0 --shift_px 0 --noise_std 0 --sp_noise_amount 0 \
    --batch_size 32 \
    --output_dir "experiments_output/clean_lit_arl_kg10_${DATASET}" \
    --checkpoints_dir "checkpoints/clean_lit_arl_kg10_${DATASET}"
```

> **Tip for ImageNet-1k / SUN397:** Split the 3 commands into separate Kaggle notebooks (or split shots `1 2 4 8` and `16`) so each notebook finishes well under the 12-hour Kaggle session cap.

---

## Phase 1C: $\lambda_{\text{kg}}$ Sensitivity Sweep on High-Zero-Shot Motivating Datasets

Tests $\lambda_{\text{kg}} \in \{0.0, 2.0, 5.0, 10.0, 15.0\}$ on **Food-101** and **Oxford-Pets** (where zero-shot accuracy is high and prototype drift is most damaging).

```bash
%%bash
for DATASET in food101 oxford_pets; do
  for LAM in 0.0 2.0 5.0 10.0 15.0; do
    LAM_TAG=$(echo "$LAM" | sed 's/\.0//')
    python /kaggle/working/my_impl/run_experiments.py \
        --root_path /kaggle/working/data \
        --dataset "$DATASET" \
        --shots 1 2 4 8 16 \
        --seed 31 32 33 \
        --method template_feat_lora \
        --encoder vision \
        --r 2 --alpha 1.0 \
        --use_kgcoop --lambda_kg "$LAM" \
        --lr 2e-4 --lr_prompt 2e-4 \
        --resize_mode crop --crop_scale 0.5 --no-vflip \
        --batch_size 32 \
        --output_dir "experiments_output/ablation_run6_crop05_kg${LAM_TAG}_${DATASET}" \
        --checkpoints_dir "checkpoints/ablation_run6_crop05_kg${LAM_TAG}_${DATASET}"
  done
done
```

---

## Phase 1D: Matched Dual-Tower CLIP-LoRA on Existing Medical Datasets (OpenAI CLIP)

Establishes a matched OpenAI CLIP Dual-Tower LoRA baseline on `ham10000`, `bloodmnist`, and `pathmnist` to pair with our existing Run 6 medical results.

```bash
%%bash
for DATASET in ham10000 bloodmnist pathmnist; do
  python /kaggle/working/my_impl/run_experiments.py \
      --root_path /kaggle/working/data \
      --dataset "$DATASET" \
      --shots 1 2 4 8 16 32 \
      --seed 31 32 33 \
      --method lora \
      --encoder both \
      --r 2 --alpha 1.0 --lr 2e-4 \
      --resize_mode crop --crop_scale 0.5 --vflip \
      --batch_size 32 \
      --output_dir "experiments_output/matched_duallora_crop05_${DATASET}" \
      --checkpoints_dir "checkpoints/matched_duallora_crop05_${DATASET}"
done
```

---

# PART II — Queued Runs (Requires `my_impl/` v2 Code Updates)

The commands below define the exact CLI interface we will add to `my_impl/` in our next coding step. **Do not run Part II until we package and upload `my_impl_v2.zip`.**

---

## Phase 2: Factorial Residual-Only Row & Hardware Efficiency Benchmark

### 2.1 Residual-Only Classifier Row (Completes Factorial Table)
```bash
%%bash
for DATASET in fgvc dtd eurosat oxford_flowers food101 oxford_pets; do
  VFLIP="--no-vflip"
  [[ "$DATASET" == "dtd" || "$DATASET" == "eurosat" || "$DATASET" == "oxford_flowers" ]] && VFLIP="--vflip"
  python /kaggle/working/my_impl/run_experiments.py \
      --root_path /kaggle/working/data \
      --dataset "$DATASET" \
      --shots 1 2 4 8 16 --seed 31 32 33 \
      --method res_only --encoder vision \
      --use_kgcoop --lambda_kg 10.0 --lr_prompt 2e-4 \
      --resize_mode crop --crop_scale 0.5 $VFLIP \
      --batch_size 32 \
      --output_dir "experiments_output/ablation_res_only_kg10_${DATASET}" \
      --checkpoints_dir "checkpoints/ablation_res_only_kg10_${DATASET}"
done
```

### 2.2 Measured GPU Latency & Peak VRAM Benchmark (Single 10-Min Notebook)
```bash
!python /kaggle/working/my_impl/benchmark_efficiency.py \
    --classes 10 100 397 1000 \
    --batch_size 32 --warmup 50 --steps 200 \
    --output_json /kaggle/working/experiments_output/efficiency_benchmark.json
```

---

## Phase 3: Better Anchor Starting Point & Multi-Prompt Closest-Anchor Loss

### 3.1 Anchor Mode Ablation (`mean` vs. `min` vs. `softmin`) with LLM Descriptions
```bash
%%bash
for DATASET in fgvc dtd eurosat food101; do
  VFLIP="--no-vflip"
  [[ "$DATASET" == "dtd" || "$DATASET" == "eurosat" ]] && VFLIP="--vflip"
  for MODE in mean min softmin; do
    for LAM in 0.0 2.0 5.0 10.0; do
      LAM_TAG=$(echo "$LAM" | sed 's/\.0//')
      python /kaggle/working/my_impl/run_experiments.py \
          --root_path /kaggle/working/data \
          --dataset "$DATASET" \
          --shots 1 2 4 8 16 --seed 31 32 33 \
          --method template_feat_lora --encoder vision \
          --llm_prompts_path "/kaggle/working/my_impl/llm_prompts/${DATASET}.json" \
          --anchor_mode "$MODE" --anchor_temp 0.05 \
          --use_kgcoop --lambda_kg "$LAM" \
          --r 2 --alpha 1.0 --lr 2e-4 --lr_prompt 2e-4 \
          --resize_mode crop --crop_scale 0.5 $VFLIP \
          --batch_size 32 --log_drift \
          --output_dir "experiments_output/arl_llm_${MODE}_kg${LAM_TAG}_${DATASET}" \
          --checkpoints_dir "checkpoints/arl_llm_${MODE}_kg${LAM_TAG}_${DATASET}"
    done
  done
done
```

### 3.2 Controlled Comparison: Two-Stage CoOp $\rightarrow$ ARL (4-Dataset Ablation)
```bash
%%bash
for DATASET in fgvc dtd eurosat food101; do
  VFLIP="--no-vflip"
  [[ "$DATASET" == "dtd" || "$DATASET" == "eurosat" ]] && VFLIP="--vflip"
  python /kaggle/working/my_impl/run_experiments.py \
      --root_path /kaggle/working/data \
      --dataset "$DATASET" \
      --shots 1 2 4 8 16 --seed 31 32 33 \
      --method coop_then_arl --encoder vision \
      --n_ctx 4 --stage1_iters 100 \
      --use_kgcoop --lambda_kg 10.0 \
      --r 2 --alpha 1.0 --lr 2e-4 --lr_prompt 2e-4 \
      --resize_mode crop --crop_scale 0.5 $VFLIP \
      --batch_size 32 --log_drift \
      --output_dir "experiments_output/coop_then_arl_kg10_${DATASET}" \
      --checkpoints_dir "checkpoints/coop_then_arl_kg10_${DATASET}"
done
```

*(Once the winning anchor mode—expected `softmin` or `min`—is confirmed on the 4-dataset suite, run it across all 11 public datasets.)*

---

## Phase 4: Base-to-Novel Generalization & Catastrophic Forgetting

### 4.1 Base-to-Novel Split (50/50, 16-Shot, All 11 Datasets)
```bash
%%bash
DATASET="fgvc"          # repeat across all 11 public datasets
VFLIP_FLAG="--no-vflip"

# (A) Dual-Tower CLIP-LoRA
python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data --dataset "$DATASET" \
    --split_mode base_novel --shots 16 --seed 31 32 33 \
    --method lora --encoder both --r 2 --alpha 1.0 --lr 2e-4 \
    --resize_mode crop --crop_scale 0.5 $VFLIP_FLAG --batch_size 32 \
    --output_dir "experiments_output/b2n_duallora_${DATASET}" \
    --checkpoints_dir "checkpoints/b2n_duallora_${DATASET}"

# (B) ARL (lambda_kg = 0.0 vs. 10.0)
for LAM in 0.0 10.0; do
  LAM_TAG=$(echo "$LAM" | sed 's/\.0//')
  python /kaggle/working/my_impl/run_experiments.py \
      --root_path /kaggle/working/data --dataset "$DATASET" \
      --split_mode base_novel --shots 16 --seed 31 32 33 \
      --method template_feat_lora --encoder vision \
      --use_kgcoop --lambda_kg "$LAM" --r 2 --alpha 1.0 --lr 2e-4 --lr_prompt 2e-4 \
      --resize_mode crop --crop_scale 0.5 $VFLIP_FLAG --batch_size 32 \
      --output_dir "experiments_output/b2n_arl_kg${LAM_TAG}_${DATASET}" \
      --checkpoints_dir "checkpoints/b2n_arl_kg${LAM_TAG}_${DATASET}"
done

# (C) ARL + LLM Multi-Prompt Closest Anchor (Winning Recipe)
python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data --dataset "$DATASET" \
    --split_mode base_novel --shots 16 --seed 31 32 33 \
    --method template_feat_lora --encoder vision \
    --llm_prompts_path "/kaggle/working/my_impl/llm_prompts/${DATASET}.json" \
    --anchor_mode softmin --anchor_temp 0.05 \
    --use_kgcoop --lambda_kg 10.0 --r 2 --alpha 1.0 --lr 2e-4 --lr_prompt 2e-4 \
    --resize_mode crop --crop_scale 0.5 $VFLIP_FLAG --batch_size 32 \
    --output_dir "experiments_output/b2n_arl_llm_softmin_kg10_${DATASET}" \
    --checkpoints_dir "checkpoints/b2n_arl_llm_softmin_kg10_${DATASET}"
```

### 4.2 Catastrophic Forgetting / Cross-Dataset Transfer (ImageNet 16-Shot $\rightarrow$ 10 Datasets)
```bash
!python /kaggle/working/my_impl/eval_cross_dataset.py \
    --root_path /kaggle/working/data \
    --source_dataset imagenet \
    --target_datasets caltech101 oxford_pets stanford_cars oxford_flowers food101 fgvc sun397 dtd eurosat ucf101 \
    --checkpoint_dirs \
        checkpoints/matched_duallora_crop05_imagenet \
        checkpoints/ablation_run6_crop05_kg0_imagenet \
        checkpoints/run6_template_feat_lora_kg10_crop05_imagenet \
        checkpoints/arl_llm_softmin_kg10_imagenet \
    --shots 16 --seed 31 32 33 \
    --output_json experiments_output/cross_dataset_forgetting_imagenet.json
```

---

## Phase 5: Multi-Backbone Generalization (SigLIP & BiomedCLIP) + Medical Suite

### 5.1 SigLIP (`ViT-B-16-SigLIP`) on General Benchmarks
```bash
%%bash
DATASET="fgvc"          # run across 11 public datasets
VFLIP_FLAG="--no-vflip"

# Dual-Tower LoRA (SigLIP) vs. ARL (SigLIP, kg=0 and kg=10) vs. ARL + LLM Multi-Prompt
python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data --dataset "$DATASET" \
    --backbone "open_clip:ViT-B-16-SigLIP:webli" \
    --shots 1 2 4 8 16 --seed 31 32 33 \
    --method lora --encoder both --r 2 --alpha 1.0 --lr 2e-4 \
    --resize_mode crop --crop_scale 0.5 $VFLIP_FLAG --batch_size 32 \
    --output_dir "experiments_output/siglip_duallora_${DATASET}" \
    --checkpoints_dir "checkpoints/siglip_duallora_${DATASET}"

python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data --dataset "$DATASET" \
    --backbone "open_clip:ViT-B-16-SigLIP:webli" \
    --shots 1 2 4 8 16 --seed 31 32 33 \
    --method template_feat_lora --encoder vision \
    --llm_prompts_path "/kaggle/working/my_impl/llm_prompts/${DATASET}.json" \
    --anchor_mode softmin --anchor_temp 0.05 \
    --use_kgcoop --lambda_kg 10.0 --r 2 --alpha 1.0 --lr 2e-4 --lr_prompt 2e-4 \
    --resize_mode crop --crop_scale 0.5 $VFLIP_FLAG --batch_size 32 \
    --output_dir "experiments_output/siglip_arl_llm_kg10_${DATASET}" \
    --checkpoints_dir "checkpoints/siglip_arl_llm_kg10_${DATASET}"
```

### 5.2 BiomedCLIP (`PubMedBERT + ViT-B/16`) on Medical Benchmarks
```bash
%%bash
for DATASET in ham10000 bloodmnist pathmnist; do
  # (A) BiomedCLIP Dual-Tower LoRA
  python /kaggle/working/my_impl/run_experiments.py \
      --root_path /kaggle/working/data --dataset "$DATASET" \
      --backbone "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224" \
      --shots 1 2 4 8 16 32 --seed 31 32 33 \
      --method lora --encoder both --r 2 --alpha 1.0 --lr 2e-4 \
      --resize_mode crop --crop_scale 0.5 --vflip --batch_size 32 \
      --output_dir "experiments_output/biomedclip_duallora_${DATASET}" \
      --checkpoints_dir "checkpoints/biomedclip_duallora_${DATASET}"

  # (B) BiomedCLIP ARL (lambda_kg = 0 vs. 10) + LLM Clinical Descriptions
  for LAM in 0.0 10.0; do
    LAM_TAG=$(echo "$LAM" | sed 's/\.0//')
    python /kaggle/working/my_impl/run_experiments.py \
        --root_path /kaggle/working/data --dataset "$DATASET" \
        --backbone "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224" \
        --shots 1 2 4 8 16 32 --seed 31 32 33 \
        --method template_feat_lora --encoder vision \
        --llm_prompts_path "/kaggle/working/my_impl/llm_prompts/${DATASET}.json" \
        --anchor_mode softmin --anchor_temp 0.05 \
        --use_kgcoop --lambda_kg "$LAM" --r 2 --alpha 1.0 --lr 2e-4 --lr_prompt 2e-4 \
        --resize_mode crop --crop_scale 0.5 --vflip --batch_size 32 --log_drift \
        --output_dir "experiments_output/biomedclip_arl_llm_kg${LAM_TAG}_${DATASET}" \
        --checkpoints_dir "checkpoints/biomedclip_arl_llm_kg${LAM_TAG}_${DATASET}"
  done
done
```

### 5.3 Future Medical Datasets (Placeholder — TBD)
Once we select the additional medical datasets (e.g., Chest X-ray / Retinal OCT / Histopathology), we will add their `setup_<dataset>.py` scripts, LLM clinical descriptions, and append them to the loop in **5.2** and **1D**.

---

## Exporting Results from Kaggle
Paste at the end of every Kaggle notebook to download compact metrics without giant checkpoints:
```python
import shutil
shutil.make_archive("/kaggle/working/results_export", "zip", "/kaggle/working/experiments_output")
print("✅ Ready to download: /kaggle/working/results_export.zip")
```
