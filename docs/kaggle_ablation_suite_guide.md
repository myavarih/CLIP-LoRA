# Kaggle Ablation Suite: Execution Guide & Notebook Cells

This document provides copy-pasteable preparation cells, Kaggle dataset sources, and execution commands for the **24 planned Run 6 ablation experiments** across four representative benchmark datasets.

---

## 1. Executive Summary of Ablation Suite

To decisively decouple the contributions of data augmentation (**Tip-Adapter Crop 0.5** vs. **OpenAI Crop 0.08**) from our architecture (**Template Feature Residual + Vision LoRA**), and map the sensitivity landscape of the **kgCoOp consistency anchor weight ($\lambda_{\text{kg}}$)**, we evaluate 6 configurations across 4 benchmark archetypes:

### The 4 Representative Archetypes
1. **FGVC-Aircraft (`fgvc`)**: Fine-grained rigid vehicles, strictly orientation-sensitive ($\rightarrow$ `--no-vflip`).
2. **Describable Textures (`dtd`)**: Abstract repeating surface patterns ($\rightarrow$ `--vflip`).
3. **EuroSAT (`eurosat`)**: Remote sensing satellite multispectral domain shift ($\rightarrow$ `--vflip`).
4. **Oxford Flowers 102 (`oxford_flowers`)**: Multi-class fine-grained natural flora ($K=102$, $\rightarrow$ `--vflip`).

### The 6 Ablation Configurations per Dataset
* **Part A: Augmentation vs. Architecture Decoupling**
  1. `ablation_lora_crop05`: Plain LoRA + Crop 0.5 (isolates the net performance gain of Crop 0.5 on the literature Plain LoRA baseline).
  2. `ablation_run6_crop008_kg10`: Run 6 ($\lambda=10.0$) + Standard Literature Crop 0.08 (evaluates Run 6 under standard literature augmentation).
  3. `ablation_run6_crop05_kg0`: Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 0.0$ (simulates TaskRes + LoRA without consistency anchor; proves necessity of kgCoOp).
* **Part B: $\lambda_{\text{kg}}$ Sensitivity Landscape**
  4. `ablation_run6_crop05_kg2`: Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 2.0$ (weak anchor).
  5. `ablation_run6_crop05_kg5`: Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 5.0$ (moderate anchor).
  6. `ablation_run6_crop05_kg15`: Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 15.0$ (strong anchor).

*(Note: The primary baseline `run6_crop05_kg10` is already completed for all 4 datasets; `plain_lora_crop008` is published in Table 3 of Zanella et al., 2024).*

### Common Experimental Protocol
* **Shots**: `1 2 4 8 16` (32-shot dropped for 50% compute savings).
* **Seeds**: `31 32 33` (evaluated dynamically across 3 independent splits).
* **Backbone**: OpenAI CLIP ViT-B/16.
* **LoRA Parameters**: Rank $r=2$, scaling $\alpha=1.0$, applied to Vision Transformer projections (`--encoder vision`).
* **Learning Rates**: $\text{lr}=2\times 10^{-4}$ for LoRA; $\text{lr}_{\text{prompt}}=2\times 10^{-4}$ for Feature Residuals; both annealed via `CosineAnnealingLR` down to $\eta_{\min}=10^{-6}$.

---

## 2. Kaggle Environment Initialization Cell

Paste this cell first in any Kaggle notebook to extract the codebase, install required dependencies, and initialize the output directory structure:

```python
# [Cell 1: Environment Setup]
!pip install -q ftfy regex tqdm scikit-learn

import os, zipfile

# Unpack my_impl.zip if uploaded as input or in working directory
if os.path.exists("/kaggle/input/my_impl.zip"):
    with zipfile.ZipFile("/kaggle/input/my_impl.zip", "r") as zip_ref:
        zip_ref.extractall("/kaggle/working/")
    print("✅ Unpacked /kaggle/input/my_impl.zip")
elif os.path.exists("/kaggle/working/my_impl.zip"):
    with zipfile.ZipFile("/kaggle/working/my_impl.zip", "r") as zip_ref:
        zip_ref.extractall("/kaggle/working/")
    print("✅ Unpacked /kaggle/working/my_impl.zip")
elif os.path.isdir("/kaggle/working/my_impl"):
    print("✅ /kaggle/working/my_impl already exists.")
else:
    print("⚠️ my_impl directory not found. Please upload my_impl.zip.")

os.makedirs("/kaggle/working/data", exist_ok=True)
os.makedirs("/kaggle/working/experiments_output", exist_ok=True)
os.makedirs("/kaggle/working/checkpoints", exist_ok=True)
```

---

## 3. Dataset 1: FGVC-Aircraft (`fgvc`)

* **Domain**: Fine-grained rigid aircraft variant classification (100 classes).
* **Augmentation Policy**: `--no-vflip` (**strictly mandatory** — vehicles must not be inverted).
* **Verified Kaggle Input Dataset**:
  * Direct Link: [FGVC Aircraft on Kaggle (seryouxblaster764)](https://www.kaggle.com/datasets/seryouxblaster764/fgvc-aircraft) (Slug: `seryouxblaster764/fgvc-aircraft`).
  * Validated Mount Path: `/kaggle/input/datasets/seryouxblaster764/fgvc-aircraft/fgvc-aircraft-2013b/fgvc-aircraft-2013b/data/` (contains `images/`, `variants.txt`, and variant split `.txt` files).
  * Note: `setup_fgvc.sh` handles this double-nested folder structure automatically, symlinks the files to `/kaggle/working/data/fgvc_aircraft/`, and includes an automatic Python generator from `train.csv` as a fallback.

### Preparation Cell (FGVC-Aircraft)

```bash
%%bash
# [Cell 2A: FGVC-Aircraft Data Preparation]
bash /kaggle/working/my_impl/setup_fgvc.sh
```

*(Inline alternative if running without the script file):*

```bash
%%bash
TARGET_DIR="/kaggle/working/data/fgvc_aircraft"
mkdir -p "$TARGET_DIR"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/fgvc"

# Direct match for seryouxblaster764/fgvc-aircraft or fallback find
SRC_DIR="/kaggle/input/datasets/seryouxblaster764/fgvc-aircraft/fgvc-aircraft-2013b/fgvc-aircraft-2013b/data"
if [ ! -f "$SRC_DIR/variants.txt" ]; then
    FOUND=$(find /kaggle/input -name "variants.txt" 2>/dev/null | head -n 1)
    [ -n "$FOUND" ] && SRC_DIR="$(dirname "$FOUND")"
fi

if [ -f "$SRC_DIR/variants.txt" ]; then
    for f in "variants.txt" "images_variant_train.txt" "images_variant_val.txt" "images_variant_test.txt"; do
        ln -sfn "$SRC_DIR/$f" "$TARGET_DIR/$f"
    done
    ln -sfn "$SRC_DIR/images" "$TARGET_DIR/images"
    echo "✅ FGVC Aircraft symlinked successfully from: $SRC_DIR"
else
    echo "❌ Could not find variants.txt under /kaggle/input"
fi
```

### Execution Cells (FGVC-Aircraft Ablations)

#### 1. Plain LoRA + Crop 0.5
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset fgvc \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --lr 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --no-vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_lora_crop05_fgvc \
    --checkpoints_dir checkpoints/ablation_lora_crop05_fgvc
```

#### 2. Run 6 + Literature Crop 0.08 ($\lambda=10.0$)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset fgvc \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 10.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.08 \
    --no-vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop008_kg10_fgvc \
    --checkpoints_dir checkpoints/ablation_run6_crop008_kg10_fgvc
```

#### 3. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 0.0$ (TaskRes + LoRA Simulation)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset fgvc \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 0.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --no-vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg0_fgvc \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg0_fgvc
```

#### 4. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 2.0$ (Weak Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset fgvc \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 2.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --no-vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg2_fgvc \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg2_fgvc
```

#### 5. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 5.0$ (Moderate Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset fgvc \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 5.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --no-vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg5_fgvc \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg5_fgvc
```

#### 6. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 15.0$ (Strong Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset fgvc \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 15.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --no-vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg15_fgvc \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg15_fgvc
```

---

## 4. Dataset 2: Describable Textures (`dtd`)

* **Domain**: 47 abstract surface and textile textures (*banded, bubbly, marbled, woven*).
* **Augmentation Policy**: `--vflip` (textures are rotation- and orientation-invariant).
* **Verified Kaggle Input Dataset**:
  * Direct Link: [DTD on Kaggle (jmexpert)](https://www.kaggle.com/datasets/jmexpert/describable-textures-dataset-dtd) (Slug: `jmexpert/describable-textures-dataset-dtd`).
  * Note: `setup_dtd.sh` directly checks `/kaggle/input/datasets/jmexpert/describable-textures-dataset-dtd/dtd` first.
  * Secondary fallback: `ayushggarg/describable-textures-dataset-dtd`.

### Preparation Cell (DTD)

```bash
%%bash
# [Cell 3A: DTD Data Preparation]
bash /kaggle/working/my_impl/setup_dtd.sh
```

*(Inline alternative if running without the script file):*

```bash
%%bash
TARGET_DIR="/kaggle/working/data/DTD"
mkdir -p "$TARGET_DIR"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/dtd"

SRC=$(find /kaggle/input -type d -path "*/images/banded" 2>/dev/null | head -n 1)
if [ -n "$SRC" ]; then
    ln -sfn "$(dirname "$SRC")" "$TARGET_DIR/images"
    echo "✅ Linked DTD images: $(dirname "$SRC")"
fi

if [ -f "/kaggle/working/my_impl/split_zhou_DescribableTextures.json" ]; then
    cp "/kaggle/working/my_impl/split_zhou_DescribableTextures.json" "$TARGET_DIR/"
else
    pip install -q gdown
    gdown 1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x -O "$TARGET_DIR/split_zhou_DescribableTextures.json"
fi
```

### Execution Cells (DTD Ablations)

#### 1. Plain LoRA + Crop 0.5
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset dtd \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --lr 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_lora_crop05_dtd \
    --checkpoints_dir checkpoints/ablation_lora_crop05_dtd
```

#### 2. Run 6 + Literature Crop 0.08 ($\lambda=10.0$)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset dtd \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 10.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.08 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop008_kg10_dtd \
    --checkpoints_dir checkpoints/ablation_run6_crop008_kg10_dtd
```

#### 3. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 0.0$ (TaskRes + LoRA Simulation)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset dtd \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 0.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg0_dtd \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg0_dtd
```

#### 4. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 2.0$ (Weak Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset dtd \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 2.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg2_dtd \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg2_dtd
```

#### 5. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 5.0$ (Moderate Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset dtd \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 5.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg5_dtd \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg5_dtd
```

#### 6. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 15.0$ (Strong Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset dtd \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 15.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg15_dtd \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg15_dtd
```

---

## 5. Dataset 3: EuroSAT (`eurosat`)

* **Domain**: 10 satellite land-use classes under extreme natural image domain shift.
* **Augmentation Policy**: `--vflip` (satellite aerial imagery has 2D rotational symmetry).
* **Verified Kaggle Input Dataset**:
  * Direct Link: [EuroSAT Dataset on Kaggle (apollo2506)](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset) (Slug: `apollo2506/eurosat-dataset`).
  * Validated Mount Path: `/kaggle/input/datasets/apollo2506/eurosat-dataset/EuroSAT/` (contains RGB class folders `AnnualCrop`, `Forest`, etc.).
  * Defensive Aliasing: `setup_eurosat.sh` automatically creates an alias between `HerbaceousVegatation` (Kaggle folder spelling) and `HerbaceousVegetation` (split JSON spelling), and populates `/kaggle/working/data/eurosat/2750/`.

### Preparation Cell (EuroSAT)

```bash
%%bash
# [Cell 4A: EuroSAT Data Preparation]
bash /kaggle/working/my_impl/setup_eurosat.sh
```

*(Inline alternative if running without the script file):*

```bash
%%bash
TARGET_DIR="/kaggle/working/data/eurosat"
TARGET_2750="$TARGET_DIR/2750"
mkdir -p "$TARGET_DIR" "$TARGET_2750"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/EuroSAT"
ln -sfn "$TARGET_2750" "$TARGET_DIR/images"

SRC="/kaggle/input/datasets/apollo2506/eurosat-dataset/EuroSAT"
if [ ! -d "$SRC/AnnualCrop" ]; then
    FOUND=$(find /kaggle/input -type d -name "AnnualCrop" 2>/dev/null | head -n 1)
    [ -n "$FOUND" ] && SRC="$(dirname "$FOUND")"
fi

if [ -d "$SRC/AnnualCrop" ]; then
    for c in "$SRC"/*; do
        [ -d "$c" ] && ln -sfn "$c" "$TARGET_2750/$(basename "$c")"
    done
    # Ensure both spellings are available
    [ -d "$TARGET_2750/HerbaceousVegatation" ] && ln -sfn "$TARGET_2750/HerbaceousVegatation" "$TARGET_2750/HerbaceousVegetation"
    echo "✅ EuroSAT class folders symlinked successfully from: $SRC"
else
    echo "❌ Could not find AnnualCrop folder under /kaggle/input"
fi

if [ -f "/kaggle/working/my_impl/split_zhou_EuroSAT.json" ]; then
    cp "/kaggle/working/my_impl/split_zhou_EuroSAT.json" "$TARGET_DIR/"
else
    pip install -q gdown
    gdown 1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o -O "$TARGET_DIR/split_zhou_EuroSAT.json"
fi
```

### Execution Cells (EuroSAT Ablations)

#### 1. Plain LoRA + Crop 0.5
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset eurosat \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --lr 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_lora_crop05_eurosat \
    --checkpoints_dir checkpoints/ablation_lora_crop05_eurosat
```

#### 2. Run 6 + Literature Crop 0.08 ($\lambda=10.0$)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset eurosat \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 10.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.08 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop008_kg10_eurosat \
    --checkpoints_dir checkpoints/ablation_run6_crop008_kg10_eurosat
```

#### 3. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 0.0$ (TaskRes + LoRA Simulation)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset eurosat \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 0.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg0_eurosat \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg0_eurosat
```

#### 4. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 2.0$ (Weak Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset eurosat \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 2.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg2_eurosat \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg2_eurosat
```

#### 5. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 5.0$ (Moderate Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset eurosat \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 5.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg5_eurosat \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg5_eurosat
```

#### 6. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 15.0$ (Strong Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset eurosat \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 15.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg15_eurosat \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg15_eurosat
```

---

## 6. Dataset 4: Oxford Flowers 102 (`oxford_flowers`)

* **Domain**: 102 fine-grained botanical flower species ($K=102$).
* **Augmentation Policy**: `--vflip` (petals and natural blooms are isotropic).
* **Verified Kaggle Input Dataset**:
  * Direct Link: [PyTorch Challenge Flower Dataset (nunenuh)](https://www.kaggle.com/datasets/nunenuh/pytorch-challange-flower-dataset) (Slug: `nunenuh/pytorch-challange-flower-dataset`).
  * Note: `setup_oxford_flowers.sh` is specifically designed for `nunenuh/pytorch-challange-flower-dataset`, automatically resolving its partitioned `dataset/train`, `dataset/valid`, and `dataset/test` structure into flat zero-copy symlinks in `/kaggle/working/data/Flower102/jpg/`.
  * Secondary fallback: `yudhaardhana/oxford-102-flower-dataset`.

### Preparation Cell (Oxford Flowers 102)

```bash
%%bash
# [Cell 5A: Oxford Flowers 102 Data Preparation]
bash /kaggle/working/my_impl/setup_oxford_flowers.sh
```

*(Inline alternative if running without the script file):*

```bash
%%bash
TARGET_DIR="/kaggle/working/data/Flower102"
TARGET_JPG="$TARGET_DIR/jpg"
mkdir -p "$TARGET_DIR" "$TARGET_JPG"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/oxford_flowers"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/flowers102"

# Populate images into jpg/
find /kaggle/input -type f -name "*.jpg" -exec cp -as {} "$TARGET_JPG/" \; 2>/dev/null || true

if [ -f "/kaggle/working/my_impl/split_zhou_OxfordFlowers.json" ]; then
    cp "/kaggle/working/my_impl/split_zhou_OxfordFlowers.json" "$TARGET_DIR/"
    cp "/kaggle/working/my_impl/cat_to_name.json" "$TARGET_DIR/" 2>/dev/null || true
else
    pip install -q gdown
    gdown 1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT -O "$TARGET_DIR/split_zhou_OxfordFlowers.json"
fi
```

### Execution Cells (Oxford Flowers 102 Ablations)

#### 1. Plain LoRA + Crop 0.5
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset oxford_flowers \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --lr 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_lora_crop05_oxford_flowers \
    --checkpoints_dir checkpoints/ablation_lora_crop05_oxford_flowers
```

#### 2. Run 6 + Literature Crop 0.08 ($\lambda=10.0$)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset oxford_flowers \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 10.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.08 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop008_kg10_oxford_flowers \
    --checkpoints_dir checkpoints/ablation_run6_crop008_kg10_oxford_flowers
```

#### 3. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 0.0$ (TaskRes + LoRA Simulation)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset oxford_flowers \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 0.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg0_oxford_flowers \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg0_oxford_flowers
```

#### 4. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 2.0$ (Weak Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset oxford_flowers \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 2.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg2_oxford_flowers \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg2_oxford_flowers
```

#### 5. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 5.0$ (Moderate Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset oxford_flowers \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 5.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg5_oxford_flowers \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg5_oxford_flowers
```

#### 6. Run 6 + Crop 0.5 with $\lambda_{\text{kg}} = 15.0$ (Strong Anchor)
```bash
!python /kaggle/working/my_impl/run_experiments.py \
    --root_path /kaggle/working/data \
    --dataset oxford_flowers \
    --shots 1 2 4 8 16 \
    --seed 31 32 33 \
    --method template_feat_lora \
    --encoder vision \
    --r 2 \
    --alpha 1.0 \
    --use_kgcoop \
    --lambda_kg 15.0 \
    --lr 2e-4 \
    --lr_prompt 2e-4 \
    --resize_mode crop \
    --crop_scale 0.5 \
    --vflip \
    --batch_size 32 \
    --output_dir experiments_output/ablation_run6_crop05_kg15_oxford_flowers \
    --checkpoints_dir checkpoints/ablation_run6_crop05_kg15_oxford_flowers
```

---

## 7. Master Sequential Batch Runner (One-Click Overnight Run)

If you prefer to start a single notebook cell and let all 6 ablations execute sequentially for a specific dataset, use this automated runner loop:

```python
# [Master Sequential Runner: Replace DATASET with 'fgvc', 'dtd', 'eurosat', or 'oxford_flowers']
import subprocess, sys

DATASET = "dtd"  # Change to 'fgvc', 'dtd', 'eurosat', or 'oxford_flowers'
VFLIP_FLAG = "--no-vflip" if DATASET in ["fgvc", "stanford_cars"] else "--vflip"

ABLATIONS = [
    # (name, method, crop_scale, use_kg, lambda_kg)
    ("ablation_lora_crop05", "lora", "0.5", False, 0.0),
    ("ablation_run6_crop008_kg10", "template_feat_lora", "0.08", True, 10.0),
    ("ablation_run6_crop05_kg0", "template_feat_lora", "0.5", True, 0.0),
    ("ablation_run6_crop05_kg2", "template_feat_lora", "0.5", True, 2.0),
    ("ablation_run6_crop05_kg5", "template_feat_lora", "0.5", True, 5.0),
    ("ablation_run6_crop05_kg15", "template_feat_lora", "0.5", True, 15.0),
]

for tag, method, crop, use_kg, lam in ABLATIONS:
    out_dir = f"experiments_output/{tag}_{DATASET}"
    ckpt_dir = f"checkpoints/{tag}_{DATASET}"
    
    cmd = [
        sys.executable, "/kaggle/working/my_impl/run_experiments.py",
        "--root_path", "/kaggle/working/data",
        "--dataset", DATASET,
        "--shots", "1", "2", "4", "8", "16",
        "--seed", "31", "32", "33",
        "--method", method,
        "--encoder", "vision",
        "--r", "2",
        "--alpha", "1.0",
        "--lr", "2e-4",
        "--resize_mode", "crop",
        "--crop_scale", crop,
        VFLIP_FLAG,
        "--batch_size", "32",
        "--output_dir", out_dir,
        "--checkpoints_dir", ckpt_dir,
    ]
    if use_kg or method == "template_feat_lora":
        cmd.extend(["--use_kgcoop", "--lambda_kg", str(lam), "--lr_prompt", "2e-4"])
        
    print(f"\n=======================================================")
    print(f"🚀 Starting Ablation: {tag} on {DATASET}")
    print(f"=======================================================")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"❌ Failed: {tag} (Exit code: {res.returncode})")
    else:
        print(f"✅ Completed: {tag}")
```

---

## 8. Post-Run Results Verification & Download

Once runs complete, each ablation folder under `experiments_output/` will contain:
1. `all_shots_summary.json`: Tabular mean $\pm$ standard deviation across seeds 31, 32, 33 for shots 1, 2, 4, 8, 16.
2. `summary_table.csv`: Aggregated CSV metrics.
3. `seed*/`: Per-seed evaluation logs and metrics.

To bundle and download all ablation results from Kaggle in one clean archive:

```python
# [Cell: Bundle Output Summaries for Download]
!zip -q -r /kaggle/working/ablation_results.zip experiments_output/ablation_*
from IPython.display import FileLink
FileLink(r'/kaggle/working/ablation_results.zip')
```
