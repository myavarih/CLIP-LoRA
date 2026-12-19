#!/usr/bin/env bash
# ==============================================================================
# setup_eurosat.sh
#
# Automated dataset preparation and split verification for EuroSAT
# (Remote Sensing Land Use Classification) on Kaggle.
# Specifically validated for:
#   https://www.kaggle.com/datasets/apollo2506/eurosat-dataset
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/eurosat"
TARGET_2750="$TARGET_DIR/2750"
mkdir -p "$TARGET_DIR" "$TARGET_2750"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/EuroSAT"
ln -sfn "$TARGET_2750" "$TARGET_DIR/images"

echo "🔍 Locating EuroSAT dataset under /kaggle/input..."
EUROSAT_SRC=""

# 1. Exact Kaggle mount paths (apollo2506/eurosat-dataset)
POSSIBLE_PATHS=(
    "/kaggle/input/datasets/apollo2506/eurosat-dataset/EuroSAT"
    "/kaggle/input/apollo2506/eurosat-dataset/EuroSAT"
    "/kaggle/input/eurosat-dataset/EuroSAT"
    "/kaggle/input/datasets/apollo2506/eurosat-dataset/EuroSAT/2750"
    "/kaggle/input/eurosat-dataset/2750"
    "/kaggle/input/eurosat-rgb/EuroSAT/2750"
    "/kaggle/input/eurosat-rgb/2750"
    "/kaggle/input/eurosat/EuroSAT"
    "/kaggle/input/eurosat"
)

for p in "${POSSIBLE_PATHS[@]}"; do
    if [ -d "$p/AnnualCrop" ]; then
        EUROSAT_SRC="$p"
        break
    fi
done

# Fallback: search dynamically for AnnualCrop directory
if [ -z "$EUROSAT_SRC" ]; then
    FOUND=$(find /kaggle/input -type d -name "AnnualCrop" 2>/dev/null | head -n 1)
    if [ -n "$FOUND" ]; then
        EUROSAT_SRC="$(dirname "$FOUND")"
    fi
fi

if [ -z "$EUROSAT_SRC" ] || [ ! -d "$EUROSAT_SRC/AnnualCrop" ]; then
    echo "❌ Error: Could not locate EuroSAT class directory (containing AnnualCrop) under /kaggle/input"
    exit 1
fi

echo "✅ Located EuroSAT source at: $EUROSAT_SRC"

# 2. Symlink each class folder individually into $TARGET_2750
# This allows creating aliases (e.g. HerbaceousVegatation <-> HerbaceousVegetation)
for c in "$EUROSAT_SRC"/*; do
    if [ -d "$c" ]; then
        cname=$(basename "$c")
        ln -sfn "$c" "$TARGET_2750/$cname"
    fi
done

# Defensive aliasing: ensure both spelling variants are accessible
if [ -d "$TARGET_2750/HerbaceousVegatation" ] && [ ! -d "$TARGET_2750/HerbaceousVegetation" ]; then
    ln -sfn "$TARGET_2750/HerbaceousVegatation" "$TARGET_2750/HerbaceousVegetation"
    echo "✅ Aliased HerbaceousVegatation -> HerbaceousVegetation"
elif [ -d "$TARGET_2750/HerbaceousVegetation" ] && [ ! -d "$TARGET_2750/HerbaceousVegatation" ]; then
    ln -sfn "$TARGET_2750/HerbaceousVegetation" "$TARGET_2750/HerbaceousVegatation"
fi

echo "✅ Populated class directories into $TARGET_2750"

# 3. Ensure official split_zhou_EuroSAT.json is in place
SPLIT_DEST="$TARGET_DIR/split_zhou_EuroSAT.json"

if [ -f "$SPLIT_DEST" ] && [ -s "$SPLIT_DEST" ]; then
    echo "✅ split_zhou_EuroSAT.json already exists."
elif [ -f "/kaggle/working/my_impl/split_zhou_EuroSAT.json" ]; then
    echo "📦 Copying pre-packaged split_zhou_EuroSAT.json from my_impl..."
    cp "/kaggle/working/my_impl/split_zhou_EuroSAT.json" "$SPLIT_DEST"
elif [ -f "/kaggle/working/split_zhou_EuroSAT.json" ]; then
    echo "📦 Copying split_zhou_EuroSAT.json from /kaggle/working..."
    cp "/kaggle/working/split_zhou_EuroSAT.json" "$SPLIT_DEST"
else
    echo "🌐 Downloading official split_zhou_EuroSAT.json via Google Drive..."
    curl -s -L "https://drive.usercontent.google.com/download?id=1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o&confirm=t" -o "$SPLIT_DEST" || true
    
    if [ ! -s "$SPLIT_DEST" ] || grep -q "<html" "$SPLIT_DEST" 2>/dev/null; then
        echo "⚠️ Direct curl failed. Attempting gdown..."
        pip install -q gdown || true
        gdown 1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o -O "$SPLIT_DEST" || true
    fi
fi

# 4. Verify integrity
python3 - << 'EOF'
import os, json

target_dir = "/kaggle/working/data/eurosat"
split_file = os.path.join(target_dir, "split_zhou_EuroSAT.json")
img_dir = os.path.join(target_dir, "2750")

if not os.path.exists(split_file):
    raise FileNotFoundError(f"Missing split file: {split_file}")

with open(split_file, "r") as f:
    split = json.load(f)

for k in ["train", "val", "test"]:
    if k not in split:
        raise KeyError(f"Missing key '{k}' in split JSON")
    print(f"  • {k.capitalize()} items: {len(split[k])}")

# Check first sample
sample_rel_path = split["train"][0][0]
sample_full_path = os.path.join(img_dir, sample_rel_path)

if not os.path.exists(sample_full_path):
    raise FileNotFoundError(f"Sample image not found: {sample_full_path}")

print(f"✅ Verified sample image exists: {sample_full_path}")
print("🎉 EuroSAT setup completed successfully!")
EOF
