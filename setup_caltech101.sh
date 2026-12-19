#!/usr/bin/env bash
# ==============================================================================
# setup_caltech101.sh
#
# Automated dataset preparation and split verification for Caltech-101
# (imbikramsaha/caltech-101) on Kaggle.
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/Caltech101"
mkdir -p "$TARGET_DIR"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/caltech101"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/caltech-101"

echo "🔍 Locating Caltech-101 dataset under /kaggle/input..."
CALTECH_SRC=""

# 1. Check common Kaggle dataset mount locations
POSSIBLE_PATHS=(
    "/kaggle/input/datasets/imbikramsaha/caltech-101/caltech-101"
    "/kaggle/input/datasets/imbikramsaha/caltech-101/101_ObjectCategories"
    "/kaggle/input/caltech-101/caltech-101"
    "/kaggle/input/caltech-101/101_ObjectCategories"
    "/kaggle/input/caltech101/101_ObjectCategories"
    "/kaggle/input/caltech-101"
    "/kaggle/input/caltech101"
)

for p in "${POSSIBLE_PATHS[@]}"; do
    if [ -d "$p/Leopards" ] || [ -d "$p/airplanes" ] || [ -d "$p/Faces" ]; then
        CALTECH_SRC="$p"
        break
    fi
done

# Fallback: search by known subfolder
if [ -z "$CALTECH_SRC" ]; then
    FOUND=$(find /kaggle/input -type d -name "Leopards" 2>/dev/null | head -n 1)
    if [ -n "$FOUND" ]; then
        CALTECH_SRC=$(dirname "$FOUND")
    fi
fi

if [ -z "$CALTECH_SRC" ] || [ ! -d "$CALTECH_SRC" ]; then
    echo "❌ Error: Could not locate Caltech-101 category folders under /kaggle/input"
    exit 1
fi

echo "✅ Located Caltech-101 categories at: $CALTECH_SRC"

# 2. Symlink category folder as 101_ObjectCategories
ln -sfn "$CALTECH_SRC" "$TARGET_DIR/101_ObjectCategories"
ln -sfn "$CALTECH_SRC" "$TARGET_DIR/images"
echo "✅ Symlinked categories: $TARGET_DIR/101_ObjectCategories -> $CALTECH_SRC"

# 3. Install official split_zhou_Caltech101.json
SPLIT_DEST="$TARGET_DIR/split_zhou_Caltech101.json"

if [ -f "$SPLIT_DEST" ] && [ -s "$SPLIT_DEST" ]; then
    echo "✅ split_zhou_Caltech101.json already in place."
elif [ -f "/kaggle/working/my_impl/split_zhou_Caltech101.json" ]; then
    echo "📦 Copying bundled split_zhou_Caltech101.json from my_impl..."
    cp "/kaggle/working/my_impl/split_zhou_Caltech101.json" "$SPLIT_DEST"
elif [ -f "/kaggle/working/split_zhou_Caltech101.json" ]; then
    echo "📦 Copying split_zhou_Caltech101.json from /kaggle/working..."
    cp "/kaggle/working/split_zhou_Caltech101.json" "$SPLIT_DEST"
else
    echo "🌐 Downloading official split_zhou_Caltech101.json via Google Drive..."
    curl -s -L "https://drive.usercontent.google.com/download?id=1hyarUivQE36mY6jSomru6Fjd-JzwcCzN&confirm=t" -o "$SPLIT_DEST" || true
    if [ ! -s "$SPLIT_DEST" ] || grep -q "<html" "$SPLIT_DEST" 2>/dev/null; then
        echo "⚠️ Direct curl failed. Attempting gdown..."
        pip install -q gdown || true
        gdown 1hyarUivQE36mY6jSomru6Fjd-JzwcCzN -O "$SPLIT_DEST" || true
    fi
fi

# 4. Integrity verification
python3 - << 'EOF'
import os, json

target_dir = "/kaggle/working/data/Caltech101"
split_file = os.path.join(target_dir, "split_zhou_Caltech101.json")
img_dir = os.path.join(target_dir, "101_ObjectCategories")

if not os.path.exists(split_file):
    raise FileNotFoundError(f"Missing split file: {split_file}")

with open(split_file, "r") as f:
    split = json.load(f)

print(f"📊 Split Verification:")
print(f"   • Train items : {len(split['train'])}")
print(f"   • Val items   : {len(split['val'])}")
print(f"   • Test items  : {len(split['test'])}")

sample_rel_path = split["train"][0][0]
sample_full_path = os.path.join(img_dir, sample_rel_path)

if not os.path.exists(sample_full_path):
    raise FileNotFoundError(f"Sample image not found: {sample_full_path}")

print(f"✅ Verified sample image exists: {sample_full_path}")
print("🎉 Caltech-101 setup completed successfully!")
EOF
