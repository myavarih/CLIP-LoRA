#!/usr/bin/env bash
# ==============================================================================
# setup_dtd.sh
#
# Automated dataset preparation and split verification for DTD
# (Describable Textures Dataset) on Kaggle.
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/DTD"
mkdir -p "$TARGET_DIR"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/dtd"

echo "🔍 Locating DTD dataset under /kaggle/input..."
DTD_SRC=""

# 1. Check common Kaggle dataset mount locations
POSSIBLE_PATHS=(
    "/kaggle/input/datasets/jmexpert/describable-textures-dataset-dtd/dtd"
    "/kaggle/input/describable-textures-dataset-dtd/dtd"
    "/kaggle/input/describable-textures-dataset-dtd"
    "/kaggle/input/dtd/dtd"
    "/kaggle/input/dtd"
)

for p in "${POSSIBLE_PATHS[@]}"; do
    if [ -d "$p/images/banded" ]; then
        DTD_SRC="$p"
        break
    fi
done

# Fallback: find by directory name
if [ -z "$DTD_SRC" ]; then
    FOUND=$(find /kaggle/input -type d -path "*/images/banded" 2>/dev/null | head -n 1)
    if [ -n "$FOUND" ]; then
        DTD_SRC=$(dirname "$(dirname "$FOUND")")
    fi
fi

if [ -z "$DTD_SRC" ] || [ ! -d "$DTD_SRC/images" ]; then
    echo "❌ Error: Could not locate DTD images folder under /kaggle/input"
    exit 1
fi

echo "✅ Located DTD source at: $DTD_SRC"

# 2. Symlink images folder
ln -sfn "$DTD_SRC/images" "$TARGET_DIR/images"
echo "✅ Symlinked images: $TARGET_DIR/images -> $DTD_SRC/images"

# 3. Ensure official split_zhou_DescribableTextures.json is in place
SPLIT_DEST="$TARGET_DIR/split_zhou_DescribableTextures.json"

if [ -f "$SPLIT_DEST" ] && [ -s "$SPLIT_DEST" ]; then
    echo "✅ split_zhou_DescribableTextures.json already exists."
elif [ -f "/kaggle/working/my_impl/split_zhou_DescribableTextures.json" ]; then
    echo "📦 Copying pre-packaged split_zhou_DescribableTextures.json from my_impl..."
    cp "/kaggle/working/my_impl/split_zhou_DescribableTextures.json" "$SPLIT_DEST"
elif [ -f "/kaggle/working/split_zhou_DescribableTextures.json" ]; then
    echo "📦 Copying split_zhou_DescribableTextures.json from /kaggle/working..."
    cp "/kaggle/working/split_zhou_DescribableTextures.json" "$SPLIT_DEST"
else
    echo "🌐 Downloading official split_zhou_DescribableTextures.json via Google Drive..."
    curl -s -L "https://drive.usercontent.google.com/download?id=1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x&confirm=t" -o "$SPLIT_DEST" || true
    
    # Check if download succeeded and is valid JSON
    if [ ! -s "$SPLIT_DEST" ] || grep -q "<html" "$SPLIT_DEST" 2>/dev/null; then
        echo "⚠️ Direct curl failed. Attempting gdown..."
        pip install -q gdown || true
        gdown 1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x -O "$SPLIT_DEST" || true
    fi
fi

# 4. Verify integrity
python3 - << 'EOF'
import os, json

target_dir = "/kaggle/working/data/DTD"
split_file = os.path.join(target_dir, "split_zhou_DescribableTextures.json")
img_dir = os.path.join(target_dir, "images")

if not os.path.exists(split_file):
    raise FileNotFoundError(f"Missing split file: {split_file}")

with open(split_file, "r") as f:
    split = json.load(f)

for k in ["train", "val", "test"]:
    if k not in split:
        raise KeyError(f"Missing key '{k}' in split JSON")
    print(f"  • {k.capitalize()} items: {len(split[k])}")

sample_rel_path = split["train"][0][0]
sample_full_path = os.path.join(img_dir, sample_rel_path)

if not os.path.exists(sample_full_path):
    raise FileNotFoundError(f"Sample image not found: {sample_full_path}")

print(f"✅ Verified sample image exists: {sample_full_path}")
print("🎉 DTD setup completed successfully!")
EOF
