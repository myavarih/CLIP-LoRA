#!/usr/bin/env bash
# ==============================================================================
# setup_oxford_pets.sh
#
# Automated dataset preparation and split verification for Oxford-IIIT Pet Dataset
# (tanlikesmath/the-oxfordiiit-pet-dataset) on Kaggle.
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/OxfordPets"
mkdir -p "$TARGET_DIR"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/oxford_pets"

echo "🔍 Locating Oxford-IIIT Pet dataset under /kaggle/input..."
PETS_SRC=""

# 1. Check common Kaggle dataset mount locations
POSSIBLE_PATHS=(
    "/kaggle/input/datasets/tanlikesmath/the-oxfordiiit-pet-dataset"
    "/kaggle/input/the-oxfordiiit-pet-dataset"
    "/kaggle/input/oxford-iiit-pet"
    "/kaggle/input/oxfordpets"
    "/kaggle/input/oxford_pets"
)

for p in "${POSSIBLE_PATHS[@]}"; do
    if [ -f "$p/images/Abyssinian_1.jpg" ]; then
        PETS_SRC="$p"
        break
    fi
done

# Fallback: search by known sample image
if [ -z "$PETS_SRC" ]; then
    FOUND=$(find /kaggle/input -name "Abyssinian_1.jpg" 2>/dev/null | head -n 1)
    if [ -n "$FOUND" ]; then
        PETS_SRC=$(dirname "$(dirname "$FOUND")")
    fi
fi

if [ -z "$PETS_SRC" ] || [ ! -d "$PETS_SRC/images" ]; then
    echo "❌ Error: Could not locate Oxford-IIIT Pet images folder under /kaggle/input"
    exit 1
fi

echo "✅ Located Oxford Pets source at: $PETS_SRC"

# 2. Symlink images folder
ln -sfn "$PETS_SRC/images" "$TARGET_DIR/images"
echo "✅ Symlinked images: $TARGET_DIR/images -> $PETS_SRC/images"

# 3. Ensure official split_zhou_OxfordPets.json is in place
SPLIT_DEST="$TARGET_DIR/split_zhou_OxfordPets.json"

if [ -f "$SPLIT_DEST" ] && [ -s "$SPLIT_DEST" ]; then
    echo "✅ split_zhou_OxfordPets.json already exists."
elif [ -f "/kaggle/working/my_impl/split_zhou_OxfordPets.json" ]; then
    echo "📦 Copying pre-packaged split_zhou_OxfordPets.json from my_impl..."
    cp "/kaggle/working/my_impl/split_zhou_OxfordPets.json" "$SPLIT_DEST"
elif [ -f "/kaggle/working/split_zhou_OxfordPets.json" ]; then
    echo "📦 Copying split_zhou_OxfordPets.json from /kaggle/working..."
    cp "/kaggle/working/split_zhou_OxfordPets.json" "$SPLIT_DEST"
else
    echo "🌐 Downloading official split_zhou_OxfordPets.json via Google Drive..."
    curl -s -L "https://drive.usercontent.google.com/download?id=1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs&confirm=t" -o "$SPLIT_DEST" || true
    
    # Check if download succeeded and is valid JSON
    if [ ! -s "$SPLIT_DEST" ] || grep -q "<html" "$SPLIT_DEST" 2>/dev/null; then
        echo "⚠️ Direct curl failed. Attempting gdown..."
        pip install -q gdown || true
        gdown 1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs -O "$SPLIT_DEST" || true
    fi
fi

# 4. Verify integrity
python3 - << 'EOF'
import os, json

target_dir = "/kaggle/working/data/OxfordPets"
split_file = os.path.join(target_dir, "split_zhou_OxfordPets.json")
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
print("🎉 Oxford-IIIT Pet setup completed successfully!")
EOF
