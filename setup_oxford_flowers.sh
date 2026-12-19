#!/usr/bin/env bash
# ==============================================================================
# setup_oxford_flowers.sh
#
# Automated dataset preparation and split verification for Oxford 102 Flowers
# (nunenuh/pytorch-challange-flower-dataset) on Kaggle.
# Supports both:
#   1. Kaggle partitioned folders (dataset/train/, dataset/valid/, dataset/test/)
#   2. Flat or official jpg/ directory structures
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/Flower102"
TARGET_JPG="$TARGET_DIR/jpg"
mkdir -p "$TARGET_DIR"
mkdir -p "$TARGET_JPG"

# Symlink all common dataset identifier aliases
ln -sfn "$TARGET_DIR" "/kaggle/working/data/oxford_flowers"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/flowers102"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/OxfordFlowers"

echo "========================================================"
echo "🌸 Oxford Flowers 102 Dataset Preparation & Resolver"
echo "📂 Target Directory: $TARGET_DIR"
echo "========================================================"

# 1. Install or verify split_zhou_OxfordFlowers.json
SPLIT_DEST="$TARGET_DIR/split_zhou_OxfordFlowers.json"

if [ -f "$SPLIT_DEST" ] && [ -s "$SPLIT_DEST" ]; then
    echo "✅ split_zhou_OxfordFlowers.json already exists."
elif [ -f "/kaggle/working/my_impl/split_zhou_OxfordFlowers.json" ]; then
    echo "📦 Copying pre-packaged split_zhou_OxfordFlowers.json from my_impl..."
    cp "/kaggle/working/my_impl/split_zhou_OxfordFlowers.json" "$SPLIT_DEST"
elif [ -f "/kaggle/working/split_zhou_OxfordFlowers.json" ]; then
    echo "📦 Copying split_zhou_OxfordFlowers.json from /kaggle/working..."
    cp "/kaggle/working/split_zhou_OxfordFlowers.json" "$SPLIT_DEST"
else
    echo "🌐 Downloading official split_zhou_OxfordFlowers.json via Google Drive..."
    curl -s -L "https://drive.usercontent.google.com/download?id=1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT&confirm=t" -o "$SPLIT_DEST" || true
    
    if [ ! -s "$SPLIT_DEST" ] || grep -q "<html" "$SPLIT_DEST" 2>/dev/null; then
        echo "⚠️ Direct curl failed. Attempting gdown..."
        pip install -q gdown || true
        gdown 1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT -O "$SPLIT_DEST" || true
    fi
fi

# 2. Install or verify cat_to_name.json
CAT_DEST="$TARGET_DIR/cat_to_name.json"

if [ -f "$CAT_DEST" ] && [ -s "$CAT_DEST" ]; then
    echo "✅ cat_to_name.json already exists."
elif [ -f "/kaggle/working/my_impl/cat_to_name.json" ]; then
    echo "📦 Copying bundled cat_to_name.json from my_impl..."
    cp "/kaggle/working/my_impl/cat_to_name.json" "$CAT_DEST"
elif [ -f "/kaggle/working/cat_to_name.json" ]; then
    echo "📦 Copying cat_to_name.json from /kaggle/working..."
    cp "/kaggle/working/cat_to_name.json" "$CAT_DEST"
else
    # Search /kaggle/input for cat_to_name.json
    FOUND_CAT=$(find /kaggle/input -name "cat_to_name.json" 2>/dev/null | head -n 1 || true)
    if [ -n "$FOUND_CAT" ]; then
        echo "📦 Copying cat_to_name.json from $FOUND_CAT..."
        cp "$FOUND_CAT" "$CAT_DEST"
    else
        echo "🌐 Downloading official cat_to_name.json via Google Drive..."
        curl -s -L "https://drive.usercontent.google.com/download?id=1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0&confirm=t" -o "$CAT_DEST" || true
        if [ ! -s "$CAT_DEST" ] || grep -q "<html" "$CAT_DEST" 2>/dev/null; then
            pip install -q gdown || true
            gdown 1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0 -O "$CAT_DEST" || true
        fi
    fi
fi

# 3. Python image locator and symlinker
python3 - << 'EOF'
import os
import sys
import json
import shutil

target_dir = "/kaggle/working/data/Flower102"
target_jpg = os.path.join(target_dir, "jpg")
split_file = os.path.join(target_dir, "split_zhou_OxfordFlowers.json")

os.makedirs(target_jpg, exist_ok=True)

with open(split_file, "r") as f:
    split = json.load(f)

expected_files = set()
for s in ["train", "val", "test"]:
    for item in split.get(s, []):
        expected_files.add(item[0])

total_expected = len(expected_files)
print(f"📊 Expected images in split: {total_expected}")

# Check current count in target_jpg
existing_links = sum(1 for f in os.listdir(target_jpg) if f.lower().endswith(".jpg"))
if existing_links >= total_expected:
    print(f"✅ Target directory already contains {existing_links} images. Skipping search.")
    sys.exit(0)

print("🔍 Searching for Oxford Flowers images under /kaggle/input...")

# Walk /kaggle/input and symlink all matching image_XXXXX.jpg files into target_jpg
linked_count = 0
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f in expected_files:
            dst = os.path.join(target_jpg, f)
            if not os.path.exists(dst):
                src = os.path.join(root, f)
                try:
                    os.symlink(src, dst)
                    linked_count += 1
                except OSError:
                    pass

print(f"🔗 Newly symlinked {linked_count} images into {target_jpg}")

# Verify total images now present
current_count = sum(1 for f in os.listdir(target_jpg) if f.lower().endswith(".jpg"))
print(f"🖼️ Total available images in {target_jpg}: {current_count} / {total_expected}")

if current_count < total_expected:
    print("⚠️ Missing some images from local input. Attempting official archive download...")
    archive_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
    archive_path = "/kaggle/working/102flowers.tgz"
    os.system(f"curl -s -L '{archive_url}' -o '{archive_path}'")
    if os.path.exists(archive_path) and os.path.getsize(archive_path) > 10000000:
        print("📦 Extracting 102flowers.tgz...")
        os.system(f"tar -xzf '{archive_path}' -C '{target_dir}'")
        if os.path.exists(archive_path):
            os.remove(archive_path)
EOF

# 4. Final Integrity Verification
python3 - << 'EOF'
import os
import json

target_dir = "/kaggle/working/data/Flower102"
split_file = os.path.join(target_dir, "split_zhou_OxfordFlowers.json")
img_dir = os.path.join(target_dir, "jpg")
cat_file = os.path.join(target_dir, "cat_to_name.json")

if not os.path.exists(split_file):
    raise FileNotFoundError(f"Missing split file: {split_file}")
if not os.path.exists(cat_file):
    raise FileNotFoundError(f"Missing cat_to_name.json: {cat_file}")

with open(split_file, "r") as f:
    split = json.load(f)

print("=" * 56)
print("📊 Oxford Flowers 102 Split Verification:")
for k in ["train", "val", "test"]:
    if k not in split:
        raise KeyError(f"Missing key '{k}' in split JSON")
    print(f"   • {k.capitalize():5} items : {len(split[k])}")

# Check sample images
for split_name in ["train", "val", "test"]:
    sample_rel_path = split[split_name][0][0]
    sample_full_path = os.path.join(img_dir, sample_rel_path)
    if not os.path.exists(sample_full_path):
        raise FileNotFoundError(f"Sample image for {split_name} not found: {sample_full_path}")
    print(f"   • Verified {split_name} sample: {sample_rel_path}")

total_images = sum(1 for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))
print(f"🌸 Total verified images in {img_dir}: {total_images} / 8189")
print("🎉 Oxford Flowers 102 setup completed successfully!")
print("=" * 56)
EOF
