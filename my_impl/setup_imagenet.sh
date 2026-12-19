#!/usr/bin/env bash
# ==============================================================================
# setup_imagenet.sh
#
# Automated dataset preparation and split verification for ImageNet-1K
# from Kaggle's imagenet-object-localization-challenge competition.
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/imagenet"
mkdir -p "$TARGET_DIR"

echo "🔍 Locating ImageNet competition dataset under /kaggle/input..."
SRC_DIR=""

POSSIBLE_PATHS=(
    "/kaggle/input/competitions/imagenet-object-localization-challenge"
    "/kaggle/input/imagenet-object-localization-challenge"
    "/kaggle/input/imagenet-object-localization-challenge/ILSVRC"
)

for p in "${POSSIBLE_PATHS[@]}"; do
    if [ -d "$p/Data/CLS-LOC/train" ]; then
        SRC_DIR="$p"
        break
    elif [ -d "$p/ILSVRC/Data/CLS-LOC/train" ]; then
        SRC_DIR="$p/ILSVRC"
        break
    fi
done

if [ -z "$SRC_DIR" ]; then
    FOUND=$(find /kaggle/input -type d -path "*/Data/CLS-LOC/train" 2>/dev/null | head -n 1)
    if [ -n "$FOUND" ]; then
        SRC_DIR=$(dirname "$(dirname "$FOUND")")
    fi
fi

if [ -z "$SRC_DIR" ] || [ ! -d "$SRC_DIR/Data/CLS-LOC/train" ]; then
    echo "❌ Error: Could not locate ImageNet Data/CLS-LOC/train folder under /kaggle/input"
    exit 1
fi

echo "✅ Located ImageNet base at: $SRC_DIR"

TRAIN_SRC="$SRC_DIR/Data/CLS-LOC/train"
VAL_SRC="$SRC_DIR/Data/CLS-LOC/val"

# 1. Symlink train folder (1,000 class subfolders already exist)
ln -sfn "$TRAIN_SRC" "$TARGET_DIR/train"
ln -sfn "$TRAIN_SRC" "$TARGET_DIR/images"
echo "✅ Symlinked train: $TARGET_DIR/train -> $TRAIN_SRC"

# 2. Locate LOC_val_solution.csv
CSV_PATH=""
for p in \
    "$SRC_DIR/LOC_val_solution.csv" \
    "$SRC_DIR/../LOC_val_solution.csv" \
    "/kaggle/input/competitions/imagenet-object-localization-challenge/LOC_val_solution.csv" \
    "/kaggle/input/imagenet-object-localization-challenge/LOC_val_solution.csv"; do
    if [ -f "$p" ]; then
        CSV_PATH="$(realpath "$p")"
        break
    fi
done

if [ -z "$CSV_PATH" ]; then
    CSV_PATH=$(find /kaggle/input -name "LOC_val_solution.csv" 2>/dev/null | head -n 1 || true)
fi

# 3. Organize validation set into 1,000 synset subfolders via fast symlinks
python3 - << EOF
import os, sys, csv, glob
import xml.etree.ElementTree as ET

src_dir = "${SRC_DIR}"
val_src = "${VAL_SRC}"
target_val = os.path.join("${TARGET_DIR}", "val")
csv_path = "${CSV_PATH}"

if os.path.exists(target_val) and len(os.listdir(target_val)) == 1000:
    print("✅ Validation set already organized into 1,000 class folders.")
    sys.exit(0)

os.makedirs(target_val, exist_ok=True)
mapping = {}

if csv_path and os.path.exists(csv_path):
    print(f"📄 Reading validation labels from {csv_path}...")
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader, None) # skip header
        for row in reader:
            if len(row) >= 2:
                img_id = row[0].strip()
                wnid = row[1].strip().split()[0]
                mapping[img_id] = wnid
else:
    anno_dir = os.path.join(src_dir, "Annotations/CLS-LOC/val")
    if not os.path.exists(anno_dir):
        anno_dir = os.path.join(src_dir, "../Annotations/CLS-LOC/val")
    print(f"📄 Reading validation labels from XML annotations in {anno_dir}...")
    for xml_file in glob.glob(os.path.join(anno_dir, "*.xml")):
        img_id = os.path.splitext(os.path.basename(xml_file))[0]
        try:
            tree = ET.parse(xml_file)
            name = tree.find('.//name')
            if name is not None and name.text:
                mapping[img_id] = name.text.strip()
        except Exception:
            continue

if not mapping:
    print("❌ Error: Could not map validation images to class labels.")
    sys.exit(1)

print(f"🔗 Creating symlinks for {len(mapping)} validation images into 1,000 synset folders...")
for wnid in set(mapping.values()):
    os.makedirs(os.path.join(target_val, wnid), exist_ok=True)

count = 0
for img_id, wnid in mapping.items():
    src_img = os.path.join(val_src, f"{img_id}.JPEG")
    dst_img = os.path.join(target_val, wnid, f"{img_id}.JPEG")
    if not os.path.exists(dst_img) and os.path.exists(src_img):
        os.symlink(src_img, dst_img)
        count += 1

print(f"✅ Created {count} validation symlinks across {len(os.listdir(target_val))} synset folders.")
EOF

# 4. Final Verification
python3 - << 'EOF'
import os

target_dir = "/kaggle/working/data/imagenet"
train_dir = os.path.join(target_dir, "train")
val_dir = os.path.join(target_dir, "val")

n_train = len([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
n_val = len([d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))])

print(f"📊 ImageNet Verification:")
print(f"   • Train synset classes: {n_train} / 1000")
print(f"   • Val synset classes  : {n_val} / 1000")

assert n_train == 1000, f"Expected 1000 train classes, found {n_train}"
assert n_val == 1000, f"Expected 1000 val classes, found {n_val}"

print("🎉 ImageNet-1K setup verified and ready!")
EOF
