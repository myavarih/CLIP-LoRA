#!/usr/bin/env bash
# ==============================================================================
# setup_food101.sh
#
# Automated dataset preparation and benchmark split generator for Food-101
# on Kaggle (/kaggle/input/datasets/kmader/food41).
# ==============================================================================

set -euo pipefail

DATA_TARGET="/kaggle/working/data/Food101"
mkdir -p "$DATA_TARGET"
ln -sfn "$DATA_TARGET" "/kaggle/working/data/food101"

# 1. Resolve source path
FOOD_SRC="/kaggle/input/datasets/kmader/food41"
if [ ! -d "$FOOD_SRC" ]; then
    FOOD_SRC=$(find /kaggle/input -type d -path "*food41*" 2>/dev/null | head -n 1)
fi

if [ -z "$FOOD_SRC" ] || [ ! -d "$FOOD_SRC" ]; then
    echo "❌ Error: Could not locate Food-41 / Food-101 dataset under /kaggle/input"
    exit 1
fi

echo "Using Food source directory: $FOOD_SRC"

# 2. Symlink images folder
if [ -d "$FOOD_SRC/images" ]; then
    ln -sfn "$FOOD_SRC/images" "$DATA_TARGET/images"
else
    ln -sfn "$FOOD_SRC" "$DATA_TARGET/images"
fi

# 3. Create split_zhou_Food101.json if it doesn't exist
python3 - << 'EOF'
import os
import json
import random

target_dir = "/kaggle/working/data/Food101"
split_file = os.path.join(target_dir, "split_zhou_Food101.json")
img_dir = os.path.join(target_dir, "images")

if os.path.exists(split_file):
    print("✅ split_zhou_Food101.json already exists.")
else:
    print("⚙️ Generating split_zhou_Food101.json...")
    classes = sorted([
        d for d in os.listdir(img_dir)
        if os.path.isdir(os.path.join(img_dir, d)) and not d.startswith('.')
    ])
    
    train_items, val_items, test_items = [], [], []
    random.seed(42)

    for label_idx, cname in enumerate(classes):
        cdir = os.path.join(img_dir, cname)
        imgs = sorted([
            f for f in os.listdir(cdir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        random.shuffle(imgs)

        n_train = int(len(imgs) * 0.5)
        n_val = int(len(imgs) * 0.2)
        
        for im in imgs[:n_train]:
            train_items.append([f"{cname}/{im}", label_idx, cname])
        for im in imgs[n_train:n_train+n_val]:
            val_items.append([f"{cname}/{im}", label_idx, cname])
        for im in imgs[n_train+n_val:]:
            test_items.append([f"{cname}/{im}", label_idx, cname])

    split_data = {"train": train_items, "val": val_items, "test": test_items}
    with open(split_file, "w") as f:
        json.dump(split_data, f)
    print(f"✅ Generated split with {len(classes)} classes (train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)})")
EOF

# 4. Verify setup
echo "✅ Food-101 ready at $DATA_TARGET"
echo "   Classes found: $(ls -1 "$DATA_TARGET/images" | wc -l)"
