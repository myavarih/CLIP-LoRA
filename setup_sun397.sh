#!/usr/bin/env bash
# ==============================================================================
# setup_sun397.sh
#
# Automated dataset preparation and benchmark split resolver for SUN397 on Kaggle.
# Automatically locates the directory containing class folder 'a/abbey' and links
# it to /kaggle/working/data/SUN397/SUN397 so all split paths resolve 100%.
# ==============================================================================

set -euo pipefail

DATA_TARGET="/kaggle/working/data/SUN397"
mkdir -p "$DATA_TARGET"
ln -sfn "$DATA_TARGET" "/kaggle/working/data/sun397"
python3 - << 'EOF'
import os
import sys
import shutil

target_dir = "/kaggle/working/data/SUN397"
target_img_dir = os.path.join(target_dir, "SUN397")

print("🔍 Searching for SUN397 image root under /kaggle/input...")
target_img = "sun_ajkqrqitspwywirx.jpg"
found_img = None
abbey_dir = None

for root, dirs, files in os.walk("/kaggle/input"):
    if target_img in files:
        found_img = os.path.join(root, target_img)
        print(f"👉 Found target image: {found_img}")
        break
    if not abbey_dir and os.path.basename(root) == "abbey":
        abbey_dir = root

if found_img:
    # Structure: <PARENT_OF_A>/a/abbey/sun_ajkqrqitspwywirx.jpg
    parent_of_a = os.path.dirname(os.path.dirname(os.path.dirname(found_img)))
elif abbey_dir:
    print(f"👉 Found abbey directory: {abbey_dir}")
    parent = os.path.dirname(abbey_dir)
    if os.path.basename(parent) == 'a':
        parent_of_a = os.path.dirname(parent)
    else:
        parent_of_a = parent
else:
    # Fallback: search for any directory named SUN397
    sun_dirs = []
    for root, dirs, files in os.walk("/kaggle/input"):
        if os.path.basename(root).lower() == "sun397":
            sun_dirs.append(root)
    if sun_dirs:
        parent_of_a = sorted(sun_dirs, key=len)[-1]
    else:
        raise RuntimeError("❌ Could not find SUN397 images or 'abbey' directory under /kaggle/input!")

print(f"🖼️ Resolved image root: {parent_of_a}")

# Remove existing symlink or directory at target_img_dir
if os.path.islink(target_img_dir) or os.path.exists(target_img_dir):
    if os.path.islink(target_img_dir):
        os.unlink(target_img_dir)
    else:
        shutil.rmtree(target_img_dir)

os.symlink(parent_of_a, target_img_dir)
print(f"🔗 Linked: {target_img_dir} -> {parent_of_a}")

# Also link alias 'images'
alias_images = os.path.join(target_dir, "images")
if os.path.islink(alias_images):
    os.unlink(alias_images)
os.symlink(parent_of_a, alias_images)

# Verify key benchmark image
check_path = os.path.join(target_img_dir, "a", "abbey", "sun_ajkqrqitspwywirx.jpg")
if os.path.exists(check_path):
    print(f"✅ Verified benchmark image exists: {check_path}")
else:
    print(f"⚠️ Warning: {check_path} not found directly, checking subdirectories...")
    for r, d, f in os.walk(target_img_dir):
        if "sun_ajkqrqitspwywirx.jpg" in f:
            real_loc = os.path.join(r, "sun_ajkqrqitspwywirx.jpg")
            print(f"   Found at: {real_loc}")
            break
EOF

# 2. Resolve or generate split_zhou_SUN397.json
python3 - << 'EOF'
import os
import sys
import json
import random

target_dir = "/kaggle/working/data/SUN397"
split_file = os.path.join(target_dir, "split_zhou_SUN397.json")
img_root = os.path.join(target_dir, "SUN397")

# Verify if existing split works with our linked image root
if os.path.exists(split_file) and os.path.getsize(split_file) > 1000:
    try:
        with open(split_file, 'r') as f:
            data = json.load(f)
        sample = data.get("train", [])[0]
        test_path = os.path.join(img_root, sample[0])
        if os.path.exists(test_path):
            print(f"✅ Existing split_zhou_SUN397.json verified and valid ({test_path} exists).")
            sys.exit(0)
        else:
            print(f"⚠️ Existing split points to missing path: {test_path}. Re-evaluating...")
    except Exception as e:
        print(f"⚠️ Error checking existing split: {e}")

# Check if split file is present anywhere in /kaggle/input
found_split = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "split_zhou_SUN397.json" in files:
        cand = os.path.join(root, "split_zhou_SUN397.json")
        try:
            with open(cand, 'r') as f:
                d = json.load(f)
            s = d.get("train", [])[0]
            if os.path.exists(os.path.join(img_root, s[0])):
                found_split = cand
                break
        except Exception:
            pass

if found_split:
    print(f"📋 Found matching split file at {found_split}, copying...")
    import shutil
    shutil.copy(found_split, split_file)
    print("✅ Split file copied successfully.")
    sys.exit(0)

print("⚙️ Generating split_zhou_SUN397.json directly from linked images hierarchy...")
valid_exts = ('.jpg', '.jpeg', '.png')
class_to_images = {}

for root, dirs, files in os.walk(img_root):
    img_files = [f for f in files if f.lower().endswith(valid_exts)]
    if not img_files:
        continue
    rel_dir = os.path.relpath(root, img_root)
    parts = rel_dir.split(os.sep)
    if len(parts) >= 2 and len(parts[0]) == 1:
        cname_parts = parts[1:]
        classname = " ".join(cname_parts[::-1])
    else:
        classname = parts[-1].replace('_', ' ')
        
    if classname not in class_to_images:
        class_to_images[classname] = []
    for f in img_files:
        class_to_images[classname].append(os.path.join(rel_dir, f))

classes = sorted(class_to_images.keys())
print(f"📊 Discovered {len(classes)} classes with total {sum(len(v) for v in class_to_images.values())} images.")

random.seed(42)
train_items, val_items, test_items = [], [], []

for label_idx, cname in enumerate(classes):
    imgs = sorted(class_to_images[cname])
    random.shuffle(imgs)
    n_total = len(imgs)
    n_train = max(1, int(n_total * 0.5))
    n_val = max(1, int(n_total * 0.2))
    
    for im in imgs[:n_train]:
        train_items.append([im, label_idx, cname])
    for im in imgs[n_train:n_train+n_val]:
        val_items.append([im, label_idx, cname])
    for im in imgs[n_train+n_val:]:
        test_items.append([im, label_idx, cname])

split_data = {"train": train_items, "val": val_items, "test": test_items}
with open(split_file, "w") as f:
    json.dump(split_data, f)

print(f"✅ Generated split_zhou_SUN397.json:")
print(f"   Classes: {len(classes)} | Train: {len(train_items)} | Val: {len(val_items)} | Test: {len(test_items)}")
EOF

# 3. Final verification
echo "✅ SUN397 ready at $DATA_TARGET"
python3 -c "
import os, json
target_dir = '$DATA_TARGET'
split = json.load(open(os.path.join(target_dir, 'split_zhou_SUN397.json')))
sample = split['train'][0]
sample_path = os.path.join(target_dir, 'SUN397', sample[0])
print('   First sample:', sample[0])
print('   Full path:', sample_path)
print('   File exists:', os.path.exists(sample_path))
assert os.path.exists(sample_path), f'Sample file {sample_path} does not exist!'
"
