#!/usr/bin/env bash
# ==============================================================================
# setup_ucf101.sh
#
# Automated dataset preparation and split verification for UCF-101 on Kaggle
# Supports both:
#   1. Raw AVI video clips from matthewjansen/ucf101-action-recognition
#      (extracts middle frames using OpenCV multiprocessing)
#   2. Pre-extracted UCF-101-midframes (symlink or Google Drive download)
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/UCF101"
TARGET_FRAMES_DIR="$TARGET_DIR/UCF-101-midframes"
mkdir -p "$TARGET_DIR"
mkdir -p "$TARGET_FRAMES_DIR"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/ucf101"

echo "========================================================"
echo "🎬 UCF-101 Dataset Preparation & Split Resolver"
echo "📂 Target Directory: $TARGET_DIR"
echo "========================================================"

# 1. Install or verify split_zhou_UCF101.json
SPLIT_DEST="$TARGET_DIR/split_zhou_UCF101.json"

if [ -f "$SPLIT_DEST" ] && [ -s "$SPLIT_DEST" ]; then
    echo "✅ split_zhou_UCF101.json already exists."
elif [ -f "/kaggle/working/my_impl/split_zhou_UCF101.json" ]; then
    echo "📦 Copying pre-packaged split_zhou_UCF101.json from my_impl..."
    cp "/kaggle/working/my_impl/split_zhou_UCF101.json" "$SPLIT_DEST"
elif [ -f "/kaggle/working/split_zhou_UCF101.json" ]; then
    echo "📦 Copying split_zhou_UCF101.json from /kaggle/working..."
    cp "/kaggle/working/split_zhou_UCF101.json" "$SPLIT_DEST"
else
    echo "🌐 Downloading official split_zhou_UCF101.json via Google Drive..."
    curl -s -L "https://drive.usercontent.google.com/download?id=1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y&confirm=t" -o "$SPLIT_DEST" || true
    
    if [ ! -s "$SPLIT_DEST" ] || grep -q "<html" "$SPLIT_DEST" 2>/dev/null; then
        echo "⚠️ Direct curl failed. Attempting gdown..."
        pip install -q gdown || true
        gdown 1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y -O "$SPLIT_DEST" || true
    fi
fi

# 2. Python resolver: Check for existing frames, symlink, or extract from AVI videos
python3 - << 'EOF'
import os
import sys
import json
import shutil
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

target_dir = "/kaggle/working/data/UCF101"
target_frames = os.path.join(target_dir, "UCF-101-midframes")
split_file = os.path.join(target_dir, "split_zhou_UCF101.json")

if not os.path.exists(split_file):
    raise FileNotFoundError(f"Missing split file: {split_file}")

with open(split_file, "r") as f:
    split = json.load(f)

all_items = split.get("train", []) + split.get("val", []) + split.get("test", [])
total_expected = len(all_items)
print(f"📊 Target Split: {len(split.get('train', []))} train, {len(split.get('val', []))} val, {len(split.get('test', []))} test (Total: {total_expected})")

# Map video filename -> relative frame path (e.g. 'v_ApplyEyeMakeup_g01_c01.avi' -> 'Apply_Eye_Makeup/v_ApplyEyeMakeup_g01_c01.jpg')
avi_to_rel = {}
for rel_path, label, cname in all_items:
    avi_name = os.path.basename(rel_path).replace('.jpg', '.avi')
    avi_to_rel[avi_name] = rel_path

# Step A: Check if target directory already contains extracted frames
existing_jpgs = 0
if os.path.exists(target_frames):
    for root, dirs, files in os.walk(target_frames):
        existing_jpgs += sum(1 for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png')))

if existing_jpgs >= total_expected:
    print(f"✅ Found {existing_jpgs} existing frames in {target_frames}. Skipping extraction!")
    sys.exit(0)

# Step B: Check if pre-extracted frames exist under /kaggle/input
found_preextracted = None
if os.path.exists("/kaggle/input"):
    for root, dirs, files in os.walk("/kaggle/input"):
        bname = os.path.basename(root)
        if bname in ["UCF-101-midframes", "ucf-101-midframes", "midframes"] and any(f.endswith('.jpg') for f in files[:5]):
            found_preextracted = root
            break
        if "Apply_Eye_Makeup" in dirs or "ApplyEyeMakeup" in dirs:
            has_jpg = any(f.endswith('.jpg') for f in files[:5])
            if has_jpg:
                found_preextracted = root
                break

if found_preextracted:
    print(f"🔗 Located pre-extracted frames at: {found_preextracted}")
    if os.path.islink(target_frames) or os.path.exists(target_frames):
        if os.path.islink(target_frames):
            os.unlink(target_frames)
        else:
            shutil.rmtree(target_frames)
    os.symlink(found_preextracted, target_frames)
    print(f"✅ Symlinked: {target_frames} -> {found_preextracted}")
    sys.exit(0)

# Step C: Check if a zip file exists in /kaggle/input
found_zip = None
if os.path.exists("/kaggle/input"):
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f.lower() in ["ucf-101-midframes.zip", "ucf101-midframes.zip", "midframes.zip"]:
                found_zip = os.path.join(root, f)
                break
        if found_zip:
            break

if found_zip:
    print(f"📦 Unzipping archive: {found_zip} ...")
    os.system(f"unzip -qo '{found_zip}' -d '{target_dir}'")
    sys.exit(0)

# Step D: Locate raw .avi videos under /kaggle/input
print("🔍 Searching for raw .avi video clips under /kaggle/input...")
avi_files = {}
if os.path.exists("/kaggle/input"):
    for root, dirs, files in os.walk("/kaggle/input"):
        for f in files:
            if f.lower().endswith(".avi"):
                avi_files[f] = os.path.join(root, f)

print(f"📹 Found {len(avi_files)} .avi video files under /kaggle/input.")

if len(avi_files) > 0:
    try:
        import cv2
    except ImportError:
        print("⚠️ opencv-python not installed. Installing opencv-python-headless...")
        os.system("pip install -q opencv-python-headless")
        import cv2

    tasks = []
    for avi_name, rel_path in avi_to_rel.items():
        if avi_name in avi_files:
            src_avi = avi_files[avi_name]
            dst_jpg = os.path.join(target_frames, rel_path)
            tasks.append((src_avi, dst_jpg))

    print(f"🚀 Preparing to extract middle frames for {len(tasks)} videos...")

    def extract_midframe(task):
        src_avi, dst_jpg = task
        if os.path.exists(dst_jpg) and os.path.getsize(dst_jpg) > 0:
            return True
        os.makedirs(os.path.dirname(dst_jpg), exist_ok=True)
        cap = cv2.VideoCapture(src_avi)
        if not cap.isOpened():
            return False
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mid_idx = max(0, n_frames // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            return cv2.imwrite(dst_jpg, frame)
        return False

    num_workers = min(8, max(1, multiprocessing.cpu_count()))
    print(f"⚡ Processing using {num_workers} parallel workers...")
    with multiprocessing.Pool(processes=num_workers) as pool:
        for i, success in enumerate(pool.imap_unordered(extract_midframe, tasks, chunksize=32), 1):
            if i % 2000 == 0 or i == len(tasks):
                print(f"  ⚡ Extracted {i}/{len(tasks)} frames ({i * 100 // len(tasks)}%)...")

    print("✅ Video mid-frame extraction finished successfully!")
    sys.exit(0)

# Step E: If no local videos or frames found, download UCF-101-midframes.zip from Google Drive
print("🌐 No local video/image files found. Downloading pre-extracted UCF-101-midframes.zip (133 MB)...")
zip_dest = "/kaggle/working/UCF-101-midframes.zip"
curl_cmd = "curl -s -L 'https://drive.usercontent.google.com/download?id=10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O&confirm=t' -o " + zip_dest
os.system(curl_cmd)

if not os.path.exists(zip_dest) or os.path.getsize(zip_dest) < 10000000:
    print("⚠️ Direct curl failed or file incomplete. Attempting gdown...")
    os.system("pip install -q gdown")
    os.system(f"gdown 10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O -O '{zip_dest}'")

if os.path.exists(zip_dest) and os.path.getsize(zip_dest) > 10000000:
    print("📦 Extracting UCF-101-midframes.zip...")
    os.system(f"unzip -qo '{zip_dest}' -d '{target_dir}'")
    if os.path.exists(zip_dest):
        os.remove(zip_dest)
else:
    raise RuntimeError("❌ Failed to obtain UCF-101 frames! Please attach the Kaggle dataset or ensure internet is enabled.")
EOF

# 3. Final Integrity Verification
python3 - << 'EOF'
import os
import json

target_dir = "/kaggle/working/data/UCF101"
split_file = os.path.join(target_dir, "split_zhou_UCF101.json")
img_dir = os.path.join(target_dir, "UCF-101-midframes")

if not os.path.exists(split_file):
    raise FileNotFoundError(f"Missing split file: {split_file}")

with open(split_file, "r") as f:
    split = json.load(f)

print("=" * 56)
print("📊 UCF-101 Split Verification:")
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

# Count total extracted frames
total_frames = 0
for root, dirs, files in os.walk(img_dir):
    total_frames += sum(1 for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png')))

print(f"🖼️ Total verified frames in {img_dir}: {total_frames} / 13320")
print("🎉 UCF-101 setup completed successfully!")
print("=" * 56)
EOF
