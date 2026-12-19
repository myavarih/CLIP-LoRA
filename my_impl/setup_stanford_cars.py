#!/usr/bin/env python3
"""
setup_stanford_cars.py

Automated dataset locator, symlinker, and official benchmark split downloader
for Stanford Cars on Kaggle (eduardo4jesus/stanford-cars-dataset).
"""

import os
import shutil
import subprocess

def setup_stanford_cars(input_root='/kaggle/input', working_root='/kaggle/working/data'):
    print(f"🔍 Inspecting {input_root} for Stanford Cars...")

    train_dir = None
    test_dir = None

    # 1. Fast detection of train and test directories containing .jpg files
    for root, dirs, files in os.walk(input_root):
        has_jpg = any(f.lower().endswith('.jpg') for f in files[:10])
        if has_jpg:
            lower_root = root.lower()
            if 'train' in lower_root and train_dir is None:
                train_dir = root
                print(f"  👉 Found Train directory: {train_dir}")
            elif 'test' in lower_root and test_dir is None:
                test_dir = root
                print(f"  👉 Found Test directory:  {test_dir}")
                
        if train_dir and test_dir:
            break

    if not train_dir or not test_dir:
        input_contents = os.listdir(input_root) if os.path.exists(input_root) else []
        raise RuntimeError(
            f"Could not find both train and test folders in {input_root}. "
            f"Detected items in {input_root}: {input_contents}"
        )

    # 2. Setup target working directory
    target_data = os.path.join(working_root, 'StanfordCars')
    os.makedirs(target_data, exist_ok=True)

    # Also create lowercase alias 'stanford_cars' for compatibility
    alias_path = os.path.join(working_root, 'stanford_cars')
    if not os.path.exists(alias_path):
        try:
            os.symlink(target_data, alias_path)
        except OSError:
            pass

    # 3. Create clean symlinks for cars_train and cars_test
    for name, src in [('cars_train', train_dir), ('cars_test', test_dir)]:
        dst = os.path.join(target_data, name)
        if os.path.islink(dst) or os.path.exists(dst):
            if os.path.islink(dst):
                os.unlink(dst)
            else:
                shutil.rmtree(dst)
        os.symlink(src, dst)
        print(f"🔗 Linked: {dst} -> {src}")

    # 4. Download official split_zhou_StanfordCars.json if missing
    split_path = os.path.join(target_data, 'split_zhou_StanfordCars.json')
    if not os.path.exists(split_path):
        print("📥 Downloading split_zhou_StanfordCars.json via gdown...")
        subprocess.run(['pip', 'install', '-q', 'gdown'], check=True)
        subprocess.run(['gdown', '1ObCFbaAgVu0I-k_Au-gIUcefirdAuizT', '-O', split_path], check=True)

    # 5. Sanity Check & Verification
    train_count = len(os.listdir(os.path.join(target_data, 'cars_train')))
    test_count = len(os.listdir(os.path.join(target_data, 'cars_test')))
    split_size = os.path.getsize(split_path) / (1024 * 1024)

    print("\n" + "=" * 55)
    print("📊 STANFORD CARS SETUP VERIFICATION")
    print("=" * 55)
    print(f"✅ Train images accessible: {train_count} (expected: ~8144)")
    print(f"✅ Test images accessible:  {test_count} (expected: ~8041)")
    print(f"✅ Split file size:         {split_size:.2f} MB")
    print("=" * 55)
    print("🎉 Stanford Cars is ready to train!\n")

if __name__ == '__main__':
    setup_stanford_cars()
