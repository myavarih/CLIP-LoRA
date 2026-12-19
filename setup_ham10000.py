#!/usr/bin/env python3
"""
setup_ham10000.py: Fast zero-copy setup for HAM10000 (Skin Cancer MNIST) on Kaggle.
- Locates input dataset under /kaggle/input (e.g. kmader/skin-cancer-mnist-ham10000)
- Zero-copy symlinks all 10,015 images into /kaggle/working/data/HAM10000/images
- Generates lesion-aware, non-leaking train/val/test split_zhou_HAM10000.json
"""
import os
import csv
import json
import random
from collections import defaultdict

DX_TO_CNAME = {
    'akiec': 'actinic keratosis',
    'bcc':   'basal cell carcinoma',
    'bkl':   'benign keratosis',
    'df':    'dermatofibroma',
    'mel':   'melanoma',
    'nv':    'melanocytic nevus',
    'vasc':  'vascular lesion'
}

def find_ham_root():
    candidates = [
        '/kaggle/input/skin-cancer-mnist-ham10000',
        '/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000',
        './data/skin-cancer-mnist-ham10000'
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, 'HAM10000_metadata.csv')):
            return c
    
    # Early search across /kaggle/input
    if os.path.exists('/kaggle/input'):
        for root, dirs, files in os.walk('/kaggle/input'):
            if 'HAM10000_metadata.csv' in files:
                return root
    raise FileNotFoundError("Could not locate HAM10000_metadata.csv under /kaggle/input.")

def main():
    ham_root = find_ham_root()
    print(f"[*] Found HAM10000 root at: {ham_root}")

    out_base = '/kaggle/working/data/HAM10000' if os.path.exists('/kaggle') else os.path.abspath('./data/HAM10000')
    image_dir = os.path.join(out_base, 'images')
    os.makedirs(image_dir, exist_ok=True)

    # Symlink lowercase alias
    alias_base = os.path.join(os.path.dirname(out_base), 'ham10000')
    if not os.path.lexists(alias_base):
        try:
            os.symlink(out_base, alias_base)
        except OSError:
            pass

    # 1. Locate image parts
    part_dirs = []
    for name in ['HAM10000_images_part_1', 'HAM10000_images_part_2',
                 'ham10000_images_part_1', 'ham10000_images_part_2']:
        p = os.path.join(ham_root, name)
        if os.path.exists(p):
            part_dirs.append(p)
    
    if not part_dirs:
        # Search for any directory containing .jpg
        for root, dirs, files in os.walk(ham_root):
            if any(f.endswith('.jpg') for f in files):
                part_dirs.append(root)

    print(f"[*] Found image parts: {part_dirs}")

    # 2. Symlink all images
    symlink_count = 0
    for pdir in part_dirs:
        for fname in os.listdir(pdir):
            if fname.lower().endswith('.jpg'):
                src = os.path.join(pdir, fname)
                dst = os.path.join(image_dir, fname)
                if not os.path.lexists(dst):
                    os.symlink(src, dst)
                    symlink_count += 1

    total_images = len([f for f in os.listdir(image_dir) if f.lower().endswith('.jpg')])
    print(f"[✓] Symlinked {symlink_count} new images (total available: {total_images})")

    # 3. Read metadata and group by lesion_id to prevent patient/lesion leakage
    meta_path = os.path.join(ham_root, 'HAM10000_metadata.csv')
    lesions_by_class = defaultdict(lambda: defaultdict(list))
    
    with open(meta_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            lid = row['lesion_id']
            iid = row['image_id']
            dx = row['dx']
            fname = f"{iid}.jpg"
            if os.path.exists(os.path.join(image_dir, fname)):
                lesions_by_class[dx][lid].append(fname)

    # 4. Canonical class alphabetical sorting
    cnames = sorted(list(DX_TO_CNAME.values()))
    cname_to_label = {c: i for i, c in enumerate(cnames)}
    dx_to_label = {dx: cname_to_label[cname] for dx, cname in DX_TO_CNAME.items()}

    print(f"[*] Canonical Classes ({len(cnames)}):")
    for i, c in enumerate(cnames):
        print(f"    {i}: {c}")

    # 5. Deterministic split by lesion_id (70% train, 10% val, 20% test)
    random.seed(1)
    split_zhou = {'train': [], 'val': [], 'test': []}

    for dx, lesion_dict in lesions_by_class.items():
        lbl = dx_to_label[dx]
        cname = DX_TO_CNAME[dx]
        
        lesion_ids = list(lesion_dict.keys())
        random.shuffle(lesion_ids)
        
        n_total = len(lesion_ids)
        n_val = max(1, round(0.10 * n_total))
        n_test = max(1, round(0.20 * n_total))
        n_train = n_total - n_val - n_test

        train_lids = lesion_ids[:n_train]
        val_lids   = lesion_ids[n_train:n_train + n_val]
        test_lids  = lesion_ids[n_train + n_val:]

        for lid in train_lids:
            for im in lesion_dict[lid]:
                split_zhou['train'].append([im, lbl, cname])
        for lid in val_lids:
            for im in lesion_dict[lid]:
                split_zhou['val'].append([im, lbl, cname])
        for lid in test_lids:
            for im in lesion_dict[lid]:
                split_zhou['test'].append([im, lbl, cname])

    split_path = os.path.join(out_base, 'split_zhou_HAM10000.json')
    with open(split_path, 'w', encoding='utf-8') as fp:
        json.dump(split_zhou, fp, indent=2)

    print(f"[✓] Created non-leaking lesion split at: {split_path}")
    print(f"    Train images: {len(split_zhou['train'])}")
    print(f"    Val images:   {len(split_zhou['val'])}")
    print(f"    Test images:  {len(split_zhou['test'])}")
    print(f"[✓] HAM10000 setup complete and ready for few-shot benchmarking!")

if __name__ == '__main__':
    main()
