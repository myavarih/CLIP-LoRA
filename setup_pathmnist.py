#!/usr/bin/env python3
"""
setup_pathmnist.py: Automated setup for PathMNIST (Colorectal Histopathology) on Kaggle.
- Locates pathmnist.npz under /kaggle/input (e.g. medmnist datasets) or auto-downloads from Zenodo (~205MB).
- Extracts all 107,180 RGB histopathology patches into /kaggle/working/data/PathMNIST/images
- Generates official benchmark split_zhou_PathMNIST.json across 9 canonical colorectal tissue classes:
    0: adipose tissue
    1: background
    2: debris
    3: lymphocytes
    4: mucus
    5: smooth muscle
    6: normal colon mucosa
    7: cancer-associated stroma
    8: colorectal adenocarcinoma epithelium
"""
import os
import sys
import json
import urllib.request
import numpy as np
from PIL import Image

ZENODO_URL = "https://zenodo.org/records/6496656/files/pathmnist.npz"

CLASS_NAMES = [
    'adipose tissue',
    'background',
    'debris',
    'lymphocytes',
    'mucus',
    'smooth muscle',
    'normal colon mucosa',
    'cancer-associated stroma',
    'colorectal adenocarcinoma epithelium'
]

def find_npz_path():
    candidates = [
        '/kaggle/input/pathmnist.npz',
        '/kaggle/input/pathmnist/pathmnist.npz',
        '/kaggle/input/medmnist/pathmnist.npz',
        '/kaggle/input/medmnist-v2/pathmnist.npz',
        './data/pathmnist.npz',
        './pathmnist.npz'
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    # Search /kaggle/input if exists
    if os.path.exists('/kaggle/input'):
        for root, dirs, files in os.walk('/kaggle/input'):
            if 'pathmnist.npz' in files:
                return os.path.join(root, 'pathmnist.npz')

    return None

def download_pathmnist(target_path):
    print(f"[*] Downloading pathmnist.npz (~205MB) from Zenodo...")
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    def reporthook(count, block_size, total_size):
        if total_size > 0:
            percent = int(count * block_size * 100 / total_size)
            sys.stdout.write(f"\r    Progress: {percent}% ({count * block_size / 1e6:.1f} MB / {total_size / 1e6:.1f} MB)")
            sys.stdout.flush()
    urllib.request.urlretrieve(ZENODO_URL, target_path, reporthook)
    print("\n[✓] Download completed successfully.")

def main():
    npz_path = find_npz_path()
    if npz_path is None:
        download_dest = '/kaggle/working/data/pathmnist.npz' if os.path.exists('/kaggle/working') else './data/pathmnist.npz'
        download_pathmnist(download_dest)
        npz_path = download_dest

    print(f"[*] Loading PathMNIST archive from: {npz_path}")
    data = np.load(npz_path)

    out_base = '/kaggle/working/data/PathMNIST' if os.path.exists('/kaggle/working') else os.path.abspath('./data/PathMNIST')
    image_dir = os.path.join(out_base, 'images')
    os.makedirs(image_dir, exist_ok=True)

    # Symlink lowercase aliases
    data_parent = os.path.dirname(out_base)
    for alias in ['pathmnist', 'histopathology']:
        alias_path = os.path.join(data_parent, alias)
        if not os.path.lexists(alias_path):
            try:
                os.symlink(out_base, alias_path)
            except OSError:
                pass

    split_zhou = {'train': [], 'val': [], 'test': []}

    print("[*] Unpacking images and structuring benchmark split...")
    for split in ['train', 'val', 'test']:
        images = data[f'{split}_images']
        labels = data[f'{split}_labels'].squeeze()
        n_samples = len(images)
        print(f"    Extracting {split} set ({n_samples} images)...")

        for idx in range(n_samples):
            fname = f"{split}_{idx:06d}.png"
            dst_path = os.path.join(image_dir, fname)

            if not os.path.lexists(dst_path):
                img = Image.fromarray(images[idx])
                img.save(dst_path)

            lbl = int(labels[idx])
            cname = CLASS_NAMES[lbl]
            split_zhou[split].append([fname, lbl, cname])

    split_path = os.path.join(out_base, 'split_zhou_PathMNIST.json')
    with open(split_path, 'w', encoding='utf-8') as fp:
        json.dump(split_zhou, fp, indent=2)

    print(f"[✓] Created official PathMNIST split at: {split_path}")
    print(f"    Train images: {len(split_zhou['train'])}")
    print(f"    Val images:   {len(split_zhou['val'])}")
    print(f"    Test images:  {len(split_zhou['test'])}")
    print(f"    Total images: {len(split_zhou['train']) + len(split_zhou['val']) + len(split_zhou['test'])}")
    print(f"[✓] PathMNIST setup complete and ready for few-shot benchmarking!")

if __name__ == '__main__':
    main()
