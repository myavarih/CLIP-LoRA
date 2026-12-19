#!/usr/bin/env python3
"""
setup_bloodmnist.py: Automated setup for BloodMNIST (Peripheral Blood Cell Microscopy) on Kaggle.
- Locates bloodmnist.npz under /kaggle/input (e.g. medmnist or bloodmnist datasets)
  or auto-downloads it from Zenodo (~34MB).
- Extracts all 17,092 RGB microscopic images into /kaggle/working/data/BloodMNIST/images
- Generates official benchmark split_zhou_BloodMNIST.json with 8 canonical leukocyte classes:
    0: basophil
    1: eosinophil
    2: erythroblast
    3: immature granulocyte
    4: lymphocyte
    5: monocyte
    6: neutrophil
    7: platelet
"""
import os
import sys
import json
import urllib.request
import numpy as np
from PIL import Image

ZENODO_URL = "https://zenodo.org/records/6496656/files/bloodmnist.npz"

CLASS_NAMES = [
    'basophil',
    'eosinophil',
    'erythroblast',
    'immature granulocyte',
    'lymphocyte',
    'monocyte',
    'neutrophil',
    'platelet'
]

def find_npz_path():
    candidates = [
        '/kaggle/input/bloodmnist.npz',
        '/kaggle/input/bloodmnist/bloodmnist.npz',
        '/kaggle/input/medmnist/bloodmnist.npz',
        '/kaggle/input/medmnist-v2/bloodmnist.npz',
        './data/bloodmnist.npz',
        './bloodmnist.npz'
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    # Search /kaggle/input if exists
    if os.path.exists('/kaggle/input'):
        for root, dirs, files in os.walk('/kaggle/input'):
            if 'bloodmnist.npz' in files:
                return os.path.join(root, 'bloodmnist.npz')

    return None

def download_bloodmnist(target_path):
    print(f"[*] Downloading bloodmnist.npz (~34MB) from Zenodo...")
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
        download_dest = '/kaggle/working/data/bloodmnist.npz' if os.path.exists('/kaggle/working') else './data/bloodmnist.npz'
        download_bloodmnist(download_dest)
        npz_path = download_dest

    print(f"[*] Loading BloodMNIST archive from: {npz_path}")
    data = np.load(npz_path)

    out_base = '/kaggle/working/data/BloodMNIST' if os.path.exists('/kaggle/working') else os.path.abspath('./data/BloodMNIST')
    image_dir = os.path.join(out_base, 'images')
    os.makedirs(image_dir, exist_ok=True)

    # Symlink lowercase aliases
    data_parent = os.path.dirname(out_base)
    for alias in ['bloodmnist', 'blood_cells']:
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

        for idx in range(len(images)):
            fname = f"{split}_{idx:05d}.png"
            dst_path = os.path.join(image_dir, fname)

            if not os.path.lexists(dst_path):
                img = Image.fromarray(images[idx])
                img.save(dst_path)

            lbl = int(labels[idx])
            cname = CLASS_NAMES[lbl]
            split_zhou[split].append([fname, lbl, cname])

    split_path = os.path.join(out_base, 'split_zhou_BloodMNIST.json')
    with open(split_path, 'w', encoding='utf-8') as fp:
        json.dump(split_zhou, fp, indent=2)

    print(f"[✓] Created official BloodMNIST split at: {split_path}")
    print(f"    Train images: {len(split_zhou['train'])}")
    print(f"    Val images:   {len(split_zhou['val'])}")
    print(f"    Test images:  {len(split_zhou['test'])}")
    print(f"    Total images: {len(split_zhou['train']) + len(split_zhou['val']) + len(split_zhou['test'])}")
    print(f"[✓] BloodMNIST setup complete and ready for few-shot benchmarking!")

if __name__ == '__main__':
    main()
