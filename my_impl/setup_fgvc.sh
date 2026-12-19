#!/usr/bin/env bash
# ==============================================================================
# setup_fgvc.sh
#
# Automated dataset preparation and split verification for FGVC-Aircraft
# on Kaggle.
# Specifically validated for:
#   https://www.kaggle.com/datasets/seryouxblaster764/fgvc-aircraft
# ==============================================================================

set -euo pipefail

# 0. Unpack updated my_impl if an archive is provided
if [ -f "/kaggle/input/my_impl.zip" ]; then
    unzip -qo /kaggle/input/my_impl.zip -d /kaggle/working/
elif [ -f "my_impl.zip" ]; then
    unzip -qo my_impl.zip -d /kaggle/working/
fi

TARGET_DIR="/kaggle/working/data/fgvc_aircraft"
mkdir -p "$TARGET_DIR"
ln -sfn "$TARGET_DIR" "/kaggle/working/data/fgvc"

echo "🔍 Locating FGVC-Aircraft dataset under /kaggle/input..."
FGVC_DATA_DIR=""

# 1. Exact Kaggle mount paths (seryouxblaster764/fgvc-aircraft)
POSSIBLE_PATHS=(
    "/kaggle/input/datasets/seryouxblaster764/fgvc-aircraft/fgvc-aircraft-2013b/fgvc-aircraft-2013b/data"
    "/kaggle/input/seryouxblaster764/fgvc-aircraft/fgvc-aircraft-2013b/fgvc-aircraft-2013b/data"
    "/kaggle/input/fgvc-aircraft/fgvc-aircraft-2013b/fgvc-aircraft-2013b/data"
    "/kaggle/input/datasets/seryouxblaster764/fgvc-aircraft/fgvc-aircraft-2013b/data"
    "/kaggle/input/seryouxblaster764/fgvc-aircraft/fgvc-aircraft-2013b/data"
    "/kaggle/input/fgvc-aircraft/fgvc-aircraft-2013b/data"
    "/kaggle/input/fgvcaircraft/data"
    "/kaggle/input/fgvc-aircraft"
)

for p in "${POSSIBLE_PATHS[@]}"; do
    if [ -f "$p/variants.txt" ] || [ -f "$p/images_family_train.txt" ] || [ -d "$p/images" ]; then
        FGVC_DATA_DIR="$p"
        break
    fi
done

# Fallback: search dynamically for families.txt or variants.txt
if [ -z "$FGVC_DATA_DIR" ]; then
    FOUND=$(find /kaggle/input -type f -name "families.txt" -o -name "variants.txt" 2>/dev/null | head -n 1)
    if [ -n "$FOUND" ]; then
        FGVC_DATA_DIR="$(dirname "$FOUND")"
    fi
fi

if [ -z "$FGVC_DATA_DIR" ]; then
    echo "❌ Error: Could not locate FGVC-Aircraft data directory under /kaggle/input"
    exit 1
fi

echo "✅ Located FGVC data directory at: $FGVC_DATA_DIR"

# 2. Symlink images directory
if [ -d "$FGVC_DATA_DIR/images" ]; then
    ln -sfn "$FGVC_DATA_DIR/images" "$TARGET_DIR/images"
    echo "✅ Linked images -> $FGVC_DATA_DIR/images"
elif [ -d "$(dirname "$FGVC_DATA_DIR")/images" ]; then
    ln -sfn "$(dirname "$FGVC_DATA_DIR")/images" "$TARGET_DIR/images"
    echo "✅ Linked images -> $(dirname "$FGVC_DATA_DIR")/images"
else
    FOUND_IMG=$(find /kaggle/input -type d -name "images" 2>/dev/null | head -n 1)
    if [ -n "$FOUND_IMG" ]; then
        ln -sfn "$FOUND_IMG" "$TARGET_DIR/images"
        echo "✅ Linked images -> $FOUND_IMG"
    else
        echo "❌ Error: Could not locate images directory for FGVC-Aircraft"
        exit 1
    fi
fi

# 3. Ensure variants.txt and split .txt files are present
HAS_VARIANTS=true
for f in "variants.txt" "images_variant_train.txt" "images_variant_val.txt" "images_variant_test.txt"; do
    if [ -f "$FGVC_DATA_DIR/$f" ]; then
        ln -sfn "$FGVC_DATA_DIR/$f" "$TARGET_DIR/$f"
        echo "✅ Linked $f -> $FGVC_DATA_DIR/$f"
    else
        HAS_VARIANTS=false
    fi
done

# If variants.txt is missing from data/ but CSV files exist in dataset root, generate them via Python
if [ "$HAS_VARIANTS" = false ]; then
    echo "⚠️ Direct variants.txt not found. Checking for train.csv / val.csv / test.csv..."
    python3 - << 'PYEOF'
import os, sys, pandas as pd

target_dir = "/kaggle/working/data/fgvc_aircraft"

# Search for train.csv
csv_train = None
for root_dir in ["/kaggle/input/datasets/seryouxblaster764/fgvc-aircraft", "/kaggle/input/seryouxblaster764/fgvc-aircraft", "/kaggle/input/fgvc-aircraft"]:
    candidate = os.path.join(root_dir, "train.csv")
    if os.path.exists(candidate):
        csv_train = candidate
        break

if not csv_train:
    # Dynamic search
    import glob
    matches = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if matches:
        csv_train = matches[0]

if not csv_train:
    print("❌ Could not locate train.csv to generate variants split")
    sys.exit(1)

base_csv_dir = os.path.dirname(csv_train)
print(f"📦 Generating variant text splits from CSV files in: {base_csv_dir}")

df_train = pd.read_csv(os.path.join(base_csv_dir, "train.csv"))
df_val = pd.read_csv(os.path.join(base_csv_dir, "val.csv")) if os.path.exists(os.path.join(base_csv_dir, "val.csv")) else None
df_test = pd.read_csv(os.path.join(base_csv_dir, "test.csv")) if os.path.exists(os.path.join(base_csv_dir, "test.csv")) else None

# Combine to extract all 100 classes
all_df = pd.concat([df_train, df_val, df_test], ignore_index=True) if df_val is not None else df_train
class_map = all_df.sort_values("Labels")[["Labels", "Classes"]].drop_duplicates()

variants = class_map["Classes"].tolist()
with open(os.path.join(target_dir, "variants.txt"), "w") as f:
    for v in variants:
        f.write(f"{v}\n")
print(f"✅ Generated variants.txt ({len(variants)} classes)")

for split_name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
    if df is not None:
        out_path = os.path.join(target_dir, f"images_variant_{split_name}.txt")
        with open(out_path, "w") as f:
            for _, row in df.iterrows():
                fname = str(row["filename"]).replace(".jpg", "")
                f.write(f"{fname} {row['Classes']}\n")
        print(f"✅ Generated images_variant_{split_name}.txt ({len(df)} samples)")
PYEOF
fi

# 4. Verify integrity
python3 - << 'EOF'
import os

target_dir = "/kaggle/working/data/fgvc_aircraft"
variants_file = os.path.join(target_dir, "variants.txt")
images_dir = os.path.join(target_dir, "images")

if not os.path.exists(variants_file):
    raise FileNotFoundError(f"Missing variants.txt: {variants_file}")

with open(variants_file, "r") as f:
    variants = [line.strip() for line in f if line.strip()]

print(f"  • Aircraft Variants (Classes): {len(variants)}")

for split_name in ["train", "val", "test"]:
    split_path = os.path.join(target_dir, f"images_variant_{split_name}.txt")
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Missing split file: {split_path}")
    with open(split_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    print(f"  • {split_name.capitalize()} samples: {len(lines)}")
    # Verify first sample
    first_im = lines[0].split()[0] + ".jpg"
    full_im_path = os.path.join(images_dir, first_im)
    if not os.path.exists(full_im_path):
        raise FileNotFoundError(f"Sample image not found: {full_im_path}")

print("🎉 FGVC-Aircraft setup completed successfully!")
EOF
