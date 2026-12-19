# Data Augmentation & Crop Scale Analysis in Few-Shot CLIP Benchmarks

This document details the code proof, configuration inheritance, architectural rationale, and empirical visualizations for the `(0.08, 1.0)` `RandomResizedCrop` scale used in **CoOp** and across the vision-language adaptation literature, contrasting benchmark datasets with isolated fine-grained targets.

---

## 1. Why `scale=(0.08, 1.0)` is Highly Effective on Standard Benchmark Datasets

In the original CoOp paper (Zhou et al., IJCV 2022), Context Optimization was benchmarked on **11 standard computer vision datasets**:
* **ImageNet-1K** & **Caltech-101** (Generic object recognition)
* **OxfordPets** & **Flowers-102** (Fine-grained biology)
* **Food-101** (Food categories)
* **StanfordCars** & **FGVC-Aircraft** (Fine-grained vehicles & aircraft)
* **SUN397** (Scene recognition)
* **DTD** (Describable Textures Dataset)
* **EuroSAT** (Satellite earth observation)
* **UCF-101** (Action video frames)

![Why Crop Scale Works on Benchmark Datasets vs Fails on Isolated Objects](figures/why_crop_scale_works_imagenet_vs_finegrained.png)

### The 4 Core Reasons Benchmark Datasets Thrive Under `scale=(0.08, 1.0)`:

#### A. Dense Semantic Coverage (Textures, Scenes, Food, Satellite)
* **DTD (Textures)**: Every square patch of a striped, marbled, or dotted texture is equally valid. An 8% crop retains 100% of the class-defining texture features.
* **SUN397 (Scenes)**: In a "kitchen", "bedroom", or "forest", visual cues are distributed across the entire frame (cabinet doors, bedsheets, foliage).
* **Food-101 (Plates)**: As shown in Row 2 above, an 8%–15% crop into a pizza captures pepperoni, melted cheese, sauce, or crust. CLIP's confidence for `'pizza'` remains at **99.9%** because food presentation is naturally dense and scale-invariant.
* **EuroSAT (Terrain)**: Satellite images of forests, agricultural fields, or rivers are stationary processes where an 8% crop is still agricultural land or forest.

#### B. Virtual Optical Zoom into Fine-Grained Discriminative Parts
* On **OxfordPets** (Row 1 above), an 8%–15% crop isolates the dog's snout, eye, or fur pattern. When upscaled by bicubic interpolation to $224 \times 224$, the Vision Transformer receives high-resolution patch tokens of micro-textures rather than a tiny downscaled silhouette.
* On **FGVC-Aircraft** and **StanfordCars**, fine-grained sub-models (e.g. Boeing 737-300 vs 737-800 or BMW 3-series vs 5-series) differ primarily by **winglets, engine cowlings, or headlight grills**. Downsampling the full vehicle to $224 \times 224$ turns winglets into a 2-pixel blur, whereas an aggressive crop focuses the model directly on the discriminating component.

#### C. Breaking Background Shortcut Memorization
* In natural photography, objects are strongly correlated with context (e.g., dogs on green lawns, cows in pastures, boats on open water).
* If a few-shot model only sees full images, prompt tuning can latch onto the green lawn shortcut to predict "dog". Aggressive cropping down to 8% isolates the fur or torso without the background, forcing the model to rely on intrinsic class features.

#### D. High Receptive Occupancy
* In OxfordPets and Flowers-102, photographers naturally compose shots with the subject filling 70% to 90% of the viewfinder. Thus, a random crop drawn from $\mathcal{U}(0.08, 1.0)$ almost certainly intersects the object.

---

## 2. Why `scale=(0.08, 1.0)` Fails on Isolated / Centered Fine-Grained Objects

When shifting from natural photographic benchmarks (ImageNet/Food-101) to **controlled lab/industrial inspection** (such as `walnut` or `piarom_shape`):

![Crop Scale Comparison on Isolated Objects](figures/crop_scale_comparison_proof.png)

1. **Object Dropping & Supervised Poisoning**:
   * Isolated objects sit centered on an empty, featureless canvas or conveyor belt.
   * An 8% crop ($\approx 28\%$ of each side) drawn from the perimeter captures **only empty black/white background margin** (Row 3 in the comparison).
   * In few-shot adaptation (1-shot to 16-shot), every batch gradient has immense leverage. Forcing the cross-entropy loss to optimize prompt tokens or LoRA weights to output "Piarom Date" or "Walnut" on pure background noise degrades multimodal alignment and induces catastrophic overfitting.
2. **Aspect Ratio Erasure**:
   * Agricultural and industrial grading depends on geometric ratios (length-to-width ratio, elongation, roundness).
   * `RandomResizedCrop` samples aspect ratios $r \in [3/4, 4/3]$ and stretches/squashes the result back into a square $224 \times 224$ grid, corrupting geometric sorting criteria.

---

## 3. Quantitative Evidence Across Pipelines

| Dataset / Domain | Input Receptive Field | Target Class Probability (Zero-Shot CLIP ViT-B/16) | Prediction Top-1 | Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **OxfordPets** (Labrador) | Full Image ($224 \times 224$) | **98.6%** | `dog` | Excellent |
| **OxfordPets** (Labrador) | 14.5% Crop (Small) | **95.8%** | `dog` | **Highly Robust** (Part-level cues work) |
| **Food-101** (Pizza) | Full Image ($224 \times 224$) | **99.9%** | `pizza` | Excellent |
| **Food-101** (Pizza) | 15.0% Crop (Small) | **99.9%** | `pizza` | **Highly Robust** (Dense texture works) |
| **Piarom Date** | Full Image ($224 \times 224$) | **99.7%** | `date fruit` | Excellent |
| **Piarom Date** | 7.9% Crop (CoOp Lower Bound) | **12.8%** | `empty background` | **Catastrophic Failure** (Misses object) |
| **Walnut** | Full Image ($224 \times 224$) | **100.0%** | `walnut` | Excellent |
| **Walnut** | 7.9% Crop (CoOp Lower Bound) | **6.3%** | `abstract texture` | **Catastrophic Failure** (Misses object) |

---

## 4. Code Implementation Summary

* **CoOp / Dassl Default**: [`dassl/config/defaults.py#L20`](https://github.com/KaiyangZhou/Dassl.pytorch/blob/master/dassl/config/defaults.py#L20) sets `_C.INPUT.RRCROP_SCALE = (0.08, 1.0)`.
* **Tip-Adapter Floor**: [`Tip-Adapter/main.py#L120`](https://github.com/gaopengcuhk/Tip-Adapter/blob/main/main.py#L120) raises the lower bound to `scale=(0.50, 1.0)` to ensure cache keys always retain the target object.
* **SquarePad Pipeline**: Completely eliminates cropping via zero-padding to square canvas, preserving 100% of object geometry.
