import matplotlib.pyplot as plt
import numpy as np

# Set consistent, publication-ready plot styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 9.5,
    'figure.titlesize': 14,
    'axes.grid': True,
    'grid.alpha': 0.35,
    'grid.linestyle': '--'
})

shots_16 = [1, 2, 4, 8, 16]
shots_32 = [1, 2, 4, 8, 16, 32]
shots_indices_16 = np.arange(len(shots_16))
shots_indices_32 = np.arange(len(shots_32))

# -------------------------------------------------------------
# 1. FGVC-Aircraft SOTA Comparison Figure
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=300)
ax.axhline(y=24.7, color='crimson', linestyle='--', linewidth=1.5, label='Zero-Shot CLIP (24.7%)')
ax.plot(shots_indices_16, [26.2, 28.1, 29.7, 37.0, 40.1], marker='v', color='#7f7f7f', linestyle=':', label='CoOp (M=4)')
ax.plot(shots_indices_16, [28.8, 32.8, 35.7, 39.5, 44.6], marker='^', color='#8c564b', linestyle=':', label='TIP-Adapter-F')
ax.plot(shots_indices_16, [28.6, 31.1, 35.3, 41.4, 46.7], marker='s', color='#9467bd', linestyle=':', label='PLOT++')
ax.plot(shots_indices_16, [31.3, 32.7, 33.4, 40.3, 44.9], marker='d', color='#e377c2', linestyle=':', label='TaskRes')
ax.plot(shots_indices_16, [30.2, 33.2, 37.9, 45.7, 54.7], marker='o', color='#2ca02c', linewidth=2.2, label='CLIP-LoRA (Paper, 2024)')

# Our runs on FGVC
ax.plot(shots_indices_32, [21.23, 28.58, 34.86, 43.13, 54.18, 66.35], marker='x', color='#ff7f0e', linestyle='--', label='Run 1 (Infix CoOp, SquarePad)')
ax.plot(shots_indices_32, [29.54, 34.09, 39.12, 46.64, 57.12, 67.85], marker='h', color='#1f77b4', linestyle='--', label='Run 6 (Pad, kg=2)')
ax.plot(shots_indices_32, [31.13, 35.15, 39.83, 47.50, 59.10, 69.44], marker='*', color='#1a237e', linewidth=2.5, markersize=9, label='Run 6 (Crop 0.5, kg=10, Ours)')

ax.set_xticks(shots_indices_32)
ax.set_xticklabels([str(s) for s in shots_32])
ax.set_xlabel('Number of Labeled Training Shots per Class ($k$)')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_title('FGVC-Aircraft Few-Shot Benchmark vs. Literature Baselines')
ax.legend(loc='lower right', framealpha=0.92)
plt.tight_layout()
plt.savefig('docs/figures/fig_fgvc_sota.png')
plt.close()

# -------------------------------------------------------------
# 2. EuroSAT SOTA Comparison Figure
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=300)
ax.axhline(y=47.5, color='crimson', linestyle='--', linewidth=1.5, label='Zero-Shot CLIP (47.5%)')
ax.plot(shots_indices_16, [50.9, 66.2, 65.8, 74.7, 83.5], marker='v', color='#7f7f7f', linestyle=':', label='CoOp (M=4)')
ax.plot(shots_indices_16, [67.8, 73.2, 76.8, 81.3, 85.9], marker='^', color='#8c564b', linestyle=':', label='TIP-Adapter-F')
ax.plot(shots_indices_16, [65.4, 76.8, 83.2, 88.4, 92.0], marker='s', color='#9467bd', linestyle=':', label='PLOT++')
ax.plot(shots_indices_16, [72.3, 82.7, 84.9, 89.7, 92.1], marker='o', color='#2ca02c', linewidth=2.2, label='CLIP-LoRA (Paper, 2024)')

# Our run on EuroSAT
ax.plot(shots_indices_32, [79.35, 82.85, 90.03, 91.52, 93.13, 94.84], marker='*', color='#1a237e', linewidth=2.5, markersize=9, label='Run 6 (Crop 0.5, kg=10, Ours)')

ax.set_xticks(shots_indices_32)
ax.set_xticklabels([str(s) for s in shots_32])
ax.set_xlabel('Number of Labeled Training Shots per Class ($k$)')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_title('EuroSAT Remote Sensing Few-Shot Benchmark vs. Literature Baselines')
ax.legend(loc='lower right', framealpha=0.92)
plt.tight_layout()
plt.savefig('docs/figures/fig_eurosat_sota.png')
plt.close()

# -------------------------------------------------------------
# 3. Stanford Cars SOTA Comparison Figure
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=300)
ax.axhline(y=65.3, color='crimson', linestyle='--', linewidth=1.5, label='Zero-Shot CLIP (65.3%)')
ax.plot(shots_indices_16, [67.1, 70.5, 73.4, 76.8, 79.1], marker='v', color='#7f7f7f', linestyle=':', label='CoOp (M=4)')
ax.plot(shots_indices_16, [67.1, 70.8, 74.1, 78.3, 82.3], marker='^', color='#8c564b', linestyle=':', label='TIP-Adapter-F')
ax.plot(shots_indices_16, [68.8, 73.2, 76.3, 81.3, 84.6], marker='s', color='#9467bd', linestyle=':', label='PLOT++')
ax.plot(shots_indices_16, [70.1, 73.2, 77.4, 82.1, 86.3], marker='o', color='#2ca02c', linewidth=2.2, label='CLIP-LoRA (Paper, 2024)')

# Our lab runs on Stanford Cars
ax.plot(shots_indices_32, [45.85, 56.93, 68.95, 76.85, 84.35, 87.68], marker='x', color='#d62728', linestyle='--', label='Run 1 (Infix CoOp+Ord)')
ax.plot(shots_indices_32, [69.30, 72.39, 76.34, 80.14, 84.89, 88.01], marker='d', color='#ff7f0e', linestyle='--', label='Run 2 (Plain LoRA)')
ax.plot(shots_indices_32, [59.31, 64.85, 72.35, 78.82, 85.50, 88.50], marker='p', color='#9c27b0', linestyle='--', label='Run 3 (CoOp-CSC Dual)')
ax.plot(shots_indices_32, [45.74, 58.91, 70.05, 78.13, 85.33, 88.82], marker='h', color='#009688', linestyle='--', label='Run 4 (Plain LoRA+ResCls)')
ax.plot(shots_indices_32, [70.57, 74.48, 78.63, 82.52, 86.14, 88.93], marker='*', color='#1a237e', linewidth=2.5, markersize=9, label='Run 6 (Crop 0.5, kg=10, Ours)')

ax.set_xticks(shots_indices_32)
ax.set_xticklabels([str(s) for s in shots_32])
ax.set_xlabel('Number of Labeled Training Shots per Class ($k$)')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_title('Stanford Cars Few-Shot Benchmark vs. Literature Baselines & Lab Runs')
ax.legend(loc='lower right', framealpha=0.92)
plt.tight_layout()
plt.savefig('docs/figures/fig_cars_sota.png')
plt.close()

# -------------------------------------------------------------
# 4. Walnut Quality Grading (Comparison with main4 2.2)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=300)
ax.axhline(y=22.26, color='crimson', linestyle='--', linewidth=1.5, label='Zero-Shot CLIP (22.26%)')
ax.plot(shots_indices_32, [35.28, 36.64, 43.05, 50.08, 55.21, 60.37], marker='x', color='#d62728', linestyle='--', label='Run 1 (Infix CoOp+Ord, main4)')
ax.plot(shots_indices_32, [38.42, 41.76, 44.25, 48.95, 57.54, 62.20], marker='d', color='#ff7f0e', linestyle='--', label='Run 2 (Plain LoRA, main4)')
ax.plot(shots_indices_32, [33.02, 35.70, 41.49, 47.90, 55.32, 60.49], marker='p', color='#9c27b0', linestyle='--', label='Run 3 (CoOp-CSC Dual, main4)')
ax.plot(shots_indices_32, [34.62, 36.21, 42.39, 49.73, 54.78, 60.14], marker='h', color='#009688', linestyle='--', label='Run 4 (Plain LoRA+ResCls, main4)')
ax.plot(shots_indices_32, [36.17, 36.60, 44.95, 50.23, 56.72, 62.35], marker='s', color='#2ca02c', linestyle='--', label='Run 5 (MLLM Feat-LoRA, main4)')
ax.plot(shots_indices_32, [29.66, 36.09, 42.29, 51.07, 55.07, 62.36], marker='o', color='#1f77b4', linestyle=':', label='Run 6 (SquarePad, kg=10)')
ax.plot(shots_indices_32, [31.14, 36.52, 43.73, 52.30, 57.79, 62.61], marker='*', color='#1a237e', linewidth=2.5, markersize=9, label='Run 6 (Crop 0.5, kg=10, Ours)')

ax.set_xticks(shots_indices_32)
ax.set_xticklabels([str(s) for s in shots_32])
ax.set_xlabel('Number of Labeled Training Shots per Class ($k$)')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_title('Walnut Quality Grading: Run 6 vs. Report 4 Paradigms')
ax.legend(loc='lower right', framealpha=0.92)
plt.tight_layout()
plt.savefig('docs/figures/fig_walnut_comparison.png')
plt.close()

# -------------------------------------------------------------
# 5. Piarom Date Shape Grading (Comparison with main4 2.2)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=300)
ax.axhline(y=24.91, color='crimson', linestyle='--', linewidth=1.5, label='Zero-Shot CLIP (24.91%)')
ax.plot(shots_indices_32, [30.42, 41.45, 48.08, 58.30, 67.60, 69.83], marker='x', color='#d62728', linestyle='--', label='Run 1 (Infix CoOp+Ord, main4)')
ax.plot(shots_indices_32, [29.31, 40.77, 51.49, 60.22, 68.15, 70.32], marker='d', color='#ff7f0e', linestyle='--', label='Run 2 (Plain LoRA, main4)')
ax.plot(shots_indices_32, [29.43, 39.90, 48.27, 55.51, 64.87, 69.52], marker='p', color='#9c27b0', linestyle='--', label='Run 3 (CoOp-CSC Dual, main4)')
ax.plot(shots_indices_32, [34.88, 41.88, 50.43, 57.37, 66.67, 69.27], marker='h', color='#009688', linestyle='--', label='Run 4 (Plain LoRA+ResCls, main4)')
ax.plot(shots_indices_32, [28.93, 39.34, 40.46, 52.23, 69.27, 71.50], marker='s', color='#2ca02c', linestyle='--', label='Run 5 (MLLM Feat-LoRA, main4)')
ax.plot(shots_indices_32, [34.40, 44.76, 48.84, 61.78, 66.59, 74.96], marker='*', color='#1a237e', linewidth=2.5, markersize=9, label='Run 6 (Crop 0.5, kg=10, Ours)')

ax.set_xticks(shots_indices_32)
ax.set_xticklabels([str(s) for s in shots_32])
ax.set_xlabel('Number of Labeled Training Shots per Class ($k$)')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_title('Piarom Date Shape Grading: Run 6 vs. Report 4 Paradigms')
ax.legend(loc='lower right', framealpha=0.92)
plt.tight_layout()
plt.savefig('docs/figures/fig_piarom_comparison.png')
plt.close()

# -------------------------------------------------------------
# 6. Newly Evaluated Agricultural Benchmarks (Peanut, Nokhod, Lobia)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.4), dpi=300)
# Peanut
ax.plot(shots_indices_32, [64.90, 73.57, 79.93, 84.22, 88.52, 90.88], marker='x', color='#ff7f0e', linestyle='--', label='Peanut: Run 1 (Crop 0.5)')
ax.plot(shots_indices_32, [59.60, 72.98, 78.10, 86.39, 89.64, 90.18], marker='d', color='#9c27b0', linestyle='-.', label='Peanut: Run 2 (Plain LoRA)')
ax.plot(shots_indices_32, [58.54, 70.12, 79.20, 86.51, 90.48, 91.75], marker='o', color='#d62728', linewidth=2.0, label='Peanut: Run 6 (Crop 0.5)')

# Nokhod
ax.plot(shots_indices_32, [54.56, 67.43, 74.38, 79.85, 84.33, 89.30], marker='p', color='#17becf', linestyle='-.', label='Nokhod: Run 2 (Plain LoRA)')
ax.plot(shots_indices_32, [60.08, 69.16, 75.42, 79.38, 85.34, 89.39], marker='s', color='#2ca02c', linewidth=2.0, label='Nokhod: Run 6 (Crop 0.5)')

# Lobia Ghermez
ax.plot(shots_indices_32, [48.39, 60.11, 62.81, 74.80, 82.59, 86.69], marker='v', color='#e377c2', linestyle='-.', label='Lobia: Run 2 (Plain LoRA)')
ax.plot(shots_indices_32, [49.76, 58.66, 65.40, 74.95, 83.68, 86.87], marker='^', color='#1a237e', linewidth=2.0, label='Lobia: Run 6 (Crop 0.5)')

ax.set_xticks(shots_indices_32)
ax.set_xticklabels([str(s) for s in shots_32])
ax.set_xlabel('Number of Labeled Training Shots per Class ($k$)')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_title('Few-Shot Trajectories on Peanut, Nokhod, and Lobia Ghermez')
ax.legend(loc='lower right', framealpha=0.92, ncol=2, fontsize=8.8)
plt.tight_layout()
plt.savefig('docs/figures/fig_peanut_nokhod_lobia.png')
plt.close()

print('All 6 comparison figures generated successfully!')
