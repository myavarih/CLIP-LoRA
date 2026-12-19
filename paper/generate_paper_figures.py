import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

os.makedirs('paper/figures', exist_ok=True)

# Publication styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 10.5,
    'axes.titlesize': 11.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 8.2,
    'figure.titlesize': 13.5,
    'axes.grid': True,
    'grid.alpha': 0.35,
    'grid.linestyle': '--'
})

with open('scratch/literature_results.json') as f:
    lit = json.load(f)

dataset_meta = [
    ('caltech101', 'Caltech-101 (Objects, K=100)'),
    ('dtd', 'DTD (Textures, K=47)'),
    ('eurosat', 'EuroSAT (Satellite, K=10)'),
    ('fgvc', 'FGVC-Aircraft (Aviation, K=100)'),
    ('food101', 'Food-101 (Dishes, K=101)'),
    ('oxford_pets', 'Oxford-Pets (Breeds, K=37)'),
    ('stanford_cars', 'Stanford Cars (Vehicles, K=196)'),
    ('sun397', 'SUN397 (Scenes, K=397)'),
    ('imagenet', 'ImageNet-1k (Large-Scale, K=1000)'),
    ('oxford_flowers', 'Oxford Flowers (Flora, K=102)'),
    ('ucf101', 'UCF-101 (Actions, K=101)'),
]

out_base = 'experiments_output'
our_results = {}
for ds_key, _ in dataset_meta:
    summary_path = os.path.join(out_base, f'run6_template_feat_lora_kg10_crop05_{ds_key}', 'all_shots_summary.json')
    our_results[ds_key] = {}
    if os.path.exists(summary_path):
        with open(summary_path) as fp:
            data = json.load(fp)
            if isinstance(data, dict):
                data = [data]
            for item in data:
                s = item['shots']
                seed = item['seed']
                acc = item['final_test_acc']
                our_results[ds_key].setdefault(s, {})[seed] = acc

shots_16 = [1, 2, 4, 8, 16]
shots_32 = [1, 2, 4, 8, 16, 32]
idx_16 = np.arange(len(shots_16))
idx_32 = np.arange(len(shots_32))

c_zs = '#d62728'      # Crimson
c_paper = '#2ca02c'   # Forest Green
c_ours = '#1a237e'    # Deep Navy
c_tip = '#ff7f0e'     # Orange

# =============================================================================
# 1. Multi-Panel Trajectory Grid (4x3 = 12 Panels)
# =============================================================================
fig, axes = plt.subplots(4, 3, figsize=(15, 14), dpi=300)
axes = axes.flatten()

for i, (ds_key, ds_title) in enumerate(dataset_meta):
    ax = axes[i]
    zs = lit.get(ds_key, {}).get('0', {}).get('Zero-Shot CLIP', 0.0)
    ax.axhline(y=zs, color=c_zs, linestyle=':', linewidth=1.5, label=f'Zero-Shot ({zs:.1f}%)')
    
    cl_vals = [lit[ds_key][str(s)]['CLIP-LoRA (Paper)'] for s in shots_16 if str(s) in lit.get(ds_key, {})]
    if len(cl_vals) == 5:
        ax.plot(idx_16, cl_vals, marker='o', color=c_paper, linestyle='--', linewidth=1.8, markersize=5, label='CLIP-LoRA (Paper)')
    
    tip_vals = [lit[ds_key][str(s)].get('TIP-Adapter-F') for s in shots_16 if str(s) in lit.get(ds_key, {})]
    if any(tip_vals):
        ax.plot(idx_16, tip_vals, marker='^', color=c_tip, linestyle=':', linewidth=1.2, markersize=4, alpha=0.7, label='TIP-Adapter-F')

    if ds_key in our_results and our_results[ds_key]:
        our_means = []
        our_stds = []
        valid_indices = []
        for s_idx, s in enumerate(shots_32):
            if s in our_results[ds_key] and len(our_results[ds_key][s]) > 0:
                vals = list(our_results[ds_key][s].values())
                our_means.append(np.mean(vals))
                our_stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
                valid_indices.append(s_idx)
        
        lbl = 'ARL (Ours)' if ds_key != 'imagenet' else 'ARL (Ours, 32-shot †1 seed)'
        ax.plot(valid_indices, our_means, marker='*', color=c_ours, linewidth=2.2, markersize=8, label=lbl)
        if any(our_stds):
            ax.fill_between(valid_indices, np.array(our_means) - np.array(our_stds), np.array(our_means) + np.array(our_stds), color=c_ours, alpha=0.15)
        
        if 16 in our_results[ds_key] and len(cl_vals) == 5:
            delta_16 = np.mean(list(our_results[ds_key][16].values())) - cl_vals[-1]
            sign = '+' if delta_16 >= 0 else ''
            badge_color = 'darkgreen' if delta_16 >= 0 else 'darkred'
            ax.text(0.04, 0.15, f'16-shot Δ: {sign}{delta_16:.2f} pp', transform=ax.transAxes,
                    fontsize=8.5, fontweight='bold', color=badge_color,
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='#f5f5f5', edgecolor=badge_color, alpha=0.85))

    ax.set_xticks(idx_32)
    ax.set_xticklabels([str(s) for s in shots_32])
    ax.set_title(ds_title, fontweight='bold')
    ax.set_xlabel('Shots ($N$)')
    ax.set_ylabel('Top-1 Accuracy (%)')
    ax.legend(loc='lower right', framealpha=0.85, prop={'size': 7.5})

# Panel 12: 11-Dataset Macro Summary
ax12 = axes[11]
all_11 = [ds for ds, _ in dataset_meta]
zs_mean_11 = np.mean([lit[ds]['0']['Zero-Shot CLIP'] for ds in all_11])
cl_mean_11 = [np.mean([lit[ds][str(s)]['CLIP-LoRA (Paper)'] for ds in all_11]) for s in shots_16]
our_mean_11 = [np.mean([np.mean(list(our_results[ds][s].values())) for ds in all_11]) for s in shots_32]

ax12.axhline(y=zs_mean_11, color=c_zs, linestyle=':', linewidth=1.5, label=f'Zero-Shot Mean ({zs_mean_11:.1f}%)')
ax12.plot(idx_16, cl_mean_11, marker='o', color=c_paper, linestyle='--', linewidth=2.0, markersize=6, label='CLIP-LoRA (11-DS Mean)')
ax12.plot(idx_32, our_mean_11, marker='*', color=c_ours, linewidth=2.5, markersize=9, label='ARL Ours (11-DS Mean)')

delta_avg_1 = our_mean_11[0] - cl_mean_11[0]
delta_avg_4 = our_mean_11[2] - cl_mean_11[2]
delta_avg_16 = our_mean_11[4] - cl_mean_11[4]
ax12.text(0.04, 0.16, f'1-shot Δ: +{delta_avg_1:.2f} pp\n4-shot Δ: +{delta_avg_4:.2f} pp\n16-shot Δ: +{delta_avg_16:.2f} pp\n32-shot: {our_mean_11[5]:.2f}%',
          transform=ax12.transAxes, fontsize=8.5, fontweight='bold', color='navy',
          bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8eaf6', edgecolor='navy', alpha=0.9))

ax12.set_xticks(idx_32)
ax12.set_xticklabels([str(s) for s in shots_32])
ax12.set_title('11-Dataset Macro Average', fontweight='bold', color='navy')
ax12.set_xlabel('Shots ($N$)')
ax12.set_ylabel('Mean Accuracy (%)')
ax12.legend(loc='lower right', framealpha=0.9, prop={'size': 8.0})

plt.tight_layout()
plt.savefig('paper/figures/fig_public_11_grid.pdf', bbox_inches='tight')
plt.savefig('paper/figures/fig_public_11_grid.png', dpi=300, bbox_inches='tight')
plt.close()

# =============================================================================
# 2. Cross-Dataset Macro Gain Bar Chart (All 11 Datasets + 11-DS Mean)
# =============================================================================
fig, ax = plt.subplots(figsize=(13.5, 4.8), dpi=300)

labels = [
    'Caltech-101', 'DTD', 'EuroSAT', 'FGVC-Aircraft', 'Food-101',
    'Oxford-Pets', 'Stanford Cars', 'SUN397', 'ImageNet-1k',
    'Oxford Flowers', 'UCF-101', '11-DS Mean'
]

deltas_1, deltas_4, deltas_16 = [], [], []
for ds in all_11:
    cl1 = lit[ds]['1']['CLIP-LoRA (Paper)']
    cl4 = lit[ds]['4']['CLIP-LoRA (Paper)']
    cl16 = lit[ds]['16']['CLIP-LoRA (Paper)']
    o1 = np.mean(list(our_results[ds][1].values()))
    o4 = np.mean(list(our_results[ds][4].values()))
    o16 = np.mean(list(our_results[ds][16].values()))
    deltas_1.append(o1 - cl1)
    deltas_4.append(o4 - cl4)
    deltas_16.append(o16 - cl16)

deltas_1.append(np.mean(deltas_1))
deltas_4.append(np.mean(deltas_4))
deltas_16.append(np.mean(deltas_16))

x = np.arange(len(labels))
width = 0.26

rects1 = ax.bar(x - width, deltas_1, width, label='1-shot Δ', color='#5c6bc0', edgecolor='black', linewidth=0.6)
rects2 = ax.bar(x, deltas_4, width, label='4-shot Δ', color='#26a69a', edgecolor='black', linewidth=0.6)
rects3 = ax.bar(x + width, deltas_16, width, label='16-shot Δ', color='#1a237e', edgecolor='black', linewidth=0.6)

ax.axhline(0, color='black', linewidth=0.8, linestyle='-')
ax.set_ylabel('Δ Accuracy vs. CLIP-LoRA (pp)', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha='right', fontweight='bold')
ax.legend(loc='upper right', framealpha=0.92)
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_ylim(-2.5, 8.2)

def autolabel(rects):
    for rect in rects:
        h = rect.get_height()
        va = 'bottom' if h >= 0 else 'top'
        y_pos = h + (0.12 if h >= 0 else -0.15)
        ax.annotate(f'{h:+.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, y_pos),
                    xytext=(0, 0), textcoords="offset points",
                    ha='center', va=va, fontsize=7.2, rotation=90)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('paper/figures/fig_macro_gains_bar.pdf', bbox_inches='tight')
plt.savefig('paper/figures/fig_macro_gains_bar.png', dpi=300, bbox_inches='tight')
plt.close()

# =============================================================================
# 3. Ablation Part A: Component Progression & Augmentation Control
# =============================================================================
def load_ablation_means(folder):
    p = os.path.join(out_base, folder, 'all_shots_summary.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        data = json.load(f)
    by_s = {}
    for row in data:
        by_s.setdefault(row['shots'], []).append(row['final_test_acc'])
    return [np.mean(by_s[s]) for s in shots_16]

abl_datasets = [
    ('fgvc', 'FGVC-Aircraft'),
    ('dtd', 'DTD (Textures)'),
    ('eurosat', 'EuroSAT (Satellite)'),
    ('oxford_flowers', 'Oxford Flowers 102')
]

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=300)
axes = axes.flatten()

for idx, (ds_key, ds_title) in enumerate(abl_datasets):
    ax = axes[idx]
    paper_lora = [lit[ds_key][str(s)]['CLIP-LoRA (Paper)'] for s in shots_16]
    vis_lora_crop05 = load_ablation_means(f'ablation_lora_crop05_{ds_key}')
    arl_crop008 = load_ablation_means(f'ablation_run6_crop008_kg10_{ds_key}')
    arl_kg0 = load_ablation_means(f'ablation_run6_crop05_kg0_{ds_key}')
    arl_full = [np.mean(list(our_results[ds_key][s].values())) for s in shots_16]

    ax.plot(shots_16, paper_lora, marker='o', linestyle=':', color='#7f7f7f', linewidth=1.8, label='CLIP-LoRA (Lit., Both Towers, Crop 0.08)')
    if vis_lora_crop05 is not None:
        ax.plot(shots_16, vis_lora_crop05, marker='s', linestyle='--', color='#e67e22', linewidth=1.8, label='Vision-LoRA Only (Frozen ZS Text, Crop 0.5)')
    if arl_crop008 is not None:
        ax.plot(shots_16, arl_crop008, marker='^', linestyle='-.', color='#2980b9', linewidth=1.9, label=r'ARL (Crop 0.08, $\lambda_{\mathrm{kg}}=10$)')
    if arl_kg0 is not None:
        ax.plot(shots_16, arl_kg0, marker='d', linestyle='--', color='#8e44ad', linewidth=1.9, label=r'ARL w/o Anchor (Crop 0.5, $\lambda_{\mathrm{kg}}=0$)')
    ax.plot(shots_16, arl_full, marker='*', linestyle='-', color='#c0392b', linewidth=2.3, markersize=8, label=r'ARL Full (Crop 0.5, $\lambda_{\mathrm{kg}}=10$)')

    ax.set_title(ds_title, fontweight='bold')
    ax.set_xlabel('Shots per Class ($N$)')
    ax.set_ylabel('Top-1 Test Accuracy (%)')
    ax.set_xticks(shots_16)
    ax.legend(loc='lower right', framealpha=0.92, prop={'size': 7.8})

plt.tight_layout()
plt.savefig('paper/figures/fig_ablation_decoupling.pdf', bbox_inches='tight')
plt.savefig('paper/figures/fig_ablation_decoupling.png', dpi=300, bbox_inches='tight')
plt.close()

# =============================================================================
# 4. Ablation Part B: Lambda Sensitivity Landscape
# =============================================================================
lambdas = [0, 2, 5, 10, 15]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), dpi=300)

for idx, (ds_key, ds_title) in enumerate(abl_datasets):
    ax = axes[idx]
    for s, col, mk in [(1, '#2980b9', 'o'), (4, '#27ae60', 's'), (16, '#c0392b', '^')]:
        vals = []
        for lam in lambdas:
            if lam == 10:
                vals.append(np.mean(list(our_results[ds_key][s].values())))
            else:
                p = os.path.join(out_base, f'ablation_run6_crop05_kg{lam}_{ds_key}', 'all_shots_summary.json')
                with open(p) as f:
                    d = json.load(f)
                s_vals = [r['final_test_acc'] for r in d if r['shots'] == s]
                vals.append(np.mean(s_vals))
        ax.plot(range(len(lambdas)), vals, marker=mk, color=col, linewidth=2.0, markersize=6, label=f'{s}-shot')
    ax.set_title(ds_title, fontweight='bold')
    ax.set_xticks(range(len(lambdas)))
    ax.set_xticklabels([str(l) for l in lambdas])
    ax.set_xlabel(r'Anchor Weight $\lambda_{\mathrm{kg}}$')
    if idx == 0:
        ax.set_ylabel('Top-1 Test Accuracy (%)')
    ax.legend(loc='best', framealpha=0.9)

plt.tight_layout()
plt.savefig('paper/figures/fig_ablation_lambda_sensitivity.pdf', bbox_inches='tight')
plt.savefig('paper/figures/fig_ablation_lambda_sensitivity.png', dpi=300, bbox_inches='tight')
plt.close()

# =============================================================================
# 5. Competitor Comparison: 2025–2026 PEFT Benchmarks
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)

# Panel A: 11-Dataset Macro Average
shots_all = [1, 2, 4, 8, 16]
s_indices = np.arange(len(shots_all))

ax1.axhline(y=65.15, color='#7f8c8d', linestyle=':', linewidth=1.5, label='Zero-Shot CLIP (65.15%)')
ax1.plot(s_indices, [72.50, 75.45, 77.45, 80.25, 82.95], marker='o', linestyle='--', color='#27ae60', linewidth=1.8, label='CLIP-LoRA (CVPRW 2024)')
ax1.plot(s_indices, [73.20, 76.06, 78.18, 80.55, 82.97], marker='s', linestyle='-.', color='#8e44ad', linewidth=1.8, label='CLIP-SVD (TMLR 2026)')
ax1.plot(s_indices[:3], [73.80, 76.60, 78.90], marker='^', linestyle=':', color='#e67e22', linewidth=1.8, label='Sparse Optim. (ICCV 2025)')
ax1.plot(s_indices, [73.40, 76.10, 78.50, 80.70, 83.60], marker='d', linestyle='--', color='#16a085', linewidth=1.8, label='2SFS LoRA (CVPR 2025)')
ax1.plot(s_indices, [73.90, 76.90, 79.40, 81.80, 84.00], marker='x', linestyle=':', color='#d35400', linewidth=1.6, label='ADK + LLM (Dec 2025)')
ax1.plot(s_indices, [73.29, 76.28, 79.13, 81.43, 83.99], marker='*', linestyle='-', color='#1a237e', linewidth=2.5, markersize=9, label='ARL (Ours, No Text BP)')

ax1.set_title('(a) 11-Dataset Macro-Average Accuracy', fontweight='bold', pad=10)
ax1.set_xlabel('Shots per Class ($N$)')
ax1.set_ylabel('Top-1 Test Accuracy (%)')
ax1.set_xticks(s_indices)
ax1.set_xticklabels([str(s) for s in shots_all])
ax1.set_ylim(64.0, 85.5)
leg1 = ax1.legend(loc='lower right', framealpha=0.92, prop={'size': 8.0})
leg1.get_texts()[-1].set_fontweight('bold')

# Panel B: 5-Dataset Benchmark (AAAI 2026 FMLoRA Suite)
shots_5ds = [1, 4, 16]
s5_indices = np.arange(len(shots_5ds))
width = 0.19

b_lora = [79.16, 85.72, 90.18]
b_fmlora = [79.52, 87.86, 90.66]
b_efmlora = [80.12, 86.66, 89.94]
b_arl = [81.12, 87.89, 91.02]

r1 = ax2.bar(s5_indices - 1.5*width, b_lora, width, label='CLIP-LoRA', color='#a8d5ba', edgecolor='#2e7d32', linewidth=1.0)
r2 = ax2.bar(s5_indices - 0.5*width, b_fmlora, width, label='FMLoRA (AAAI 2026, 2x BP)', color='#ffcc80', edgecolor='#ef6c00', linewidth=1.0)
r3 = ax2.bar(s5_indices + 0.5*width, b_efmlora, width, label='EFMLoRA (AAAI 2026, 1x BP)', color='#ce93d8', edgecolor='#6a1b9a', linewidth=1.0)
r4 = ax2.bar(s5_indices + 1.5*width, b_arl, width, label='ARL (Ours, 0 Text BP)', color='#1a237e', edgecolor='#0d47a1', linewidth=1.2)

def autolabel_b(rects):
    for rect in rects:
        h = rect.get_height()
        ax2.annotate(f'{h:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2.5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=7.2, rotation=45)

autolabel_b(r1)
autolabel_b(r2)
autolabel_b(r3)
autolabel_b(r4)

ax2.set_title('(b) 5-Dataset Suite (EuroSAT, Pets, Flowers, Caltech, DTD)', fontweight='bold', pad=10)
ax2.set_xlabel('Shots per Class ($N$)')
ax2.set_ylabel('Top-1 Test Accuracy (%)')
ax2.set_xticks(s5_indices)
ax2.set_xticklabels([f'{s}-shot' for s in shots_5ds])
ax2.set_ylim(75.0, 95.0)
leg2 = ax2.legend(loc='upper left', framealpha=0.92, prop={'size': 8.0})
leg2.get_texts()[-1].set_fontweight('bold')

plt.tight_layout()
plt.savefig('paper/figures/fig_competitor_comparison.pdf', bbox_inches='tight')
plt.savefig('paper/figures/fig_competitor_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# =============================================================================
# 6. Nemenyi Critical Difference Diagram (8 Methods x 11 Benchmarks)
# =============================================================================
from scipy.stats import rankdata, studentized_range

cd_methods = ['CoOp', 'TIP-F', 'PLOT++', 'TaskRes', 'MaPLe', 'ProGrad', 'CLIP-LoRA', 'ARL (Ours)']
cd_lit = {
    1: {
        'CoOp':      [93.2, 50.1, 50.9, 26.2, 82.6, 90.3, 67.1, 67.3, 68.0, 72.7, 70.7],
        'TIP-F':     [94.0, 51.6, 67.8, 28.8, 85.8, 90.6, 67.1, 67.2, 69.4, 83.8, 73.4],
        'PLOT++':    [94.3, 54.6, 65.4, 28.6, 86.2, 91.9, 68.8, 66.8, 66.5, 80.5, 74.3],
        'TaskRes':   [93.6, 53.8, 65.4, 31.3, 84.6, 90.2, 68.8, 68.1, 69.6, 81.7, 71.7],
        'MaPLe':     [93.6, 50.0, 29.1, 28.1, 85.4, 91.4, 67.6, 69.3, 69.7, 74.9, 71.1],
        'ProGrad':   [93.5, 52.8, 57.0, 28.8, 84.9, 91.4, 68.2, 67.0, 67.0, 80.9, 73.3],
        'CLIP-LoRA': [93.7, 54.3, 72.3, 30.2, 84.3, 92.3, 70.1, 70.4, 70.4, 83.2, 76.3],
    },
    4: {
        'CoOp':      [94.5, 58.5, 65.8, 29.7, 83.5, 92.3, 73.4, 70.6, 69.7, 86.6, 78.1],
        'TIP-F':     [94.8, 59.8, 76.8, 35.7, 86.5, 91.9, 74.1, 70.8, 70.7, 92.1, 78.1],
        'PLOT++':    [95.1, 62.4, 83.2, 35.3, 86.5, 92.6, 76.3, 71.7, 70.4, 92.9, 79.8],
        'TaskRes':   [95.0, 60.1, 74.2, 33.4, 86.0, 91.9, 76.0, 72.7, 71.0, 85.0, 76.2],
        'MaPLe':     [95.0, 59.0, 69.9, 30.1, 86.7, 93.3, 70.1, 71.4, 70.6, 84.9, 77.1],
        'ProGrad':   [94.4, 59.7, 69.6, 34.1, 85.4, 92.1, 75.0, 71.7, 70.2, 91.1, 77.9],
        'CLIP-LoRA': [95.2, 63.8, 84.9, 37.9, 82.7, 91.0, 77.4, 72.8, 71.4, 93.7, 81.1],
    },
    16: {
        'CoOp':      [95.5, 69.2, 83.5, 40.1, 85.1, 92.4, 79.1, 74.6, 71.5, 96.4, 81.9],
        'TIP-F':     [95.7, 70.8, 85.9, 44.6, 86.8, 92.6, 82.3, 76.0, 73.4, 96.2, 83.9],
        'PLOT++':    [96.0, 71.4, 92.0, 46.7, 87.1, 93.6, 84.6, 76.0, 72.6, 97.6, 85.3],
        'TaskRes':   [95.8, 71.5, 82.7, 44.9, 86.9, 92.4, 83.5, 76.1, 73.0, 97.5, 84.0],
        'MaPLe':     [95.4, 68.4, 87.5, 36.8, 87.4, 93.2, 74.3, 74.5, 71.9, 94.2, 81.4],
        'ProGrad':   [95.9, 68.8, 83.6, 43.0, 85.8, 92.8, 82.9, 75.1, 72.1, 96.6, 82.7],
        'CLIP-LoRA': [96.4, 72.0, 92.1, 54.7, 84.2, 92.4, 86.3, 76.1, 73.6, 98.0, 86.7],
    }
}

k_cd = len(cd_methods)
datasets_order = [k for k, _ in dataset_meta]
n_cd = len(datasets_order)
q_alpha = studentized_range.ppf(0.95, k_cd, np.inf) / np.sqrt(2.0)
cd_val = q_alpha * np.sqrt(k_cd * (k_cd + 1) / (6.0 * n_cd))

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), dpi=300)
for ax, shot in zip(axes, [1, 4, 16]):
    mat = []
    for m in cd_methods[:-1]:
        mat.append(cd_lit[shot][m])
    arl_row = [np.mean(list(our_results[ds][shot].values())) for ds in datasets_order]
    mat.append(arl_row)
    mat = np.array(mat)
    ranks = np.array([rankdata(-mat[:, j], method='average') for j in range(n_cd)])
    mean_ranks = ranks.mean(axis=0)
    order = np.argsort(mean_ranks)
    sorted_names = [cd_methods[i] for i in order]
    sorted_ranks = mean_ranks[order]

    # Plot classic Demsar-style CD diagram inside axis [-1.4, 10.4]
    ax.set_xlim(-1.4, k_cd + 2.4)
    ax.set_ylim(0, 1.0)
    ax.invert_xaxis()
    ax.axis('off')

    y_axis = 0.72
    ax.plot([1, k_cd], [y_axis, y_axis], color='#2c3e50', lw=1.2)
    for tick in range(1, k_cd + 1):
        ax.plot([tick, tick], [y_axis, y_axis + 0.03], color='#2c3e50', lw=1.0)
        ax.text(tick, y_axis + 0.05, str(tick), ha='center', va='bottom', fontsize=8.5, color='#2c3e50')
    ax.text((1 + k_cd) / 2.0, y_axis + 0.14, f'{shot}-Shot (CD = {cd_val:.2f})',
            ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#1a237e')

    # CD bar above axis
    ax.plot([k_cd - cd_val, k_cd], [y_axis + 0.11, y_axis + 0.11], color='#c0392b', lw=2.2)
    ax.plot([k_cd - cd_val, k_cd - cd_val], [y_axis + 0.095, y_axis + 0.125], color='#c0392b', lw=1.6)
    ax.plot([k_cd, k_cd], [y_axis + 0.095, y_axis + 0.125], color='#c0392b', lw=1.6)

    # Split 4 best on right side (smaller rank -> right since x inverted) and 4 worst on left side
    n_half = k_cd // 2
    y_levels = np.linspace(0.50, 0.10, n_half)
    # Top 4 (ranks closest to 1 -> plotted on right side since x inverted)
    for idx in range(n_half):
        r = sorted_ranks[idx]
        name = sorted_names[idx]
        y_t = y_levels[idx]
        is_arl = name.startswith('ARL')
        col = '#1a237e' if is_arl else '#2c3e50'
        fw = 'bold' if is_arl else 'normal'
        ax.plot([r, r, 0.65], [y_axis, y_t, y_t], color=col, lw=1.5 if is_arl else 0.9)
        ax.text(0.55, y_t, f'{name} ({r:.2f})', ha='left', va='center', fontsize=8.3, color=col, fontweight=fw)

    # Bottom 4 (ranks closest to 8 -> plotted on left side)
    for idx in range(n_half, k_cd):
        r = sorted_ranks[idx]
        name = sorted_names[idx]
        y_t = y_levels[k_cd - 1 - idx]
        col = '#2c3e50'
        ax.plot([r, r, k_cd + 0.35], [y_axis, y_t, y_t], color=col, lw=0.9)
        ax.text(k_cd + 0.45, y_t, f'({r:.2f}) {name}', ha='right', va='center', fontsize=8.3, color=col)

    # Find maximal cliques within CD
    cliques = []
    for i in range(k_cd):
        j = i
        while j + 1 < k_cd and sorted_ranks[j + 1] - sorted_ranks[i] < cd_val:
            j += 1
        if j > i:
            # Check not dominated by previous clique
            if not any(c[0] <= i and c[1] >= j for c in cliques):
                cliques.append((i, j))
    for c_idx, (i, j) in enumerate(cliques):
        y_c = y_axis - 0.045 - c_idx * 0.032
        ax.plot([sorted_ranks[i] - 0.06, sorted_ranks[j] + 0.06], [y_c, y_c], color='#2c3e50', lw=2.6, solid_capstyle='butt')

plt.tight_layout()
plt.savefig('paper/figures/fig_critical_difference.pdf', bbox_inches='tight')
plt.savefig('paper/figures/fig_critical_difference.png', dpi=300, bbox_inches='tight')
plt.close()

print("All paper figures generated successfully in paper/figures/")
