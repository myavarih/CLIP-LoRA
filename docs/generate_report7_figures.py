import os
import json
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('docs/figures', exist_ok=True)

# Publication styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 10.5,
    'axes.titlesize': 11.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 8.5,
    'figure.titlesize': 14,
    'axes.grid': True,
    'grid.alpha': 0.35,
    'grid.linestyle': '--'
})

# Load literature results
with open('scratch/literature_results.json') as f:
    lit = json.load(f)

# Dataset configuration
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

# Load our results from experiments_output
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

# =============================================================================
# 1. Multi-Panel Trajectory Grid (4x3 = 12 Panels)
# =============================================================================
fig, axes = plt.subplots(4, 3, figsize=(15, 14), dpi=300)
axes = axes.flatten()

# Colors
c_zs = '#d62728'      # Crimson
c_paper = '#2ca02c'   # Forest Green
c_ours = '#1a237e'    # Deep Navy
c_tip = '#ff7f0e'     # Orange

for i, (ds_key, ds_title) in enumerate(dataset_meta):
    ax = axes[i]
    zs = lit.get(ds_key, {}).get('0', {}).get('Zero-Shot CLIP', 0.0)
    ax.axhline(y=zs, color=c_zs, linestyle=':', linewidth=1.5, label=f'Zero-Shot ({zs:.1f}%)')
    
    # Literature CLIP-LoRA
    cl_vals = [lit[ds_key][str(s)]['CLIP-LoRA (Paper)'] for s in shots_16 if str(s) in lit.get(ds_key, {})]
    if len(cl_vals) == 5:
        ax.plot(idx_16, cl_vals, marker='o', color=c_paper, linestyle='--', linewidth=1.8, markersize=5, label='CLIP-LoRA (Paper)')
    
    # Literature TIP-Adapter-F for reference
    tip_vals = [lit[ds_key][str(s)].get('TIP-Adapter-F') for s in shots_16 if str(s) in lit.get(ds_key, {})]
    if any(tip_vals):
        ax.plot(idx_16, tip_vals, marker='^', color=c_tip, linestyle=':', linewidth=1.2, markersize=4, alpha=0.7, label='TIP-Adapter-F')

    # Our Run 6
    if ds_key in our_results and our_results[ds_key]:
        our_means = []
        our_stds = []
        valid_shots = []
        valid_indices = []
        for s_idx, s in enumerate(shots_32):
            if s in our_results[ds_key] and len(our_results[ds_key][s]) > 0:
                vals = list(our_results[ds_key][s].values())
                our_means.append(np.mean(vals))
                our_stds.append(np.std(vals) if len(vals) > 1 else 0.0)
                valid_shots.append(s)
                valid_indices.append(s_idx)
        
        lbl = 'Run 6 (Ours)' if ds_key != 'imagenet' else 'Run 6 (Interim, 1-2 seeds)'
        ax.plot(valid_indices, our_means, marker='*', color=c_ours, linewidth=2.2, markersize=8, label=lbl)
        if ds_key != 'imagenet' and any(our_stds):
            ax.fill_between(valid_indices, np.array(our_means) - np.array(our_stds), np.array(our_means) + np.array(our_stds), color=c_ours, alpha=0.15)
        
        # Highlight gain at 16-shot if available
        if 16 in our_results[ds_key] and len(cl_vals) == 5:
            delta_16 = np.mean(list(our_results[ds_key][16].values())) - cl_vals[-1]
            sign = '+' if delta_16 >= 0 else ''
            badge_color = 'darkgreen' if delta_16 >= 0 else 'darkred'
            ax.text(0.04, 0.15, f'16-shot Δ: {sign}{delta_16:.2f} pp', transform=ax.transAxes,
                    fontsize=8.5, fontweight='bold', color=badge_color,
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='#f5f5f5', edgecolor=badge_color, alpha=0.85))
    else:
        # Pending dataset banner
        ax.text(0.5, 0.45, 'PENDING EXECUTION\n(Awaiting Kaggle Run)', transform=ax.transAxes,
                fontsize=10, fontweight='bold', color='#c62828', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffebee', edgecolor='#c62828', alpha=0.9))

    ax.set_xticks(idx_32)
    ax.set_xticklabels([str(s) for s in shots_32])
    ax.set_title(ds_title, fontweight='bold')
    ax.set_xlabel('Shots ($k$)')
    ax.set_ylabel('Top-1 Accuracy (%)')
    ax.legend(loc='lower right', framealpha=0.85, prop={'size': 7.5})

# Panel 12: Macro Summary / Average Benchmark Trajectory
ax12 = axes[11]
# Calculate macro average across the 10 completed datasets
completed_10 = ['caltech101', 'dtd', 'eurosat', 'fgvc', 'food101', 'oxford_pets', 'stanford_cars', 'sun397', 'oxford_flowers', 'ucf101']

zs_mean_10 = np.mean([lit[ds]['0']['Zero-Shot CLIP'] for ds in completed_10])
cl_mean_10 = [np.mean([lit[ds][str(s)]['CLIP-LoRA (Paper)'] for ds in completed_10]) for s in shots_16]
our_mean_10 = [np.mean([np.mean(list(our_results[ds][s].values())) for ds in completed_10]) for s in shots_32]

ax12.axhline(y=zs_mean_10, color=c_zs, linestyle=':', linewidth=1.5, label=f'Zero-Shot Mean ({zs_mean_10:.1f}%)')
ax12.plot(idx_16, cl_mean_10, marker='o', color=c_paper, linestyle='--', linewidth=2.0, markersize=6, label='Paper CLIP-LoRA (10-DS Mean)')
ax12.plot(idx_32, our_mean_10, marker='*', color=c_ours, linewidth=2.5, markersize=9, label='Run 6 Ours (10-DS Mean)')

# Label average delta
delta_avg_1 = our_mean_10[0] - cl_mean_10[0]
delta_avg_16 = our_mean_10[4] - cl_mean_10[4]
ax12.text(0.04, 0.20, f'1-shot Δ: +{delta_avg_1:.2f} pp\n16-shot Δ: +{delta_avg_16:.2f} pp\n32-shot Peak: {our_mean_10[5]:.2f}%',
          transform=ax12.transAxes, fontsize=9, fontweight='bold', color='navy',
          bbox=dict(boxstyle='round,pad=0.35', facecolor='#e8eaf6', edgecolor='navy', alpha=0.9))

ax12.set_xticks(idx_32)
ax12.set_xticklabels([str(s) for s in shots_32])
ax12.set_title('10-Dataset Macro Average', fontweight='bold', color='navy')
ax12.set_xlabel('Shots ($k$)')
ax12.set_ylabel('Mean Accuracy (%)')
ax12.legend(loc='lower right', framealpha=0.9, prop={'size': 8.5})

plt.suptitle('Vision-Language Few-Shot Adaptation Benchmark: Run 6 vs. Published Literature on ViT-B/16',
             fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
plt.savefig('docs/figures/fig_public_11_grid.png')
plt.close()
print('Generated docs/figures/fig_public_11_grid.png')


# =============================================================================
# 2. Cross-Dataset Macro Gain Bar Chart (1-shot, 4-shot, 16-shot Δ)
# =============================================================================
fig, ax = plt.subplots(figsize=(13, 5.5), dpi=300)

labels = [
    'Caltech-101',
    'DTD',
    'EuroSAT',
    'FGVC-Aircraft',
    'Food-101',
    'Oxford-Pets',
    'Stanford Cars',
    'SUN397',
    'Oxford Flowers',
    'UCF-101',
    '10-DS Macro Mean'
]

deltas_1 = []
deltas_4 = []
deltas_16 = []

for ds in completed_10:
    cl1 = lit[ds]['1']['CLIP-LoRA (Paper)']
    cl4 = lit[ds]['4']['CLIP-LoRA (Paper)']
    cl16 = lit[ds]['16']['CLIP-LoRA (Paper)']
    
    o1 = np.mean(list(our_results[ds][1].values()))
    o4 = np.mean(list(our_results[ds][4].values()))
    o16 = np.mean(list(our_results[ds][16].values()))
    
    deltas_1.append(o1 - cl1)
    deltas_4.append(o4 - cl4)
    deltas_16.append(o16 - cl16)

# Append macro mean
deltas_1.append(np.mean(deltas_1))
deltas_4.append(np.mean(deltas_4))
deltas_16.append(np.mean(deltas_16))

x = np.arange(len(labels))
width = 0.26

rects1 = ax.bar(x - width, deltas_1, width, label='1-shot Δ', color='#5c6bc0', edgecolor='black', linewidth=0.6)
rects2 = ax.bar(x, deltas_4, width, label='4-shot Δ', color='#26a69a', edgecolor='black', linewidth=0.6)
rects3 = ax.bar(x + width, deltas_16, width, label='16-shot Δ', color='#1a237e', edgecolor='black', linewidth=0.6)

ax.axhline(0, color='black', linewidth=0.8, linestyle='-')
ax.set_ylabel('Advantage over Published CLIP-LoRA (percentage points)', fontweight='bold')
ax.set_title('Advantage (Δ pp) of Run 6 (kgCoOp Anchor + Feat-LoRA) over Published Literature (Zanella et al.)', fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha='right', fontweight='bold')
ax.legend(loc='upper right', framealpha=0.92)
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Value labels on top of bars
def autolabel(rects):
    for rect in rects:
        h = rect.get_height()
        va = 'bottom' if h >= 0 else 'top'
        y_pos = h + (0.12 if h >= 0 else -0.32)
        ax.annotate(f'{h:+.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, y_pos),
                    xytext=(0, 0), textcoords="offset points",
                    ha='center', va=va, fontsize=7.2, rotation=90)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('docs/figures/fig_macro_gains_bar.png')
plt.close()
print('Generated docs/figures/fig_macro_gains_bar.png')


# =============================================================================
# 3. Peak 32-Shot Scaling Bar Chart
# =============================================================================
fig, ax = plt.subplots(figsize=(13, 5.2), dpi=300)

zs_completed = [lit[ds]['0']['Zero-Shot CLIP'] for ds in completed_10]
cl16_completed = [lit[ds]['16']['CLIP-LoRA (Paper)'] for ds in completed_10]
our16_completed = [np.mean(list(our_results[ds][16].values())) for ds in completed_10]
our32_completed = [np.mean(list(our_results[ds][32].values())) for ds in completed_10]

# Add mean
zs_completed.append(np.mean(zs_completed))
cl16_completed.append(np.mean(cl16_completed))
our16_completed.append(np.mean(our16_completed))
our32_completed.append(np.mean(our32_completed))

x = np.arange(len(labels))
width = 0.20

ax.bar(x - 1.5*width, zs_completed, width, label='Zero-Shot CLIP (ICML \'21)', color='#ef5350', edgecolor='black', linewidth=0.5)
ax.bar(x - 0.5*width, cl16_completed, width, label='Published CLIP-LoRA 16-Shot', color='#66bb6a', edgecolor='black', linewidth=0.5)
ax.bar(x + 0.5*width, our16_completed, width, label='Run 6 16-Shot (Ours)', color='#42a5f5', edgecolor='black', linewidth=0.5)
ax.bar(x + 1.5*width, our32_completed, width, label='Run 6 32-Shot Peak (Ours)', color='#1a237e', edgecolor='black', linewidth=0.5)

ax.set_ylabel('Top-1 Test Accuracy (%)', fontweight='bold')
ax.set_title('Scaling Across Regimes: Zero-Shot vs. Published 16-Shot vs. Run 6 16-Shot and 32-Shot Peak', fontweight='bold', pad=12)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha='right', fontweight='bold')
ax.set_ylim(0, 105)
ax.legend(loc='lower right', framealpha=0.92)
ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('docs/figures/fig_32shot_scaling.png')
plt.close()
print('Generated docs/figures/fig_32shot_scaling.png')
