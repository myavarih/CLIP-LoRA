import os
import matplotlib.pyplot as plt
import numpy as np

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.makedirs('docs/figures', exist_ok=True)

# Publication styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 8.5,
    'figure.titlesize': 14,
    'axes.grid': True,
    'grid.alpha': 0.35,
    'grid.linestyle': '--'
})

shots_lit = [1, 2, 4, 8, 16]
shots_all = [1, 2, 4, 8, 16, 32]
x_lit = np.arange(len(shots_lit))
x_all = np.arange(len(shots_all))

# Literature methods from BiomedCoOp (CVPR 2025 Table S5) on CHMNIST/PathMNIST
lit_data = {
    'CLIP-Adapter': [31.27, 31.67, 33.26, 36.48, 42.06],
    'CoCoOp': [49.07, 50.82, 58.58, 66.58, 72.16],
    'Tip-Adapter': [46.14, 63.32, 70.05, 69.57, 77.68],
    'KgCoOp': [59.02, 60.06, 68.77, 69.50, 73.58],
    'CoOp': [57.34, 59.68, 68.66, 75.00, 79.63],
    'ProGrad': [60.15, 59.60, 69.13, 70.99, 75.11],
    'Standard LP': [58.44, 64.42, 71.07, 76.30, 80.34],
    'Tip-Adapter-F': [52.81, 58.90, 71.74, 74.51, 80.43],
    'BiomedCoOp (CVPR 2025)': [59.82, 59.79, 71.19, 74.78, 79.05],
}

# Run 6 (Ours)
run6_seeds = {
    31: [64.42, 64.96, 73.51, 76.88, 87.55, 89.68],
    32: [62.52, 65.25, 68.58, 82.49, 88.61, 85.22],
    33: [53.86, 60.85, 70.38, 80.70, 87.62, 83.86],
}
run6_mean = [np.mean([run6_seeds[s][i] for s in [31, 32, 33]]) for i in range(6)]
run6_std = [np.std([run6_seeds[s][i] for s in [31, 32, 33]], ddof=1) for i in range(6)]

# Figure 1: Comprehensive Few-Shot Trajectory & SOTA Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)

# Colors
c_ours = '#1A237E'      # Navy
c_biomed = '#E65100'    # Deep Orange
c_tip_f = '#2E7D32'     # Forest Green
c_coop = '#6A1B9A'      # Deep Purple
c_kgcoop = '#00838F'    # Cyan
c_lp = '#4E342E'        # Brown
c_prograd = '#C2185B'   # Pink
c_zs = '#D32F2F'        # Red

# Left Plot: Trajectories
ax1.axhline(25.65, color=c_zs, linestyle=':', linewidth=1.5, label='Zero-Shot CLIP (25.65%)')
ax1.axhline(30.65, color='#F57C00', linestyle='--', linewidth=1.2, alpha=0.8, label='BiomedCLIP Zero-Shot (30.65%)')
ax1.axhline(90.70, color='#37474F', linestyle='-.', linewidth=1.2, alpha=0.7, label='Full Supervised ResNet-18 (89k train, 90.7%)')

# Plot literature curves
ax1.plot(x_lit, lit_data['CLIP-Adapter'], 'v--', color='#9E9E9E', alpha=0.6, label='CLIP-Adapter', markersize=4)
ax1.plot(x_lit, lit_data['CoCoOp'], 's--', color='#B0BEC5', alpha=0.7, label='CoCoOp', markersize=4)
ax1.plot(x_lit, lit_data['KgCoOp'], 'd--', color=c_kgcoop, alpha=0.8, label='KgCoOp', markersize=5)
ax1.plot(x_lit, lit_data['CoOp'], '^--', color=c_coop, alpha=0.8, label='CoOp', markersize=5)
ax1.plot(x_lit, lit_data['Standard LP'], 'x--', color=c_lp, alpha=0.8, label='Standard LP', markersize=5)
ax1.plot(x_lit, lit_data['Tip-Adapter-F'], 'o--', color=c_tip_f, linewidth=1.8, label='Tip-Adapter-F', markersize=6)
ax1.plot(x_lit, lit_data['BiomedCoOp (CVPR 2025)'], 's-', color=c_biomed, linewidth=2.0, label='BiomedCoOp (CVPR 2025 SOTA)', markersize=6)

# Single-point SOTA marker: HistoSB-Net
ax1.scatter([4], [84.17], color='#795548', marker='*', s=160, zorder=5, label='HistoSB-Net 16-shot (84.17%)')

# Plot Run 6 (Ours)
ax1.plot(x_all, run6_mean, 'o-', color=c_ours, linewidth=2.8, markersize=8, label='Run 6 (Ours: Feat-LoRA + kgCoOp)', zorder=6)
ax1.fill_between(x_all, np.array(run6_mean) - np.array(run6_std), np.array(run6_mean) + np.array(run6_std),
                 color=c_ours, alpha=0.18, zorder=5)

# Annotate peak 32-shot
ax1.annotate(f'Peak: {run6_mean[5]:.2f}%\n(s31: 89.68%)', xy=(5, run6_mean[5]), xytext=(4.3, 89.5),
             arrowprops=dict(facecolor=c_ours, arrowstyle='->', lw=1.2),
             fontsize=9, fontweight='bold', color=c_ours,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8EAF6', edgecolor=c_ours, alpha=0.9))

# Annotate 16-shot lead
ax1.annotate(f'16-shot: {run6_mean[4]:.2f}%\n(+7.50 pp vs Tip-F\n+8.88 pp vs BiomedCoOp)', xy=(4, run6_mean[4]), xytext=(2.7, 85.0),
             arrowprops=dict(facecolor=c_ours, arrowstyle='->', lw=1.2),
             fontsize=8.5, fontweight='bold', color=c_ours,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8EAF6', edgecolor=c_ours, alpha=0.9))

ax1.set_xticks(x_all)
ax1.set_xticklabels([f'{s}-shot' for s in shots_all])
ax1.set_xlabel('Supervision Regime (Shots per Class)')
ax1.set_ylabel('Top-1 Test Accuracy (%)')
ax1.set_title('Few-Shot Adaptation Trajectories on PathMNIST (9 Classes)')
ax1.set_ylim(20, 94)
ax1.legend(loc='lower right', framealpha=0.92, fontsize=7.8)

# Right Plot: Grouped Bar Chart of Performance Margin / Delta
shots_sub = [1, 2, 4, 8, 16]
bar_w = 0.18
x_bar = np.arange(len(shots_sub))

methods_comp = [
    ('CoOp', c_coop, [lit_data['CoOp'][i] for i in range(5)]),
    ('KgCoOp', c_kgcoop, [lit_data['KgCoOp'][i] for i in range(5)]),
    ('Tip-Adapter-F', c_tip_f, [lit_data['Tip-Adapter-F'][i] for i in range(5)]),
    ('BiomedCoOp', c_biomed, [lit_data['BiomedCoOp (CVPR 2025)'][i] for i in range(5)]),
    ('Run 6 (Ours)', c_ours, [run6_mean[i] for i in range(5)])
]

for idx_m, (name, col, vals) in enumerate(methods_comp):
    offsets = x_bar + (idx_m - 2) * bar_w
    bars = ax2.bar(offsets, vals, width=bar_w, label=name, color=col, alpha=0.88, edgecolor='black', linewidth=0.5)
    # Add values on top of Run 6 bars
    if name == 'Run 6 (Ours)':
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., h + 0.8, f'{h:.1f}%',
                     ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=c_ours)

ax2.set_xticks(x_bar)
ax2.set_xticklabels([f'{s}-shot' for s in shots_sub])
ax2.set_xlabel('Few-Shot Regime')
ax2.set_ylabel('Top-1 Test Accuracy (%)')
ax2.set_title('Head-to-Head Comparison: Run 6 vs. SOTA Prompt & Adapter Methods')
ax2.set_ylim(40, 94)
ax2.legend(loc='upper left', framealpha=0.92, fontsize=8.5)

plt.tight_layout()
fig_path = 'docs/figures/fig_pathmnist_sota_comparison.png'
plt.savefig(fig_path, bbox_inches='tight')
plt.close()
print(f'Saved: {fig_path}')

# Figure 2: Seed Variance, Loss Convergence, & Training Time
fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Seed consistency
for seed, col, marker in [(31, '#1565C0', 'o'), (32, '#2E7D32', 's'), (33, '#E65100', '^')]:
    ax3.plot(x_all, run6_seeds[seed], f'{marker}-', color=col, label=f'Seed {seed}', linewidth=1.8, markersize=6)
ax3.plot(x_all, run6_mean, 'k--', linewidth=2.2, label='Mean Trajectory')
ax3.set_xticks(x_all)
ax3.set_xticklabels([f'{s}-shot' for s in shots_all])
ax3.set_xlabel('Few-Shot Regime')
ax3.set_ylabel('Top-1 Test Accuracy (%)')
ax3.set_title('PathMNIST Seed Consistency Across Evaluation Suite (Seeds 31, 32, 33)')
ax3.set_ylim(50, 93)
ax3.legend(loc='lower right', framealpha=0.92)

# Training time scaling
times_s31 = [88.9, 271.3, 442.3, 871.4, 1754.3, 3353.3]
times_s32 = [99.7, 284.7, 453.4, 876.2, 1788.1, 3374.7]
times_s33 = [101.6, 288.3, 457.4, 882.7, 1782.1, 3365.9]
mean_times = [np.mean([times_s31[i], times_s32[i], times_s33[i]]) / 60.0 for i in range(6)]

ax4.bar(x_all, mean_times, color='#3949AB', alpha=0.85, edgecolor='black', width=0.55)
for i, m in enumerate(mean_times):
    ax4.text(i, m + 1.2, f'{m:.1f}m', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#1A237E')
ax4.set_xticks(x_all)
ax4.set_xticklabels([f'{s}-shot' for s in shots_all])
ax4.set_xlabel('Few-Shot Regime')
ax4.set_ylabel('Training Time (Minutes)')
ax4.set_title('Computational Cost Scaling (100 Epochs Cosine Annealing on Kaggle GPU)')
ax4.set_ylim(0, 65)

plt.tight_layout()
fig_path2 = 'docs/figures/fig_pathmnist_seed_and_time.png'
plt.savefig(fig_path2, bbox_inches='tight')
plt.close()
print(f'Saved: {fig_path2}')
