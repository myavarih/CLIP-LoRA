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
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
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

# Colors
c_ours = '#1A237E'      # Navy
c_biomed = '#E65100'    # Deep Orange
c_tip_f = '#2E7D32'     # Forest Green
c_coop = '#6A1B9A'      # Deep Purple
c_kgcoop = '#00838F'    # Cyan
c_zs = '#D32F2F'        # Red
c_ref = '#37474F'       # Slate gray

# =============================================================================
# 1. PathMNIST Data
# =============================================================================
path_lit = {
    'BiomedCoOp': [59.82, 59.79, 71.19, 74.78, 79.05],
    'Tip-Adapter-F': [52.81, 58.90, 71.74, 74.51, 80.43],
    'CoOp': [57.34, 59.68, 68.66, 75.00, 79.63],
    'KgCoOp': [59.02, 60.06, 68.77, 69.50, 73.58],
    'CLIP-Adapter': [31.27, 31.67, 33.26, 36.48, 42.06]
}
path_ours_seeds = {
    31: [64.42, 64.96, 73.51, 76.88, 87.55, 89.68],
    32: [62.52, 65.25, 68.58, 82.49, 88.61, 85.22],
    33: [53.86, 60.85, 70.38, 80.70, 87.62, 83.86]
}
path_mean = [np.mean([path_ours_seeds[s][i] for s in [31, 32, 33]]) for i in range(6)]
path_std = [np.std([path_ours_seeds[s][i] for s in [31, 32, 33]], ddof=1) for i in range(6)]

# =============================================================================
# 2. BloodMNIST Data
# =============================================================================
blood_ours_seeds = {
    31: [43.17, 58.67, 60.10, 75.50, 86.14, 88.95],
    32: [42.01, 55.31, 69.60, 79.57, 86.26, 89.97],
    33: [35.31, 51.15, 70.56, 76.32, 84.92, 89.21]
}
blood_mean = [np.mean([blood_ours_seeds[s][i] for s in [31, 32, 33]]) for i in range(6)]
blood_std = [np.std([blood_ours_seeds[s][i] for s in [31, 32, 33]], ddof=1) for i in range(6)]

# =============================================================================
# 3. HAM10000 / DermaMNIST Data
# =============================================================================
derma_lit = {
    'BiomedCoOp': [58.64, 57.17, 60.07, 61.98, 62.59],
    'Tip-Adapter-F': [37.34, 38.52, 50.44, 43.87, 53.86],
    'CoOp': [25.88, 38.92, 43.71, 46.80, 51.07],
    'KgCoOp': [27.10, 30.28, 35.35, 38.79, 36.59],
    'Tip-Adapter': [37.52, 40.98, 47.31, 61.67, 62.67]
}
ham_ours_seeds = {
    31: [21.11, 17.08, 45.54, 60.30, 55.37, 66.75],
    32: [22.22, 41.56, 32.85, 54.31, 60.25, 68.66],
    33: [48.92, 23.17, 45.14, 58.34, 57.43, 63.88]
}
ham_mean = [np.mean([ham_ours_seeds[s][i] for s in [31, 32, 33]]) for i in range(6)]
ham_std = [np.std([ham_ours_seeds[s][i] for s in [31, 32, 33]], ddof=1) for i in range(6)]

# =============================================================================
# Multi-Panel Medical Figure (1x3 Grid)
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)

# Panel 1: PathMNIST
ax = axes[0]
ax.axhline(25.65, color=c_zs, linestyle=':', label='Zero-Shot CLIP (25.65%)')
ax.axhline(30.65, color='#F57C00', linestyle='--', alpha=0.8, label='BiomedCLIP Zero-Shot (30.65%)')
ax.plot(x_lit, path_lit['CoOp'], '^--', color=c_coop, alpha=0.8, label='CoOp (BiomedCLIP)')
ax.plot(x_lit, path_lit['KgCoOp'], 'd--', color=c_kgcoop, alpha=0.8, label='KgCoOp (BiomedCLIP)')
ax.plot(x_lit, path_lit['Tip-Adapter-F'], 'o--', color=c_tip_f, label='Tip-Adapter-F (BiomedCLIP)')
ax.plot(x_lit, path_lit['BiomedCoOp'], 's-', color=c_biomed, linewidth=2.0, label='BiomedCoOp (CVPR 2025)')
ax.scatter([4], [84.17], color='#795548', marker='*', s=140, zorder=5, label='HistoSB-Net (84.17%)')
ax.plot(x_all, path_mean, 'o-', color=c_ours, linewidth=2.6, markersize=7, label='Run 6 (Ours)', zorder=6)
ax.fill_between(x_all, np.array(path_mean) - np.array(path_std), np.array(path_mean) + np.array(path_std), color=c_ours, alpha=0.18)
ax.set_xticks(x_all)
ax.set_xticklabels([f'{s}s' for s in shots_all])
ax.set_title('PathMNIST (Colorectal Histology, K=9)', fontweight='bold')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_xlabel('Shots per Class')
ax.set_ylim(20, 94)
ax.legend(loc='lower right', fontsize=7.5)

# Panel 2: BloodMNIST
ax = axes[1]
ax.axhline(10.23, color=c_zs, linestyle=':', label='Zero-Shot CLIP (10.23%)')
ax.axhline(96.30, color=c_ref, linestyle='-.', alpha=0.7, label='Full ResNet-18 (11k images, 96.3%)')
ax.plot(x_all, blood_mean, 'o-', color=c_ours, linewidth=2.6, markersize=7, label='Run 6 (Ours)', zorder=6)
ax.fill_between(x_all, np.array(blood_mean) - np.array(blood_std), np.array(blood_mean) + np.array(blood_std), color=c_ours, alpha=0.18)
# Add individual seeds
for s, col in [(31, '#1565C0'), (32, '#2E7D32'), (33, '#E65100')]:
    ax.plot(x_all, blood_ours_seeds[s], 'x--', color=col, alpha=0.5, label=f'Seed {s}')
ax.annotate(f'16s: {blood_mean[4]:.2f}%\n32s: {blood_mean[5]:.2f}%', xy=(5, blood_mean[5]), xytext=(3.6, 75),
            arrowprops=dict(facecolor=c_ours, arrowstyle='->', lw=1.2),
            fontsize=8.5, fontweight='bold', color=c_ours,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8EAF6', edgecolor=c_ours, alpha=0.9))
ax.set_xticks(x_all)
ax.set_xticklabels([f'{s}s' for s in shots_all])
ax.set_title('BloodMNIST (Blood Cell Microscopy, K=8)', fontweight='bold')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_xlabel('Shots per Class')
ax.set_ylim(5, 100)
ax.legend(loc='lower right', fontsize=7.5)

# Panel 3: HAM10000 / DermaMNIST
ax = axes[2]
ax.axhline(10.68, color=c_zs, linestyle=':', label='Zero-Shot CLIP (10.68%)')
ax.axhline(38.75, color='#F57C00', linestyle='--', alpha=0.8, label='BiomedCLIP Zero-Shot (38.75%)')
ax.plot(x_lit, derma_lit['CoOp'], '^--', color=c_coop, alpha=0.8, label='CoOp (BiomedCLIP)')
ax.plot(x_lit, derma_lit['KgCoOp'], 'd--', color=c_kgcoop, alpha=0.8, label='KgCoOp (BiomedCLIP)')
ax.plot(x_lit, derma_lit['Tip-Adapter-F'], 'o--', color=c_tip_f, label='Tip-Adapter-F (BiomedCLIP)')
ax.plot(x_lit, derma_lit['BiomedCoOp'], 's-', color=c_biomed, linewidth=2.0, label='BiomedCoOp (CVPR 2025)')
ax.plot(x_all, ham_mean, 'o-', color=c_ours, linewidth=2.6, markersize=7, label='Run 6 (Ours)', zorder=6)
ax.fill_between(x_all, np.array(ham_mean) - np.array(ham_std), np.array(ham_mean) + np.array(ham_std), color=c_ours, alpha=0.18)
ax.annotate(f'Peak: {ham_mean[5]:.2f}%\n(s32: 68.66%)', xy=(5, ham_mean[5]), xytext=(3.6, 50),
            arrowprops=dict(facecolor=c_ours, arrowstyle='->', lw=1.2),
            fontsize=8.5, fontweight='bold', color=c_ours,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8EAF6', edgecolor=c_ours, alpha=0.9))
ax.set_xticks(x_all)
ax.set_xticklabels([f'{s}s' for s in shots_all])
ax.set_title('HAM10000 / DermaMNIST (Skin Lesions, K=7)', fontweight='bold')
ax.set_ylabel('Top-1 Test Accuracy (%)')
ax.set_xlabel('Shots per Class')
ax.set_ylim(5, 75)
ax.legend(loc='lower right', fontsize=7.5)

plt.tight_layout()
fig_out = 'docs/figures/fig_medical_3_grid.png'
plt.savefig(fig_out, bbox_inches='tight')
plt.close()
print(f'Successfully generated: {fig_out}')
