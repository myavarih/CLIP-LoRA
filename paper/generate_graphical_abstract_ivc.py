"""Generate a publication-grade, colorblind-safe Graphical Abstract for
Image and Vision Computing (Elsevier, ISSN 0262-8856).

Complies with IVC Guide for Authors:
- Horizontal landscape aspect ratio (~2.36:1)
- >= 1328 px wide (exports 3120 x 1320 px at 300 dpi + vector PDF)
- Readable at 13 cm print width
- Colorblind-accessible palette (Navy, Teal, Amber, Vermilion, Slate)
- All data values match verified 11-benchmark paper tables exactly.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,   # Embed TrueType fonts cleanly in PDF
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})

# Colorblind-safe palette
NAVY = "#1B365D"
NAVY_BG = "#E8EEF5"
TEAL = "#00796B"
TEAL_BG = "#E0F2F1"
AMBER = "#B45309"
AMBER_BG = "#FEF3C7"
SLATE = "#334155"
SLATE_LIGHT = "#64748B"
SLATE_BG = "#F1F5F9"
CORAL = "#C2410C"
BORDER = "#CBD5E1"
WHITE = "#FFFFFF"

fig = plt.figure(figsize=(10.4, 4.4), dpi=300, facecolor=WHITE)

# Full-canvas axes for layout, banner, and architecture diagram
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 4.4)
ax.axis("off")

# -------------------------------------------------------------------------
# 1. Top Title Banner
# -------------------------------------------------------------------------
banner = FancyBboxPatch(
    (0.18, 3.74), 10.04, 0.52,
    boxstyle="round,pad=0.04,rounding_size=0.08",
    facecolor=NAVY, edgecolor="none"
)
ax.add_patch(banner)
ax.text(
    5.20, 4.07,
    "Anchored Residual LoRA (ARL): Computationally Asymmetric Few-Shot CLIP Adaptation",
    ha="center", va="center", fontsize=12.2, fontweight="bold", color=WHITE
)
ax.text(
    5.20, 3.84,
    "Vision-Only Rank-2 LoRA  +  Frozen Offline Text Encoder  +  Cosine-Anchored Class Residuals",
    ha="center", va="center", fontsize=9.0, color="#CBD5E1"
)

# -------------------------------------------------------------------------
# 2. Left Panel Container: Asymmetric Architecture
# -------------------------------------------------------------------------
arch_bg = FancyBboxPatch(
    (0.18, 0.16), 6.22, 3.44,
    boxstyle="round,pad=0.04,rounding_size=0.10",
    facecolor="#FAFBFC", edgecolor=BORDER, linewidth=1.1
)
ax.add_patch(arch_bg)
ax.text(
    0.34, 3.42,
    "A. Asymmetric Adaptation Architecture (No Text-Encoder Backpropagation)",
    ha="left", va="center", fontsize=9.6, fontweight="bold", color=NAVY
)

def draw_box(x, y, w, h, text, fc, ec, tc=SLATE, fs=8.3, fw="bold", ls="-", lw=1.2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.07",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=fw, color=tc, linespacing=1.22)

def draw_arrow(x1, y1, x2, y2, color=SLATE, lw=1.35, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}"
    )
    ax.add_patch(arr)

# --- Vision Track (Top) ---
ax.text(0.36, 3.12, "Vision Path (Trainable)", ha="left", va="center",
        fontsize=8.0, fontweight="bold", color=NAVY)

draw_box(0.36, 2.40, 1.05, 0.56, "Few-Shot\nImage $x$", WHITE, SLATE_LIGHT, SLATE, fs=8.2)
draw_box(1.74, 2.34, 1.80, 0.68,
         "ViT-B/16 Encoder\n+ Rank-2 LoRA ($Q,K,V$)\n(110.6k params)",
         NAVY_BG, NAVY, NAVY, fs=7.9)
draw_box(3.90, 2.42, 0.88, 0.52, "Visual\nFeat. $\\mathbf{v}$", NAVY_BG, NAVY, NAVY, fs=8.1)

draw_arrow(1.44, 2.68, 1.71, 2.68, NAVY)
draw_arrow(3.57, 2.68, 3.87, 2.68, NAVY)

# --- Text Track (Bottom) ---
ax.text(0.36, 2.02, "Text Path (Frozen Offline — Zero In-Loop Text MACs)", ha="left", va="center",
        fontsize=8.0, fontweight="bold", color=TEAL)

draw_box(0.36, 1.24, 1.05, 0.58, "$K$ Class\nPrompts", WHITE, SLATE_LIGHT, SLATE, fs=8.2)
draw_box(1.74, 1.20, 1.66, 0.66,
         "Frozen Text Encoder\n(Precomputed Once)\nNO Backprop",
         SLATE_BG, SLATE_LIGHT, SLATE, fs=7.8, ls="--", lw=1.3)

# Plus node for residual
plus_cx, plus_cy = 3.82, 1.53
circle = patches.Circle((plus_cx, plus_cy), 0.14, facecolor=TEAL_BG, edgecolor=TEAL, linewidth=1.3)
ax.add_patch(circle)
ax.text(plus_cx, plus_cy, "+", ha="center", va="center", fontsize=11, fontweight="bold", color=TEAL)

# Trainable Residual & Cosine Anchor below plus
draw_box(3.14, 0.56, 1.44, 0.48,
         "Residual $\\Delta\\mathbf{F} \\in \\mathbb{R}^{K\\times 512}$\n(Trainable)",
         TEAL_BG, TEAL, TEAL, fs=7.6)

draw_box(4.84, 0.56, 1.38, 0.48,
         "Cosine Anchor $\\mathcal{L}_{\\mathrm{kg}}$\n($\\lambda_{\\mathrm{kg}}=10$, vs. $\\mathbf{f}^{(0)}$)",
         AMBER_BG, AMBER, AMBER, fs=7.5)

draw_box(4.24, 1.26, 0.84, 0.54, "Class\nProto. $\\mathbf{w}_k$", TEAL_BG, TEAL, TEAL, fs=8.0)

draw_arrow(1.44, 1.53, 1.71, 1.53, SLATE_LIGHT, ls="--")
draw_arrow(3.43, 1.53, 3.66, 1.53, SLATE_LIGHT, ls="--")
ax.text(3.55, 1.70, "$\\mathbf{f}_k^{(0)}$", ha="center", va="center", fontsize=8.0, color=SLATE)
draw_arrow(3.82, 1.07, 3.82, 1.37, TEAL)
draw_arrow(3.98, 1.53, 4.21, 1.53, TEAL)
# Anchor arrow from w_k to L_kg
draw_arrow(4.66, 1.23, 5.25, 1.07, AMBER, rad=0.15)

# --- Convergence Box (Logits + Total Loss) ---
draw_box(5.16, 2.02, 1.08, 0.72,
         "Cosine\nLogits\n$\\mathcal{L}_{\\mathrm{CE}} + \\lambda_{\\mathrm{kg}}\\mathcal{L}_{\\mathrm{kg}}$",
         AMBER_BG, AMBER, AMBER, fs=7.7)

draw_arrow(4.81, 2.66, 5.14, 2.48, NAVY)
draw_arrow(5.10, 1.62, 5.45, 1.99, TEAL)
draw_arrow(5.68, 1.07, 5.68, 1.99, AMBER, ls=":")

# --- Bottom Engineering Strip ---
strip = FancyBboxPatch(
    (0.32, 0.22), 5.94, 0.24,
    boxstyle="round,pad=0.02,rounding_size=0.05",
    facecolor="#EEF2F6", edgecolor="none"
)
ax.add_patch(strip)
ax.text(
    3.29, 0.34,
    "0 ms Merged Inference   |   216 KiB + 1 KiB/Class (fp16)   |   Modular Class Addition",
    ha="center", va="center", fontsize=7.6, fontweight="bold", color=NAVY
)

# -------------------------------------------------------------------------
# 3. Right Panel Container: Verified Quantitative Results
# -------------------------------------------------------------------------
res_bg = FancyBboxPatch(
    (6.58, 0.16), 3.64, 3.44,
    boxstyle="round,pad=0.04,rounding_size=0.10",
    facecolor="#FAFBFC", edgecolor=BORDER, linewidth=1.1
)
ax.add_patch(res_bg)
ax.text(
    6.72, 3.42,
    "B. Compute Savings & 11-Dataset Accuracy",
    ha="left", va="center", fontsize=9.1, fontweight="bold", color=NAVY
)

# --- Top Mini-Chart: Per-Step MAC Savings ---
ax_mac = fig.add_axes([0.705, 0.515, 0.260, 0.205])
ax_mac.set_facecolor(WHITE)
labels_k = ["EuroSAT\n(K=10)", "FGVC\n(K=100)", "SUN397\n(K=397)", "ImageNet\n(K=1000)"]
savings = [5.0, 35.1, 67.8, 84.1]
y_pos = np.arange(len(labels_k))
bar_colors = ["#94A3B8", "#38BDF8", "#0284C7", TEAL]

bars = ax_mac.barh(y_pos, savings, height=0.58, color=bar_colors, edgecolor="none")
ax_mac.set_yticks(y_pos)
ax_mac.set_yticklabels(labels_k, fontsize=7.3, color=SLATE)
ax_mac.invert_yaxis()
ax_mac.set_xlim(0, 104)
ax_mac.set_xticks([0, 25, 50, 75, 100])
ax_mac.tick_params(axis="x", labelsize=7.0, colors=SLATE_LIGHT)
ax_mac.set_title("Per-Step Transformer MACs Saved (%)", fontsize=8.0, fontweight="bold", color=SLATE, pad=4)
ax_mac.spines["top"].set_visible(False)
ax_mac.spines["right"].set_visible(False)
ax_mac.spines["left"].set_color(BORDER)
ax_mac.spines["bottom"].set_color(BORDER)
ax_mac.grid(axis="x", linestyle="--", alpha=0.4, color=BORDER)
ax_mac.set_axisbelow(True)

for bar, val in zip(bars, savings):
    ax_mac.text(val + 2.2, bar.get_y() + bar.get_height() / 2,
                f"-{val:.1f}%", va="center", ha="left",
                fontsize=7.4, fontweight="bold", color=NAVY)

# --- Bottom Mini-Chart: 11-Dataset Macro Accuracy ---
ax_acc = fig.add_axes([0.695, 0.188, 0.270, 0.210])
ax_acc.set_facecolor(WHITE)
shots_x = np.arange(6)
shot_labels = ["1", "2", "4", "8", "16", "32"]
arl_acc = [73.29, 76.28, 79.13, 81.43, 83.99, 86.14]
lora_acc = [72.50, 75.45, 77.45, 80.25, 82.95]

ax_acc.plot(shots_x, arl_acc, marker="o", markersize=4.5, linewidth=2.0,
            color=NAVY, label="ARL (Ours)")
ax_acc.plot(shots_x[:5], lora_acc, marker="s", markersize=4.0, linewidth=1.6,
            linestyle="--", color=CORAL, label="CLIP-LoRA")

# Annotate key points
ax_acc.annotate("83.99%", xy=(4, 83.99), xytext=(3.55, 86.2),
                fontsize=7.2, fontweight="bold", color=NAVY, ha="center")
ax_acc.annotate("86.14%", xy=(5, 86.14), xytext=(4.85, 87.3),
                fontsize=7.2, fontweight="bold", color=TEAL, ha="center")
ax_acc.annotate("+1.69 pp", xy=(2, 79.13), xytext=(2.05, 81.8),
                fontsize=7.0, fontweight="bold", color=TEAL, ha="center",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))

ax_acc.set_xticks(shots_x)
ax_acc.set_xticklabels(shot_labels, fontsize=7.3, color=SLATE)
ax_acc.set_xlabel("Shots per Class (N)", fontsize=7.5, color=SLATE, labelpad=2)
ax_acc.set_ylabel("Macro Acc. (%)", fontsize=7.5, color=SLATE, labelpad=2)
ax_acc.set_ylim(71.0, 89.2)
ax_acc.set_yticks([72, 76, 80, 84, 88])
ax_acc.tick_params(axis="y", labelsize=7.0, colors=SLATE_LIGHT)
ax_acc.set_title("11-Dataset Mean Accuracy (ViT-B/16)", fontsize=8.0, fontweight="bold", color=SLATE, pad=4)
ax_acc.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor=WHITE, edgecolor=BORDER)
ax_acc.spines["top"].set_visible(False)
ax_acc.spines["right"].set_visible(False)
ax_acc.spines["left"].set_color(BORDER)
ax_acc.spines["bottom"].set_color(BORDER)
ax_acc.grid(True, linestyle="--", alpha=0.4, color=BORDER)

# Subtle badge at bottom of Right Panel
badge = FancyBboxPatch(
    (6.70, 0.22), 3.40, 0.24,
    boxstyle="round,pad=0.02,rounding_size=0.05",
    facecolor=TEAL_BG, edgecolor="none"
)
ax.add_patch(badge)
ax.text(
    8.40, 0.34,
    "#1 Friedman Rank (8 methods, 1–16 shots, p ≤ 2.8e-5)",
    ha="center", va="center", fontsize=6.9, fontweight="bold", color=TEAL
)

# Save vector PDF and 300-dpi PNG
fig.savefig("paper/graphical_abstract_ivc.pdf", format="pdf", bbox_inches="tight", pad_inches=0.04)
fig.savefig("paper/graphical_abstract_ivc.png", format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
print("Saved paper/graphical_abstract_ivc.pdf and paper/graphical_abstract_ivc.png")
