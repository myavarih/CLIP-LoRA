# Project Notes & User Decisions

This document tracks important experimental decisions, user preferences, hyperparameter setups, and ongoing conversation context. Consult this document before each conversation turn and experiment planning.

---

## 1. Experimental Paradigms & Configurations

### Run 6 (`template_feat_lora`)
- **Architecture**: Vision LoRA ($r=2, \alpha=1.0$, `encoder=vision`) + Feature-Space Residual Prompt Learning anchored to handcrafted class prompt templates (`dataset.template`, identical prompt base to Run 2) + kgCoOp consistency anchor loss.
- **Regularization Weight**: $\lambda_{kg} = 10.0$ (completed multi-dataset evaluation; proved superior to 2.0).
- **Learning Rates**:
  - Matched base learning rates for LoRA and Prompt Residuals: `--lr 2e-4` and `--lr_prompt 2e-4`.
  - Both parameter groups are annealed together across iterations using `CosineAnnealingLR` down to $\eta_{\min} = 10^{-6}$.
- **Shots**: Standard 6-regime benchmark: `1 2 4 8 16 32`.
- **Benchmark Findings (Seeds 31, 32, 33 with Crop 0.5)**:
  - **FGVC-Aircraft**: Beats published SOTA CLIP-LoRA across all shots, reaching **59.10%** at 16-shot (+4.40 pp over literature 54.7%) and **69.44%** at 32-shot.
  - **EuroSAT**: Beats published SOTA CLIP-LoRA across all shots (1 to 16 shots), reaching **79.35%** at 1-shot (+7.05 pp lead over paper CLIP-LoRA 72.3%), **90.03%** at 4-shot (+5.13 pp over paper 84.9%), **93.13%** at 16-shot (+1.03 pp over paper 92.1%), and **94.84%** at 32-shot.
  - **Stanford Cars**: Outperforms paper CLIP-LoRA across all low-shot regimes (**70.57%** vs 70.1% at 1-shot, **74.48%** vs 73.2% at 2-shot, **78.63%** vs 77.4% at 4-shot, **82.52%** vs 82.1% at 8-shot), reaches **86.14%** at 16-shot (vs 86.3% paper, beating all prompt baselines including PLOT++ 84.6%), and peaks at **88.93%** at 32-shot.
  - **Caltech-101**: Beats paper CLIP-LoRA across all shots (**94.23%** at 1-shot, **95.04%** at 2-shot, **95.85%** at 4-shot, **96.27%** at 8-shot, **96.69%** at 16-shot), peaking at **97.34%** at 32-shot.
  - **DTD (Textures)**: Beats paper CLIP-LoRA across all shots (**55.99%** vs 54.3% at 1-shot, **62.88%** vs 59.9% at 2-shot, **66.47%** vs 63.8% at 4-shot, **70.49%** vs 67.5% at 8-shot, **74.00%** vs 72.0% at 16-shot), peaking at **75.89%** at 32-shot.
  - **Food-101**: Resolves published CLIP-LoRA degradation! Beats paper CLIP-LoRA by +0.91 to +3.38 pp (**85.21%** at 1-shot, **85.79%** at 2-shot, **86.08%** at 4-shot, **86.24%** at 8-shot, **86.58%** at 16-shot and 32-shot).
  - **Oxford-Pets**: Resolves published lack of regularization! Beats paper CLIP-LoRA across 2, 4, 8, 16 shots (**92.17%** at 2-shot, **93.07%** at 4-shot, **93.32%** at 8-shot, **93.84%** at 16-shot), peaking at **94.72%** at 32-shot.
  - **SUN397**: Beats paper CLIP-LoRA across 2, 4, 8, 16 shots (**71.74%** at 2-shot, **73.63%** at 4-shot, **74.93%** at 8-shot, **76.83%** at 16-shot), peaking at **78.45%** at 32-shot.
  - **Oxford Flowers 102**: Sets new benchmark SOTA across low-shot regimes (**85.03%** vs 83.2% at 1-shot [+1.83 pp], beating TIP-Adapter-F 83.8%; **90.84%** vs 89.8% at 2-shot [+1.04 pp]; **94.05%** vs 93.7% at 4-shot [+0.35 pp]), reaches **96.10%** at 8-shot, **97.43%** at 16-shot, and peaks at **98.24%** at 32-shot.
  - **UCF-101 (Action Recognition)**: Outperforms paper CLIP-LoRA across medium/high shots (**81.72%** vs 81.1% at 4-shot [+0.62 pp], **84.62%** vs 84.1% at 8-shot [+0.52 pp], **86.84%** vs 86.7% at 16-shot [+0.14 pp]), peaking at **88.25%** at 32-shot (+1.55 pp over 16-shot limit) with near-zero inter-seed variance ($\sigma \le 0.16\%$).
  - **10-Dataset Macro Average**: Systematically outperforms published literature across all regimes (**73.72%** vs 72.71% at 1-shot [+1.01 pp], **76.90%** vs 75.92% at 2-shot [+0.98 pp], **79.94%** vs 78.05% at 4-shot [+1.89 pp], **82.35%** vs 81.05% at 8-shot [+1.30 pp], **85.06%** vs 83.89% at 16-shot [+1.17 pp], peaking at **87.27%** at 32-shot).
  - **11-Dataset Macro Average (Full Suite including ImageNet-1k)**:
    - 1-shot: **73.29%** vs 72.50% published literature (**+0.79 pp**)
    - 2-shot: **76.28%** vs 75.45% published literature (**+0.83 pp**)
    - 4-shot: **79.13%** vs 77.45% published literature (**+1.69 pp**)
    - 8-shot: **81.43%** vs 80.25% published literature (**+1.18 pp**)
    - 16-shot: **83.99%** vs 82.95% published literature (**+1.03 pp**)
    - 32-shot: **86.14%** (+3.19 pp over literature 16-shot limit)
  - **ImageNet-1k (3-Seed Completion across 1 to 16 shots)**:
    - 1-shot: **69.05 ± 0.10%** (s31: 68.93%, s32: 69.18%, s33: 69.04%)
    - 2-shot: **70.09 ± 0.12%** (s31: 70.21%, s32: 70.13%, s33: 69.93%)
    - 4-shot: **71.13 ± 0.12%** (s31: 71.00%, s32: 71.09%, s33: 71.29%)
    - 8-shot: **72.24 ± 0.06%** (s31: 72.30%, s32: 72.25%, s33: 72.16%)
    - 16-shot: **73.31 ± 0.12%** (s31: 73.15%, s32: 73.37%, s33: 73.42%)
    - 32-shot: **74.83%** (s31 completed)
  - **Nokhod (Chickpea)**: Run 6 reaches **89.39%** at 32-shot (60.08% at 1-shot); Run 2 (Plain LoRA, Crop 0.5) achieves 54.56% (1-shot), 67.43% (2-shot), 74.38% (4-shot), 79.85% (8-shot), 84.33% (16-shot), and 89.30% (32-shot).
  - **Lobia Ghermez (Red Bean)**: Run 6 reaches **86.87%** at 32-shot (49.76% at 1-shot); Run 2 (Plain LoRA, Crop 0.5) achieves 48.39% (1-shot), 60.11% (2-shot), 62.81% (4-shot), 74.80% (8-shot), 82.59% (16-shot), and 86.69% (32-shot).
  - **Piarom Shape**: 74.96% at 32-shot.
  - **Walnut**: 62.61% at 32-shot.
  - **Peanut (Badam Zamini)**: Run 6 (Crop 0.5) reaches **91.75%** at 32-shot; Run 2 (Plain LoRA, Crop 0.5) achieves 59.60% (1-shot), 72.98% (2-shot), 78.10% (4-shot), 86.39% (8-shot), 89.64% (16-shot), and 90.18% (32-shot).
- **Outstanding Runs to 100% 11-Dataset Benchmark**:
  - ImageNet-1k: Only 2 runs remaining! (Seed 32: shot 32; Seed 33: shot 32). Seeds 31, 32 & 33 are 100% completed across shots 1 to 16. All other 10 public datasets are 100% completed.

---

## 2. Data Augmentation & Image Preprocessing Policies

- **Crop Scale vs. SquarePad**:
  - Conservative crop range: $0.5$ to $1.0$ (`--resize_mode crop --crop_scale 0.5`), following Tip-Adapter style area cropping with square padding (`RandomCropSquarePad`).
  - To activate crop scaling, `--resize_mode crop` **must** be explicitly provided alongside `--crop_scale 0.5` (since `--resize_mode` defaults to `pad` / letterbox).
- **Vertical Flipping (`--vflip` / `--no-vflip`)**:
  - **Agricultural / Unoriented Datasets** (Walnut, Peanut, Piarom Dates, Pistachio, Beans, Chickpeas, DTD texture, EuroSAT satellite): Vertical flipping is appropriate (`--vflip`, enabled by default).
  - **Oriented Datasets / Vehicles** (FGVC Aircraft, Stanford Cars): Vertical flipping must **always be disabled** (`--no-vflip`).

---

## 3. Seed Conventions & Evaluation Splits

- **Current Evaluation Seed Suite**: `31 32 33` (for upcoming Run 6 ablations).
- **Prior Benchmark Suites**:
  - Suite 1 (Reports 1–5): `11 12 13`.
  - Suite 2 (Augmentation / Crop ablation): `21 22 23`.
- **Few-Shot Sampling**: Dynamic seed-based split generation (`split_zhou_<dataset>.json`) ensuring non-overlapping few-shot train sets and disjoint full test sets.

---

## 4. Medical Benchmark Datasets

- **HAM10000 (DermaMNIST)**:
  - 7 dermatoscopic classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.
  - Grouped by `lesion_id` to strictly prevent patient-level leakage across splits.
  - Template: `['a dermatoscopic photo showing {}.']`.
  - **Run 6 Benchmark Results (Seeds 31, 32, 33 with Crop 0.5)**:
    - Zero-Shot: **10.68%** (BiomedCLIP Zero-Shot: 38.75%).
    - 1-shot: **30.75 ± 15.75%** (beats CoOp 25.88%, KgCoOp 27.10%, CoCoOp 24.51%).
    - 2-shot: **27.27 ± 12.75%** (beats CoCoOp 24.96%).
    - 4-shot: **41.18 ± 7.22%** (beats KgCoOp 35.35%, CoCoOp 25.29%).
    - 8-shot: **57.65 ± 3.06%** (beats CoOp 46.80% by **+10.85 pp**, Tip-Adapter-F 43.87% by **+13.78 pp**, KgCoOp 38.79% by **+18.86 pp**).
    - 16-shot: **57.68 ± 2.45%** (beats Tip-Adapter-F 53.86% by **+3.82 pp**, CoOp 51.07% by **+6.61 pp**, KgCoOp 36.59% by **+21.09 pp**).
    - 32-shot Peak: **66.43 ± 2.41%** (Seed 32: **68.66%**, outperforming BiomedCoOp's 16-shot ceiling of 62.59% by **+3.84 to +6.07 pp**).
- **BloodMNIST (Peripheral Blood Cell Microscopy)**:
  - 8 leukocyte morphology classes: `basophil`, `eosinophil`, `erythroblast`, `immature granulocyte`, `lymphocyte`, `monocyte`, `neutrophil`, `platelet`.
  - 17,092 RGB microscopic images (11,959 train, 1,712 val, 3,421 test).
  - Template: `['a microscopic photo of a {}, a type of blood cell.']`.
  - **Run 6 Benchmark Results (Seeds 31, 32, 33 with Crop 0.5)**:
    - Zero-Shot: **10.23%** (random chance: 12.50%).
    - 1-shot: **40.16 ± 4.24%** (+29.93 pp over Zero-Shot).
    - 2-shot: **55.04 ± 3.76%** (+44.81 pp over Zero-Shot).
    - 4-shot: **66.75 ± 5.78%** (+56.52 pp over Zero-Shot).
    - 8-shot: **77.13 ± 2.15%** (+66.90 pp over Zero-Shot).
    - 16-shot: **85.77 ± 0.74%** (+75.54 pp over Zero-Shot, $\sigma = 0.74\%$).
    - 32-shot Peak: **89.38 ± 0.53%** (Seed 32 reaches **89.97%**, within 6.33 pp of full 11,959-image supervised ResNet-18 ceiling of 96.30%).
- **PathMNIST (Colorectal Histopathology)**:
  - 9 tissue texture classes: `adipose tissue`, `background`, `debris`, `lymphocytes`, `mucus`, `smooth muscle`, `normal colon mucosa`, `cancer-associated stroma`, `colorectal adenocarcinoma epithelium`.
  - 107,180 RGB histopathology patches (89,996 train, 10,004 val, 7,180 test).
  - Template: `['a histopathological photo showing {}.']`.
  - **Run 6 Benchmark Results (Seeds 31, 32, 33 with Crop 0.5)**:
    - Zero-Shot: **25.65%** (BiomedCLIP Zero-Shot: 30.65%).
    - 1-shot: **60.27 ± 5.63%** (s31: 64.42%, s32: 62.52%, s33: 53.86%) — beats BiomedCoOp (59.82%), KgCoOp (59.02%), CoOp (57.34%), Tip-Adapter-F (52.81%).
    - 2-shot: **63.69 ± 2.46%** (s31: 64.96%, s32: 65.25%, s33: 60.85%) — beats BiomedCoOp (59.79%), Tip-Adapter-F (58.90%), CoOp (59.68%).
    - 4-shot: **70.82 ± 2.49%** (s31: 73.51%, s32: 68.58%, s33: 70.38%) — beats KgCoOp (68.77%), CoOp (68.66%), competitive with BiomedCoOp (71.19%).
    - 8-shot: **80.02 ± 2.87%** (s31: 76.88%, s32: 82.49%, s33: 80.70%) — beats BiomedCoOp (74.78%) by **+5.24 pp**, Tip-Adapter-F (74.51%) by **+5.51 pp**, CoOp (75.00%) by **+5.02 pp**.
    - 16-shot: **87.93 ± 0.59%** (s31: 87.55%, s32: 88.61%, s33: 87.62%) — beats Tip-Adapter-F (80.43%) by **+7.50 pp**, BiomedCoOp (79.05%) by **+8.88 pp**, CoOp (79.63%) by **+8.30 pp**, KgCoOp (73.58%) by **+14.35 pp**, and HistoSB-Net (84.17%) by **+3.76 pp**.
    - 32-shot Peak: **86.25 ± 3.04%** (Seed 31 reaches **89.68%**, closing to within 1.02 pp of the 89,996-image full dataset supervised ResNet-18 benchmark of 90.70%).
    - Deliverable Docs: `docs/medical_benchmarks_pathmnist.md`, Section 5 of `docs/main7.tex` / `docs/main7.pdf`, and Section 7 of `docs/public_benchmarks_report7.md`.

---

---

## 6. Completed Run 6 Ablation Campaign (23 Runs Evaluated)

- **Goal**: Rigorously decouple data augmentation from architecture and map the consistency anchor sensitivity landscape to defend Run 6 as a SOTA contribution in top-tier conferences.
- **Status**: **Completed (23/24 runs)** across 4 archetypes (FGVC-Aircraft, DTD, EuroSAT, Oxford Flowers). Only `ablation_lora_crop05_eurosat` remains unrun.
- **Key Findings**:
  1. **Augmentation Decoupling (Part A)**: Tip-Adapter Crop 0.5 *alone* degrades Plain LoRA on geometric objects (FGVC drops from 54.7% to 48.44% at 16-shot; Flowers drops from 83.2% to 73.04% at 1-shot). In contrast, Run 6 outperforms published CLIP-LoRA **under identical literature Crop 0.08 across all datasets** (FGVC 55.70% vs 54.7%, DTD 73.84% vs 72.0%, EuroSAT 79.41% vs 72.3%, Flowers 84.72% vs 83.2%). This conclusively disproves that Run 6 gains are an artifact of data augmentation.
  2. **Regularization Landscape ($\lambda_{\text{kg}}$, Part B)**: The accuracy landscape is smooth and convex across $\lambda_{\text{kg}} \in \{0.0, 2.0, 5.0, 10.0, 15.0\}$. On FGVC, $\lambda_{\text{kg}}=10.0$ achieves the highest peak accuracy (59.10%, +0.86 pp over unregularized $\lambda=0$), validating prototype anchoring against prototype drift in fine-grained low-shot domains.
- **Reporting Scope Policy**: Per explicit user instruction, the latest flagship documentation (`docs/main7.tex`, `docs/main7.pdf`, and `docs/public_benchmarks_report7.md`) **strictly and exclusively covers the 11 public vision-language datasets** (Caltech-101, DTD, EuroSAT, FGVC, Food-101, Pets, Cars, SUN397, Flowers, UCF-101, ImageNet-1k) along with the public benchmark ablations. Medical benchmarks (PathMNIST, BloodMNIST, HAM10000) are partitioned into dedicated standalone reports (`docs/medical_benchmarks_pathmnist.md`).
- **Primary Deliverables**:
  - Standalone Ablation Report: `docs/run6_ablation_study.md`
  - 11-Dataset Flagship Report: `docs/public_benchmarks_report7.md` and compiled PDF `docs/main7.pdf` (source: `docs/main7.tex`)
  - Publication Figures: `docs/figures/fig_ablation_decoupling.png` and `docs/figures/fig_ablation_lambda_sensitivity.png`

---

## 7. Paper Writing Decisions (2026-11-02)

- Plan: `~/.gemini/antigravity-cli/brain/151f24ed-8cf6-422e-b9fe-dfba9e8f9a0a/paper_plan.md`; template `docs/arxiv_template/`.
- Method name placeholder **ARL** (Anchored Residual LoRA), may change; never say "Run 6" in paper.
- Scope: 11 public benchmarks only (no medical, no agricultural datasets).
- No new runs for now; use existing results only (partial component ablation from existing rows). ~8-9 pages + appendix.
- Framing: asymmetric adaptation (vision LoRA + anchored TaskRes-style text residual + KgCoOp anchor); disclose lambda_kg chosen on 4 datasets.
- Verified config (2026-11-02): 250 x shots iters, batch 32 (same as CLIP-LoRA); LoRA on q,k,v (default, NOT q,v as main7 says), dropout 0.25, vision only; aug also has ColorJitter 0.1 + Gaussian noise 0.015 + S&P 0.005. ablation_lora_crop05 used --encoder vision -> it is a component row (vision-LoRA only), not a clean crop control.
- Manuscript Verification & Audit (2026-11-05): Verified all numbers in `paper/*.tex` against `experiments_output/run6_template_feat_lora_kg10_crop05_*/all_shots_summary.json`, `experiments_output/ablation_*/all_shots_summary.json`, and `scratch/literature_results.json`. Replaced raster `.png` figure inclusions with vector `.pdf` exports (`paper/generate_paper_figures.py`), cleaned unused medical references from `paper/references.bib` (26/26 valid and cited), fixed `K \approx 100` 4-shot mean training time (`6.9m` -> `7.2m` / `432.2s`) in `Table 4`, removed inaccurate `"recent"`/`"recently"` temporal wording for 2021–2024 citations, and resolved all `paper-audit` Critical (`P0`) and Major (`P1`) issues (`0/0`).
- Competitor Benchmark Integration & Roadmap Expansion (2026-11-05): Downloaded full arXiv sources and integrated head-to-head comparisons against CLIP-SVD (TMLR 2026), Sparse Optimization (ICCV 2025), FMLoRA/EFMLoRA (AAAI 2026), 2SFS (CVPR 2025), and ADK (Dec 2025) into `paper/sec_related.tex` and `paper/sec_experiments.tex` (Table 2 and vector figure `fig_competitor_comparison.pdf`), demonstrating ARL's state-of-the-art status across 4-shot, 8-shot, and 16-shot regimes without text backpropagation. Removed author placeholders in `paper/main.tex` for professor feedback review. Expanded `paper/sec_limitations.tex` and `paper/sec_conclusion.tex` with an actionable research roadmap: extreme biomedical domain shifts (PathMNIST/BloodMNIST/HAM10000), cross-dataset catastrophic forgetting matrices, base-to-novel generalization, dynamic shot-adaptive scheduling $\lambda_{\mathrm{kg}}(N) = \lambda_0/\sqrt{N}$, OOD domain shifts, and zero-overhead LLM knowledge anchoring. Recompiled `paper/main.pdf` (18 pages, 0 errors) and passed `paper-audit`.
- Professor Feedback Revisions (2026-11-09): Addressed professor's annotated feedback from `/home/emmwhy/Downloads/main (6).pdf`: (1) Updated title to specify target task: "Anchored Residual LoRA: Asymmetric Vision--Language Adaptation for Few-Shot Image Classification"; (2) Restructured the abstract to shorten the opening preamble, frame the challenge generally around few-shot VLM fine-tuning, and clearly articulate the inherent issues of text-encoder fine-tuning (backpropagation compute redundancy over static prompts and unregularized prototype drift under scarce data) before introducing ARL; (3) Replaced conversational phrasing ("we ask") in Section 1 (`sec_intro.tex`) with standard academic investigation prose ("In this work, we investigate whether adapting the deep text transformer is truly necessary..."); successfully recompiled `paper/main.pdf` (18 pages, 0 errors).
- Manuscript Critique & Methodological Calibration (2026-11-13): Applied all "Improvements Without Additional Runs" from `docs/paper_improvement_recommendations.md` across `paper/*.tex` and `paper/generate_paper_figures.py`: (1) Fixed Figure 2 (`fig:architecture`) TikZ arrow crossing and moved it to Figure 1 in `sec_intro.tex`; (2) Reframed contribution around computational asymmetry (eliminating text-encoder backpropagation via precomputed embeddings + feature residuals) rather than "predominantly visual shift"; (3) Treated $\lambda_{\mathrm{kg}}$ as a stability--plasticity trade-off (`cosine anchoring regularizer`, removing vMF/trust-region claims); (4) Split 4 development datasets (FGVC, DTD, EuroSAT, Flowers) from 7 retrospective held-out datasets (`-0.40, +0.43, +1.21, +0.93, +0.65` pp vs. imported CLIP-LoRA); (5) Corrected Food-101 1--4 shot interpretation (narrows gap to 86.10% zero-shot, surpasses from 8 shots onward); (6) Recast external comparisons as unaligned cross-paper context, added descriptive 3-seed 95% $t$-interval half-widths (`±0.73, ±0.57, ±0.31, ±0.14, ±0.15` pp), removed unmeasured speedup claims, clarified $K$-dependent parameter scaling, and acknowledged augmentation confounding; (7) Shortened abstract, moved full 11-dataset table, gain bar figure, and contemporary comparison to `sec_appendix.tex`, and replaced `sec_limitations.tex` roadmap with the 5 core methodological limitations (removing biomedical results/speculative designs); (8) Fixed `\textbf{...}` legend artifacts in `fig_competitor_comparison` and second-best underlines in `tab:competitors_2025_2026` and `tab:master_benchmark`.
- Round 2 Review Upgrades & Separate ESWA Build (2026-11-13): Applied general (A1--A7) and ESWA-specific (B1--B4) zero-extra-run improvements across `paper/`: (1) Quantified analytic ViT-B/16 MAC savings ($5.0\%$ at $K=10$ to $84.1\%$ at $K=1{,}000$) in `sec_method.tex` and `tab:efficiency`, framing ImageNet-1k/SUN397 as an accuracy-vs-compute trade-off; (2) Added dataset-level Wilcoxon signed-rank & Friedman/Nemenyi tests (`tab:stats_summary` and `fig_critical_difference.pdf`, $\mathrm{CD}=3.17$ at $\alpha=0.05$); (3) Cited CLIP-LoRA Section 5 encoder-location ablation in `sec_related.tex` and `sec_experiments.tex`; (4) Added Algorithm 1 in `sec_method.tex`, toned down `sec_conclusion.tex` and Food-101 phrasing, fixed Fig. 1 (`\Delta\mathbf{f}_k \in \mathbb{R}^{512}`), footnoted EuroSAT `---` in `tab:ablation_decoupling`, and fixed `deng2026efficiently`/`koleilat2026clip` in `references.bib`; (5) Preserved `paper/main.tex` (`main.pdf`) as the general version and created `paper/main_eswa.tex` (`main_eswa.pdf`) with `sec_eswa_practical.tex` and `sec_eswa_declarations.tex` (Highlights $\le 85$ chars, fp16 storage `216 KiB + 1 KiB/class`, zero inference overhead, label-set extensibility property, $\lambda_{\mathrm{kg}}$ practitioner table, and CRediT/interest/data/GenAI declarations; `elsarticle.cls` is absent locally so `main_eswa.tex` uses clean single-column `article` with a commented drop-in `elsarticle` header).
- ESWA Submission Adaptation & Double-Anonymized Separation (2026-11-15): Aligned `paper/main_eswa.tex` with *Expert Systems with Applications* (ESWA) double-anonymized peer-review and Guide for Authors rules: (1) Removed Highlights and identifying sections (author placeholders, CRediT, Declaration of Competing Interest) from the anonymized manuscript `paper/main_eswa.tex` and `paper/sec_eswa_declarations.tex`, retaining only anonymized Data/Code Availability and Elsevier's Generative AI declaration before References; (2) Added continuous line numbering (`\usepackage[mathlines]{lineno}` + `\linenumbers` starting at `\input{sec_intro}`, keeping Title/Abstract/Keywords unnumbered per `elsarticle` convention), `\onehalfspacing`, and cleared `pdfauthor` metadata in `paper/main_eswa.pdf` (27 pp); (3) Created standalone Highlights files (`paper/highlights_eswa.txt`, `paper/highlights_eswa.tex`/`pdf`, and `paper/highlights_eswa.docx` for Editorial Manager, all 5 bullets $\le 79$ chars); (4) Created standalone Title Page `paper/title_page_eswa.tex`/`pdf`/`docx` with authors Mohammad Yavari (`m_yavari84@comp.iust.ac.ir`, corresponding) and Mohammad Reza Mohammadi (`mrmohammadi@iust.ac.ir`), School of Computer Engineering, IUST, CRediT roles, Declaration of Competing Interest, Funding, and Data/Code Availability (no Acknowledgements); (5) Added one-page ESWA Cover Letter (`paper/cover_letter_eswa.tex`/`pdf`/`txt`), Title Page (`paper/title_page_eswa.tex`/`pdf`/`docx`/`txt` with Mohammad Yavari's ORCID `0009-0002-3616-3971`), Declaration of Interest (`paper/declaration_of_interest_eswa.tex`/`pdf`/`docx`/`txt`), and ORCID Information (`paper/orcid_info_eswa.tex`/`pdf`/`docx`/`txt`).

- Image and Vision Computing (IVC, Elsevier ISSN 0262-8856) Submission Adaptation (2026-11-21): Reviewed official live IVC Guide for Authors and Editorial Manager upload PDFs; created dedicated IVC submission files without altering `main.tex` or `main_eswa.tex`: (1) `paper/abstract_ivc.tex`/`pdf` (1 page, 238 words strictly $\le 250$ words, stand-alone, all abbreviations defined, 6 keywords within 1--7 limit) for Editorial Manager's required `Abstract` upload slot; (2) `paper/main_ivc.tex`/`pdf` (27 pp, 0 errors/warnings) adapted for IVC's **single-anonymized** peer-review model with full Title Page metadata (authors, IUST affiliation, corresponding email, ORCID), numbered citations in order of appearance (`unsrtnat`, `[1]`), globally disabled table cell shading (`\RenewDocumentCommand{\rowcolor}{o m o o}{}` per IVC Tables rule), Appendix `A.1` numbering (`\counterwithin`), CV-reframed `paper/sec_ivc_practical.tex`, and required back-matter directly before References (`paper/sec_ivc_declarations.tex`: CRediT, Competing Interest, verbatim Funding statement, Data Availability, and IVC's exact GenAI declaration heading); main-text word count (~6,600 words excluding references, tables, captions, and appendix) sits cleanly inside IVC's 4,500--7,500 word range; (3) `paper/highlights_ivc.txt` and `paper/highlights_ivc.docx` (5 bullets, all $\le 79$ chars).
- IVC Graphical Abstract (2026-11-21): Generated `paper/graphical_abstract_ivc.pdf` (vector) and `paper/graphical_abstract_ivc.png` (`3171 x 1344 px`, 300 dpi, 2.36:1) via `paper/generate_graphical_abstract_ivc.py`, visually inspected for zero overlap and colorblind accessibility.
- **Paper Extension Plan Locked (2026-11-21; Pruned & IVC-Updated 2026-12-14)**: User confirmed building a major extension (`docs/extension_improvements_plan.md` + `docs/kaggle_extension_runs_guide.md`): (1) Complete clean core ablations (matched Dual-Tower CLIP-LoRA, clean lit aug decoupling, Food-101/Oxford-Pets $\lambda_{\text{kg}}$ sweep, drift logging, GPU efficiency benchmark — **99% complete**); (2) Primary anchor upgrade: offline `Qwen2.5-32B-Instruct` ADK 5-facet multi-prompt bank + non-averaged closest-anchor loss (`mean`/`min`/`softmin`, **pruned to `kg ∈ {0, 10}`**), with Two-Stage CoOp $\rightarrow$ ARL 4-dataset controlled comparison; (3) Base-to-Novel generalization (11 datasets) & Catastrophic Forgetting / cross-dataset transfer; (4) Multi-backbone generalization via `open_clip` (**SigLIP pruned to 6 key datasets**: `fgvc, dtd, eurosat, oxford_flowers, food101, oxford_pets`; BiomedCLIP on 5 clinical modalities: `HAM10000`, `BloodMNIST`, `PathMNIST`, plus `OrganAMNIST` CT and `OCTMNIST` Retinal OCT); (5) **WS7 (IVC Editorial Review):** Matched + efficiency comparison against **CLIP-AST (Zhang et al., CVPR 2025)**.

---

## 8. Remote Compute & Download Rules (2026-12-02)

- **Kaggle CLI Setup**: Installed `kaggle 2.2.5` (`kagglesdk 0.1.38`) via `uv tool install --with six kaggle`. Four accounts configured under `~/.kaggle/{emmwhy,emmwhy1,emmwhy2,emmwhy3}/access_token` (`chmod 600`); authenticated via `KAGGLE_API_TOKEN`. Past notebook versions are accessible via `kagglesdk` with `version_label="vN"`. **Note (2026-12-08):** `emmwhy1`, `emmwhy2`, `emmwhy3` were banned/locked by Kaggle (`401 Unauthorized`); only `emmwhy` remains active.
- **Minimal Download Policy**: When downloading completed remote runs (Kaggle or Colab), **ONLY download `.json` result files** (e.g., `all_shots_summary.json`, `experiment_info.json`, drift/benchmark JSONs)—never bulk-download visualization PNGs, model checkpoints, datasets, or copied `my_impl/` folders.
- **IUST University JupyterLab GPU Server (2026-12-10)**:
  - Endpoint: `https://colab.iust.ac.ir/user/m_yavari84` (JupyterLab REST + WebSocket API; token stored at `~/.iust_gpu/token`, `chmod 600`; internal TLS cert requires `ssl.CERT_NONE` in Python clients; requires IUST NAC portal login on this host).
  - Hardware: `NVIDIA A100-SXM4-80GB MIG 1g.10gb` (9.7 GB VRAM, PyTorch 2.5.1, CUDA 12.4), 80 CPU cores, 503 GB RAM, 6.9 TB free on `/home/m_yavari84`. PyPI works directly; `huggingface.co` may require mirror/upload.
  - Note: 9.7 GB VRAM easily fits all ARL runs (`~3.2 GB` even at `K=397`) and Dual-LoRA runs for `K <= 100` (`~3.4–5.1 GB`), while `K=1000` ImageNet Dual-LoRA (~15+ GB) should stay on Kaggle `emmwhy` (15 GB T4).
- **Heavy Dataset Downloads/Uploads (2026-12-18):** Do **not** download or upload large datasets (`>100 MB`, e.g., UCF-101, SUN397, Food-101) automatically over the current connection—give the user the exact shell command (copied via `wl-copy`) so they can run it on a cheaper network.
