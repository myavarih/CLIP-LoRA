# ARL Paper Extension: Summary of Planned Improvements

This document summarizes the agreed-upon technical plan for extending **Anchored Residual LoRA (ARL)** into a comprehensive, reviewer-proof journal/conference paper. With an unconstrained Kaggle compute budget, the extension closes every methodological gap in the current manuscript while introducing a principled multi-prompt anchoring mechanism, base-to-novel & forgetting evaluations, and cross-backbone/medical generalization.

---

## 1. Root-Cause Diagnosis: Why $\lambda_{\text{kg}}$ Currently Looks Flat

In our initial 4-dataset ablation (`FGVC`, `DTD`, `EuroSAT`, `Flowers102`), varying $\lambda_{\text{kg}} \in \{0, 2, 5, 10, 15\}$ produced small in-domain deltas and $\lambda_{\text{kg}} = 0$ frequently won at 8–16 shots. Three mechanisms explain this:

1. **Weak / Misaligned Starting Anchor ($\mathbf{f}_k^{(0)}$):** On specialized fine-grained or medical domains (e.g., HAM10000 zero-shot $= 10.68\%$, BloodMNIST $= 10.23\%$), averaging generic templates produces a prototype far from the true visual cluster. Pulling $\mathbf{w}_k$ back toward a misaligned anchor caps plasticity.
2. **Evaluated Only on In-Domain Specialized Splits:** Anchoring's primary benefit is **stability and representation preservation**—which shows up most strongly on (a) high-zero-shot datasets (**Food-101**, **Oxford-Pets**), (b) **Base-to-Novel** unseen classes, and (c) **Cross-Dataset / Catastrophic Forgetting** transfer—none of which were included in the $\lambda_{\text{kg}}$ sweep.
3. **Centroid Blurring from Prompt Averaging:** Averaging diverse prompts/descriptions into a single vector $\bar{\mathbf{f}}_k^{(0)}$ blurs distinct visual sub-modes (viewpoints, textures, parts) into a compromised midpoint.

---

## 2. Core Methodological Upgrades

### 2.1 Primary Upgrade: Offline LLM Multi-Prompt Anchors + Closest-Anchor Loss (ADK-Inspired)
Inspired by **ADK** (*Auxiliary Descriptive Knowledge*, Lee et al., `arXiv:2512.17313`), we enrich the starting point **offline** while strictly preserving ARL's core computational asymmetry (**zero text-encoder backpropagation**):

1. **Offline LLM Description Generation:** For each class $k$, generate $M$ visually grounded descriptions $\{d_{k,1}, \dots, d_{k,M}\}$ offline using an LLM, encode them once through the frozen text encoder $g_\phi$, and cache the normalized anchor bank $\mathcal{A}_k = \{\mathbf{f}_{k,1}^{(0)}, \dots, \mathbf{f}_{k,M}^{(0)}\} \subset \mathbb{S}^{D-1}$.
2. **Non-Averaged Closest-Anchor Loss:** Instead of averaging $\mathcal{A}_k$ into one centroid, allow the adapted prototype $\mathbf{w}_k = \operatorname{norm}(\mathbf{f}_k^{\text{init}} + \Delta\mathbf{f}_k)$ to anchor to its **nearest** semantic description in $\mathcal{A}_k$:
   - **Hard Closest-Anchor:**
     $$\mathcal{L}_{\text{multi-kg}}^{\text{hard}}(\Delta\mathbf{F}) = \frac{1}{K} \sum_{k=1}^K \min_{m \in \{1,\dots,M\}} \left(1 - \mathbf{w}_k^\top \mathbf{f}_{k,m}^{(0)}\right)$$
   - **Smooth Soft-Min Closest-Anchor (temperature $\gamma > 0$):**
     $$\mathcal{L}_{\text{multi-kg}}^{\text{soft}}(\Delta\mathbf{F}) = \frac{1}{K} \sum_{k=1}^K \left(1 - \gamma \log \sum_{m=1}^M \exp\!\left(\frac{\mathbf{w}_k^\top \mathbf{f}_{k,m}^{(0)}}{\gamma}\right) + \gamma \log M\right)$$
   *(We will ablate `mean` vs. `hard-min` vs. `soft-min`, as well as optional ADK-style non-parametric instance attention at inference for novel classes.)*

### 2.2 Controlled Comparison: Two-Stage CoOp $\rightarrow$ ARL
To test whether a learned text-space warm-up outperforms offline LLM anchors:
- **Stage 1:** Train a lightweight CoOp prompt learner on the $N$-shot support set; freeze the resulting class embeddings as $\mathbf{f}_k^{(0)}$.
- **Stage 2:** Run standard ARL (vision LoRA + anchored feature residual $\Delta\mathbf{f}_k$).
- **Scope:** Evaluated on the 4-dataset ablation suite (`FGVC`, `DTD`, `EuroSAT`, `Food-101`) + Base-to-Novel to directly compare accuracy, novel-class overfitting, and compute cost (since Stage 1 requires text backprop).

---

## 3. Six-Workstream Experimental Roadmap

| Workstream | Objective | Datasets & Protocol | Status |
| :--- | :--- | :--- | :--- |
| **WS1: Clean Core Ablations & Matched Baselines** | Close all reviewer gaps: matched Dual-tower CLIP-LoRA, full factorial ablation (ZS, Vision-LoRA, Residual-only, ARL $\lambda=0$, ARL $\lambda>0$, Dual-LoRA), clean augmentation decoupling, $\lambda_{\text{kg}}$ sweep on Food-101 & Oxford-Pets, prototype drift logging, and measured step-time/VRAM benchmark. | 11 public datasets for matched Dual-LoRA; 4 archetypes + Food-101/Pets for factorial, aug, & $\lambda_{\text{kg}}$ sweeps; $K \in \{10,100,397,1000\}$ for speed/VRAM. Paired seeds `31 32 33` (optionally `34 35`). | **Partially runnable NOW** (matched Dual-LoRA, EuroSAT Vision-LoRA, Food/Pets $\lambda_{\text{kg}}$, aug isolation). Drift logging & efficiency script need small code updates. |
| **WS2: Better Anchor & Multi-Prompt Closest Loss** | Validate LLM multi-prompt bank + `min`/`softmin` closest-anchor loss vs. averaged templates vs. Two-Stage CoOp $\rightarrow$ ARL. Re-run $\lambda_{\text{kg}}$ sensitivity with the stronger anchor to demonstrate why $\lambda_{\text{kg}} > 0$ now matters consistently. | 4-dataset ablation (`FGVC`, `DTD`, `EuroSAT`, `Food-101`) for `mean` vs. `hard-min` vs. `soft-min` vs. CoOp $\rightarrow$ ARL; full 11 datasets for winning recipe. | Requires `my_impl/` update + offline LLM prompt JSON generation. |
| **WS3: Base-to-Novel Generalization** | Evaluate unseen-class generalization (50/50 base/novel split, 16-shot). Base uses $\mathbf{w}_k$, Novel uses frozen $\mathbf{f}_{k,\text{novel}}^{(0)}$ (template or LLM) with adapted $f_{\theta,\text{LoRA}}$. Report Base, Novel, and Harmonic Mean (HM). | All 11 public datasets (3–5 paired seeds), comparing Dual-LoRA, ARL ($\lambda=0$), ARL ($\lambda=10$), and ARL + LLM Multi-Prompt. | Requires `--split_mode base_novel` in `my_impl/`. |
| **WS4: Catastrophic Forgetting & Cross-Dataset Transfer** | Measure retention of pretrained alignment under adaptation: (1) ImageNet 16-shot $\rightarrow$ zero-shot on the other 10 datasets; (2) Adaptation on specialized datasets (`FGVC`, `EuroSAT`, `Food-101`) $\rightarrow$ zero-shot retention on `ImageNet` & `Caltech-101`. | 11 public datasets. Directly tests whether $\lambda_{\text{kg}} > 0$ and multi-prompt anchoring prevent forgetting vs. $\lambda_{\text{kg}}=0$ and Dual-LoRA. | Requires `--eval_cross_datasets` hook in `my_impl/`. |
| **WS5: Multi-Backbone Generalization (SigLIP & BiomedCLIP)** | Prove ARL is backbone-agnostic: (1) **SigLIP** (`ViT-B-16-SigLIP`) on general benchmarks; (2) **BiomedCLIP** (`PubMedBERT + ViT-B/16`) on medical benchmarks (where ZS anchors are meaningful, testing $\lambda_{\text{kg}}$ under domain shift). | SigLIP: 11 public datasets (or 4-archetype + Food/Pets + ImageNet); BiomedCLIP: medical suite. Compare ARL vs. Dual-LoRA on every backbone. | Requires `open_clip` backbone adapter in `my_impl/`. |
| **WS6: Medical Benchmarks Extension** | Evaluate OpenAI CLIP + BiomedCLIP + LLM medical descriptions + Closest-Anchor ARL on 5 distinct clinical imaging modalities (RGB + CT + OCT). | **3 RGB ready:** `HAM10000` (dermoscopy), `BloodMNIST` (hematology), `PathMNIST` (histopathology). **2 radiological/ophthalmic added:** `OrganAMNIST` (Abdominal CT, 11 classes) and `OCTMNIST` (Retinal OCT, 4 classes). | Loaders for 3 medical datasets exist; add `setup_organamnist.py` & `setup_octmnist.py` via `medmnist`. |
| **WS7: IVC Review — CLIP-AST (CVPR 2025) Comparison** | Directly address IVC editorial feedback (*"Adaptive Parameter Selection for Tuning Vision-Language Models"*, Zhang et al., CVPR 2025). Contrast CLIP-AST's dual-tower AdamW second-moment parameter selection (which still requires full text-encoder backpropagation over all $K$ classes) against ARL's zero-text-backprop asymmetry. | (1) Compile published ViT-B/16 11-dataset few-shot & Base-to-Novel numbers from Zhang et al. (CVPR 2025); (2) Run **matched-protocol CLIP-AST** on 4-archetype suite (`FGVC`, `DTD`, `EuroSAT`, `Food-101`) + Base-to-Novel; (3) Benchmark CLIP-AST step latency & peak VRAM in `benchmark_efficiency.py` across $K \in \{10, 100, 397, 1000\}$. | Planned (re-implement/adapt CLIP-AST in `my_impl/` + efficiency benchmark). |

---

## 3.5 Offline Open-Weight LLM Prompt Generation (ADK-Style)

To make offline multi-prompt generation 100% open-weight and reproducible (no proprietary API lock-in), we use **`Qwen/Qwen2.5-32B-Instruct`** (4-bit / GPU+CPU `device_map="auto"` on IUST A100 MIG + 80 CPU cores / 503 GB RAM) via `my_impl/generate_llm_prompts.py --provider hf`, prompting for $M=5$ distinct ADK-style observable visual facets per class (shape/structure, color/texture, discriminative parts, viewpoint/context, and domain-specific cues).

---

## 4. Planned Code Updates in `my_impl/`

Before launching Phases 2–5 on Kaggle, we will implement these modular updates in `my_impl/` (after your go-ahead):

1. **Prototype Drift & Validation Selection Logging (`lora.py`, `main.py`):** Log $\frac{1}{K}\sum_k \cos(\mathbf{w}_k, \mathbf{f}_k^{(0)})$, $\|\Delta\mathbf{f}_k\|_2$, and validation-set accuracy in `run_summary.json` so hyperparameter selection is strictly validation-only.
2. **Residual-Only Mode (`--method res_only`):** Freezes vision LoRA to complete the clean factorial ablation table.
3. **LLM Multi-Prompt & Closest-Anchor Loss (`losses.py`, `lora.py`, `llm_prompts/`):** Load per-class JSON descriptions, support `--anchor_mode {mean, min, softmin}` and `--anchor_temp`, plus optional ADK instance-attention evaluation.
4. **Two-Stage CoOp $\rightarrow$ ARL (`train_coop.py`, `lora.py`):** Support `--method coop_then_arl --stage1_iters <N>`.
5. **Base-to-Novel & Cross-Dataset Evaluation (`datasets/utils.py`, `lora.py`):** Deterministic 50/50 base/novel class splitter + post-training cross-dataset zero-shot evaluation loop.
6. **Multi-Backbone Wrapper (`backbone_loader.py`):** Unified `open_clip` wrapper for **SigLIP** (handling sigmoid loss + `logit_bias`) and **BiomedCLIP** (PubMedBERT tokenizer + ViT-B/16 LoRA injection).
7. **Hardware Efficiency Profiler (`benchmark_efficiency.py`):** Controlled GPU warmup + median step latency, total wall-clock time, and `torch.cuda.max_memory_allocated()` for ARL vs. Dual-tower CLIP-LoRA across $K \in \{10, 100, 397, 1000\}$.
