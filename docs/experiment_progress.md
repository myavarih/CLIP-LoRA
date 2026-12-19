# ARL Extension Experiment Progress Tracker

> **Last updated:** 2026-12-18  
> **Execution plan:** [kaggle_extension_runs_guide.md](file:///home/emmwhy/Projects/CV_Lab/CLIP-LoRA/docs/kaggle_extension_runs_guide.md)  
> **Local results root:** `experiments_output/` (JSON-only downloads)

---

## 1. Compute Fleet & Quota Status

- **Primary GPU:** IUST University JupyterLab (`https://colab.iust.ac.ir/user/m_yavari84`) — `NVIDIA A100-SXM4-80GB MIG 1g.10gb` (9.7 GB VRAM, PyTorch `2.5.1+cu124`, `numpy 1.26.4`, 90.0 GB disk quota). Server respawned on 2026-12-16 (`kernels=0`, all Wave 4/5 workers completed cleanly).
- **Kaggle (`emmwhy` only):** Weekly GPU quota resets **2026-12-19 00:00:00 UTC**. `v65` **COMPLETE** (`clean_lit_duallora_imagenet` `15/15` DONE!).

| Compute Node | Status & Assignment | Quota / Remaining |
| :--- | :--- | :---: |
| **IUST A100 MIG (Dev 2)** | **RUNNING (`busy` `9e44f210`, PID `706365`, 60s heartbeat):** `w8_llm_flowers_pets_dev2.sh` — `oxford_flowers` **7/7 DONE**; `oxford_pets` finishing `arl_llm_*` & `coop_then_arl_kg10_oxford_pets` | Shared IUST pool |
| **IUST A100 MIG (Dev 6)** | **RUNNING (`busy` `fe72da53`, PID `1109329`, 60s heartbeat):** `w9_clip_ast_dev6.sh` (`efficiency_benchmark_ws7.json` DONE → `clip_ast_{fgvc,dtd,eurosat}` + `b2n_clip_ast_{fgvc,dtd,eurosat}`) | Shared IUST pool |
| **IUST A100 MIG (Dev 4)** | **RUNNING (`busy` `5cda1469`, PID `1201247`, 60s heartbeat):** `w10_cars_food_dev4.sh` (`b2n_{arl_kg0,arl_kg10,duallora}_{stanford_cars,food101}` → `coop_then_arl_kg10_food101` → `clip_ast_food101` + `b2n_clip_ast_food101`) | Shared IUST pool |
| **IUST A100 MIG (Dev 1)** | **STOPPED** (`30cbd6e1` deleted — `biomedclip` failed because `huggingface.co` is unreachable on IUST and `transformers` requires `PyTorch >= 2.6`) | Freed |
| **Kaggle `emmwhy`** | **COMPLETE (`v65`):** `clean_lit_duallora_imagenet` (`shot 16`, `seeds 32, 33`) finished & synced (**Phase 1B 11/11 100% DONE!**) | `20608.4s` used (resets `2026-12-19 00:00 UTC`) |

---

## 2. Part I Progress (Current `my_impl/`)

### Phase 1A: Missing Legacy Runs
- [x] `ablation_lora_crop05_eurosat` — **DONE (15/15)** (`emmwhy1` v56)
- [x] `run6_template_feat_lora_kg10_crop05_imagenet` 32-shot seeds `32, 33` — **DONE (18/18 total)** (`emmwhy1` v67)

### Phase 1B: Matched Dual-Tower CLIP-LoRA & Clean Literature Augmentation (All 11 Datasets)
*(Each cell requires 15 runs: shots `{1, 2, 4, 8, 16}` × seeds `{31, 32, 33}`)*

| Dataset | `clean_lit_arl_kg10` | `clean_lit_duallora` | `matched_duallora_crop05` |
| :--- | :--- | :--- | :--- |
| **FGVC-Aircraft** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **DTD** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **EuroSAT** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **Oxford Flowers** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **Food-101** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **Oxford Pets** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **Caltech-101** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **Stanford Cars** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **UCF-101** | **DONE (15/15)** | **DONE (15/15)** | **DONE (15/15)** |
| **SUN397** | **DONE (15/15)** | **DONE (15/15 subdirs)** *(5 rows in `all_shots_summary.json` from `emmwhy` v60; 15 `run_summary.json` present)* | **DONE (15/15)** |
| **ImageNet-1k** | **DONE (15/15)** | **DONE (15/15)** (`emmwhy` v65) | **DONE (15/15)** |

- **Totals:** `clean_lit_arl_kg10`: **11/11 DONE** | `matched_duallora_crop05`: **11/11 DONE** | `clean_lit_duallora`: **11/11 DONE** *(Phase 1B 100% COMPLETE!)*

### Phase 1C: $\lambda_{\text{kg}}$ Sensitivity Sweep (`food101`, `oxford_pets`)
- **Oxford-Pets** — **5/5 DONE**:
  - `kg0`: **DONE (15/15)** | `kg2`: **DONE (15/15)** | `kg5`: **DONE (15/15)** | `kg10`: **DONE (15/15 in Run 6)** *(also 14/15 in `ablation_run6_crop05_kg10_oxford_pets`)* | `kg15`: **DONE (15/15)**
- **Food-101** — **5/5 DONE** *(85 JSONs downloaded & merged from `emmwhy3` v32; all 15 runs present per `kg`)*:
  - `kg0`: **DONE (15/15)** | `kg2`: **DONE (15/15)** | `kg5`: **DONE (15/15)** | `kg10`: **DONE (15/15 in Run 6)** | `kg15`: **DONE (15/15)**

### Phase 1D: Matched Dual-Tower CLIP-LoRA on Medical Datasets (OpenAI CLIP)
- [x] `matched_duallora_crop05_ham10000` (shots 1..32, seeds 31–33) — **DONE (18/18)** (`emmwhy3` v33)
- [x] `matched_duallora_crop05_bloodmnist` (shots 1..32, seeds 31–33) — **DONE (18/18)** *(Phase 1D 100% COMPLETE!)*
- [x] `matched_duallora_crop05_pathmnist` (shots 1..32, seeds 31–33) — **DONE (18/18)** *(IUST Dev 1)*

---

## 3. Part II Progress (Extension Experiments)

- **Phase 2.1 (Residual-Only Factorial Row)**:
  - [x] `ablation_res_only_kg10_{eurosat,oxford_flowers,food101}` (3/6) — **DONE (15/15 each)** (`emmwhy2` v73)
  - [x] `ablation_res_only_kg10_oxford_pets` (1/6) — **DONE (15/15)** (`emmwhy3` v33)
  - [x] `ablation_res_only_kg10_dtd` (5/6) — **DONE (15/15)** *(IUST Dev 2)*
  - [x] `ablation_res_only_kg10_fgvc` (6/6) — **DONE (15/15)** *(Phase 2.1 6/6 100% COMPLETE!)*
- **Phase 2.2 (Measured GPU Latency & Peak VRAM Benchmark)**:
  - [x] `efficiency_benchmark.json` — **DONE** (`emmwhy` v60, `K={10,100,397}`: ARL is 1.04x/1.68x/3.55x faster and saves 0.17/1.93/7.69 GB VRAM; `emmwhy` v59 showed Dual-LoRA OOMs on 15GB T4 at `K=1000` in fp32-master-weight training)
- **Phase 3 (LLM Multi-Prompt Closest-Anchor + Two-Stage CoOp $\rightarrow$ ARL)**:
  - [x] Offline `Qwen2.5-32B-Instruct` ADK 5-facet prompts generated & synced (`my_impl/llm_prompts/`): `bloodmnist`, `pathmnist`, `ham10000`, `eurosat`, `dtd`, `oxford_pets`, `fgvc`, `oxford_flowers` (8 datasets)
  - [~] Phase 3.1 *(pruned scope)*: `arl_llm_{mean,min,softmin}_kg{0,10}_{fgvc,dtd,eurosat,food101}` (**18/24 DONE:** `dtd` 6/6, `fgvc` 6/6, `eurosat` **6/6**; plus **`oxford_flowers` 6/6 DONE** and **`oxford_pets` 3/6 DONE, `min_kg0` 13/15 running on Dev 2**; `food101` remaining)
  - [~] Phase 3.2: `coop_then_arl_kg10_{fgvc,dtd,eurosat,food101}` (**3/4 DONE:** `dtd` **15/15**, `fgvc` **15/15**, `eurosat` **15/15**; plus **`oxford_flowers` 15/15 DONE**, `oxford_pets` queued on Dev 2; **`food101` queued on Dev 4**)
- **Phase 4 (Base-to-Novel & Catastrophic Forgetting)**:
  - [~] Phase 4.1: `b2n_{duallora,arl_kg0,arl_kg10,arl_llm_softmin_kg10}_<dataset>` across 11 datasets — **6/11 datasets DONE** (`oxford_flowers`, `oxford_pets`, `dtd`, `fgvc`, `eurosat`, `caltech101`); **`stanford_cars` & `food101` running on IUST Dev 4**; 3 datasets remaining (`ucf101, sun397, imagenet`)
  - [ ] Phase 4.2: `cross_dataset_forgetting_imagenet.json` (0/1)
- **Phase 5 (Multi-Backbone: SigLIP & BiomedCLIP)**:
  - [ ] Phase 5.1 *(pruned scope)*: `siglip_{duallora,arl_llm_kg10}` across 6 key datasets (`fgvc, dtd, eurosat, oxford_flowers, food101, oxford_pets`) (0/12; pruned from 11 DS to save 150 runs)
  - [ ] Phase 5.2: `biomedclip_{duallora,arl_llm_kg0,arl_llm_kg10}_{ham10000,bloodmnist,pathmnist}` (0/9; `duallora_{bloodmnist,pathmnist}` queued on IUST Dev 1)
  - [ ] Phase 5.3: 2 new clinical modalities (`OrganAMNIST` CT + `OCTMNIST` Retinal OCT) × 5 methods (0/10)
- **Phase 6 / WS7 (IVC Review — CLIP-AST CVPR 2025)**:
  - [~] Matched 4-dataset few-shot (`fgvc, dtd, eurosat, food101`) + 4-dataset Base-to-Novel + `benchmark_efficiency.py` latency/VRAM comparison (**`efficiency_benchmark_ws7.json` DONE; `fgvc, dtd, eurosat` running on IUST Dev 6; `food101` queued on Dev 4**)

---

## 4. Next Wave Queue (Wave 5)

1. **`emmwhy` (ImageNet)**:
   - `clean_lit_duallora_imagenet` Chunk 2: `shots 1 2 4 8` `seed 33` + `shots 16` `seed 31` (~7.5h).
2. **`emmwhy1` (ImageNet)**:
   - Finish `matched_duallora_crop05_imagenet` `shots 16` `seed 33` (~3.9h) + `clean_lit_duallora_imagenet` `shots 16` `seed 32` (~3.9h).
3. **`emmwhy2` (Medical + Phase 3)**:
   - Finish `matched_duallora_crop05_pathmnist` `seed 33` (~3.5h).
4. **All Accounts (Phase 3)**:
   - Generate `my_impl/llm_prompts/` via `generate_llm_prompts.py`, update `<acc>/my-code`, and dispatch Phase 3.1/3.2 (plus remaining `clean_lit_duallora_imagenet` `shots 16` `seed 33`).
