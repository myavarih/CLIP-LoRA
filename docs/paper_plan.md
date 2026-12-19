# Paper Plan: Run 6 → arXiv paper

> [!IMPORTANT]
> **Locked decisions (user, 2026-11-02)** — these override anything below:
> - Method name: placeholder **ARL** (Anchored Residual LoRA); keep it a single `\newcommand{\method}{ARL}` macro so it can be renamed later. Authors: placeholders.
> - **Scope: 11 public benchmarks only.** No medical (HAM10000/Blood/PathMNIST) and no agricultural datasets anywhere (drop §5.5 and those appendix items).
> - **No new runs.** Skip G1, G2, G4, G5. Do G3 (params/time from JSON, no training). Component ablation = existing rows only (Plain LoRA crop0.5, λ=0, crop0.08), worded as a partial ablation; G1 listed as limitation/future work. No domain-generalization claim.
> - ImageNet 32-shot is single-seed → mark with † (or keep 32-shot in appendix only).
> - Length: ~8–9 pages + appendix, no venue constraint.

## ✅ Verified configuration (checked against code + run commands, 2026-11-02)

Sources: `my_impl/run_utils.py` defaults, `my_impl/main.py`, `kaggle_ablation_suite_guide.md` run cells, `original_implementation/`. **The writer must use this table, not `main7.tex` §1.1, wherever they disagree.**

| Item | Actual value | `main7.tex` says | Action |
|---|---|---|---|
| Training budget | `total_iters = 250 × shots`, batch 32 (no `--n_iters` passed → default 250). **Identical to original CLIP-LoRA** (`original_implementation`: 250 × shots) | "100 epochs" | ❌ Fix: write "250·N iterations (N = shots), batch 32, same budget as CLIP-LoRA". Never say "epochs". |
| LoRA targets | `--params` not passed → default **q, k, v**, dropout 0.25, all 12 blocks, vision only | "W_q, W_v" | ❌ Fix: Q/K/V. |
| Trainable text side | Δf ∈ R^{K×512}, zero-init, wd 1e-2, lr 2e-4; LoRA lr 2e-4; cosine → 1e-6 (AdamW) | matches | ✅ |
| Train augmentation | `RandomCropSquarePad` scale (0.5,1) + HFlip + VFlip (off for Aircraft/Cars) + **ColorJitter 0.1** + **Gaussian noise σ=0.015 (p=.5)** + **salt-and-pepper 0.5% (p=.5)**; no affine shift in crop mode | only crop + vflip | ❌ Disclose full pipeline in Setup + appendix table. |
| Few-shot sampling (public DS) | seed-dependent `random.sample` per class → different images per seed (31/32/33) | — | ✅ State σ reflects data-subset + optimization variance. |
| Model selection | last iterate, `VALIDATION=False`, no test-time selection | — | ✅ State "no validation/early stopping; final checkpoint". |
| λ_kg = 10 | selected from test acc on 4 DS (FGVC, DTD, EuroSAT, Flowers), fixed for all 11 | — | Disclose (see §2 note). |

> [!WARNING]
> **Confound in ablation Part A (writer must re-word, not copy `main7.tex`).** `ablation_lora_crop05_*` ran with `--encoder vision`, whereas literature CLIP-LoRA (crop 0.08) adapts **both** towers. So "Plain LoRA + crop 0.5 drops FGVC 54.7 → 48.44" mixes two changes (crop **and** removing text LoRA). Do **not** claim "crop 0.5 alone degrades LoRA." Correct, defensible reading:
> - The **clean augmentation control** is *Ours @ crop 0.08 vs literature CLIP-LoRA @ crop 0.08* → still better (FGVC 55.70 vs 54.7, DTD 73.84 vs 72.0, EuroSAT 79.41 vs 72.3 @1-shot, Flowers 84.72 vs 83.2). This is the headline "not an augmentation artifact" result.
> - **Bonus:** `ablation_lora_crop05` is in fact a clean **"vision-LoRA only, frozen zero-shot text classifier"** component row (same crop, same encoder setting as ours). Together with λ=0 and full model it forms a 3-row component ablation on FGVC/DTD/Flowers: *vision-LoRA only → + residual (λ=0) → + anchor (λ=10)*. EuroSAT lacks the vision-LoRA-only row (mark "–"). Only the "residual-only, no LoRA" row is missing → limitation.
> - Note: other aug extras (jitter/noise) are on in **all** our runs incl. ablations, so internal comparisons are controlled; vs literature they're an additional difference covered by the crop-0.08 control only partially → state it in limitations.

**`docs/research_audit.md` check:** items 3.1, 3.2, 3.5 concern agricultural datasets only → out of scope. Relevant carry-overs: 3.3 (iteration budget — resolved: identical to CLIP-LoRA, so fair), 3.4 (augmentation disclosure — handled above), and the action matrix lines "evaluation strictly inductive, no test gradients/TTA" and "hyperparameters fixed a priori (r, α, lr from CLIP-LoRA)" → put both sentences in Setup.

> Audience for this doc: the **writing agent**. Everything here is grounded in `docs/main7.tex`, `.agents/notes.md`, `docs/run6_ablation_study.md`, `my_impl/` and `experiments_output/`.

## 0. Positioning (most important decision)

**What the method actually is** (verified in code, `my_impl/train_coop.py` + `prompt_learner.py::FeatureResidualPromptLearner`):
- Vision-only LoRA (r=2, α=1, Q/K/V, dropout 0.25, all 12 blocks, ViT-B/16). Text tower **frozen, never backpropagated**.
- Text classifier = frozen hand-crafted template embeddings f_k⁽⁰⁾ + per-class learnable residual Δf_k ∈ R^{K×512} (zero-init, wd 1e-2), L2-normalized.
- KgCoOp-style anchor: λ_kg · mean_k(1 − cos(w_k, f_k⁽⁰⁾)), λ_kg = 10.
- Same lr (2e-4) for both groups, cosine → 1e-6; 250 × shots iters, batch 32 (identical to CLIP-LoRA); last checkpoint (no test-set selection ✅).

> [!WARNING]
> **Novelty risk.** Feature-space class residuals = **TaskRes** (Yu et al., CVPR'23); cosine anchor to hand-crafted embeddings = **KgCoOp** (Yao et al., CVPR'23); vision LoRA = **CLIP-LoRA**. A reviewer will say "combination of three known parts." Do **not** claim new components. Frame the contribution as an **asymmetric / decoupled adaptation principle**:
> 1. *Adapt the encoder where the domain gap lives (vision), keep the text side as a cheap anchored classifier.* No text-encoder backprop → cheaper than CLIP-LoRA (which adapts both towers).
> 2. *The anchor is what makes an unconstrained text residual safe* — it fixes CLIP-LoRA's documented failure modes (Food-101 degradation, Pets stagnation).
> 3. One hyperparameter set across all 11 datasets, same training budget as CLIP-LoRA.

**Working title options** (user to pick a method name; placeholder `ARL` = Anchored Residual LoRA):
- "Anchored Residual LoRA: Decoupled Vision–Text Adaptation for Few-Shot CLIP"
- "Adapt the Eye, Anchor the Word: Asymmetric Low-Rank Adaptation of CLIP"

Never use "Run 6" in the paper.

## 1. Evidence inventory (what exists)

| Claim | Evidence | Source |
|---|---|---|
| SOTA vs CLIP-LoRA, all shots, 11-DS mean (+0.79/+0.83/+1.69/+1.18/+1.03 pp) | 3 seeds (31–33), 1–16 shots, 11 datasets | `main7.tex` Tab. 1, `experiments_output/run6_*_kg10_crop05_*/all_shots_summary.json` |
| Not an augmentation artifact | Ours+crop0.08 vs lit. CLIP-LoRA (4 DS) — clean control; vision-LoRA-only+crop0.5 (3 DS) = component row, NOT an aug control | `ablation_lora_crop05_*`, `ablation_run6_crop008_kg10_*` |
| Anchor matters / λ landscape smooth | λ ∈ {0,2,5,10,15} × 4 DS × 3 seeds | `ablation_run6_crop05_kg*` |
| 32-shot scaling | 11 DS (ImageNet 32-shot seed 31 only) | same |
| Efficiency | `training_time_seconds` per run in JSON | same |
| Figures | `docs/figures/fig_public_11_grid.png`, `fig_ablation_decoupling.png`, `fig_ablation_lambda_sensitivity.png`, `fig_macro_gains_bar.png`, `fig_32shot_scaling.png` | `docs/figures/` |

**Verdict:** enough for a solid arXiv paper. Main weaknesses are (a) novelty framing (handled in §0) and (b) a missing clean component ablation (below).

## 2. Gaps — ranked (user said runs are enough; these are *optional* upgrades)

| # | Experiment | Cost | Why reviewers care | If skipped |
|---|---|---|---|---|
| G1 | **Component ablation**: (i) vision-LoRA only, no residual; (ii) residual+anchor only, no LoRA (= TaskRes+KgCoOp); on the same 4 ablation DS, shots {1,4,16} | Low (≈24 short runs) | Proves each part is necessary; the "combination" critique is answered by numbers | Use existing rows: Plain LoRA crop0.5 (both towers) + λ=0 row. Writer must word it carefully as a partial ablation. Also missing: Plain LoRA crop0.5 EuroSAT. |
| G2 | **Domain generalization**: evaluate existing ImageNet 16-shot checkpoints on ImageNet-V2/-Sketch/-A/-R | Eval-only, no training | KgCoOp's whole thesis is generalization; anchor should help here. Cheap, high value | Drop the generalization claim entirely. |
| G3 | Params/time table: ours vs CLIP-LoRA (both towers, q/k/v) | Free (count + JSON) | Supports the efficiency argument | — do it, no runs needed |
| G4 | Finish ImageNet 32-shot seeds 32/33 | 2 runs | Table consistency | Mark 32-shot ImageNet as single seed (†). |
| G5 | CLIP-LoRA reproduced under our seeds/pipeline (`original_implementation/`) | Medium | Literature numbers use different splits/seeds | State explicitly that baselines are copied from Zanella & Ben Ayed Tab. 3, same protocol. |

> [!IMPORTANT]
> λ_kg = 10 was picked from test accuracy on 4 datasets. Writer must state: "selected on 4 of 11 datasets and fixed for all others; Fig. X shows the landscape is flat across 5–15." Don't hide it.

## 3. Paper structure (arXiv template, `docs/arxiv_template/template.tex`, ~8–9 pages + appendix)

1. **Abstract** (~180 words): problem (few-shot CLIP; LoRA strong but unregularized → degrades on Food/Pets), idea (asymmetric: LoRA vision + anchored text residuals, no text backprop), results (11-DS mean +0.8–1.7 pp over CLIP-LoRA at every shot, +7.1 pp EuroSAT 1-shot, +4.4 pp Aircraft 16-shot), one config for all.
2. **Introduction**: PEFT landscape (prompt / adapter / LoRA) → CLIP-LoRA's observation of degradation without regularization → our hypothesis: the domain gap is mostly visual; the text side only needs bounded correction. 3 bullet contributions. Teaser = `fig_macro_gains_bar.png` or 11-DS mean curve.
3. **Related work**: prompt learning (CoOp, CoCoOp, MaPLe, PromptSRC, PLOT++), knowledge-guided regularization (KgCoOp, ProGrad), adapters (CLIP-Adapter, Tip-Adapter, TaskRes), LoRA/PEFT (LoRA, CLIP-LoRA). Explicitly position vs TaskRes and KgCoOp.
4. **Method**: 4.1 Preliminaries (CLIP zero-shot). 4.2 Vision LoRA. 4.3 Anchored feature-space residual classifier (equations from `main7.tex` §1.1; Δ zero-init → starts exactly at zero-shot). 4.4 Objective L = CE + λ L_kg; interpretation: anchor = trust region / prior on classifier geometry around the language prior. 4.5 Cost: text features precomputed once; trainable params = LoRA + K·512. Add a TikZ or simple block diagram (new figure, writer creates).
5. **Experiments**: setup (11 DS, CoOp splits, 1–16 shots, seeds, ViT-B/16, hparams, augmentation: crop (0.5,1) + vflip policy). 5.1 Main table (reuse `main7.tex` Tab. 1, add ±σ in appendix). 5.2 Curves (`fig_public_11_grid.png`). 5.3 Ablations: (a) component ablation from existing rows (vision-LoRA only → +residual λ=0 → +anchor λ=10; FGVC/DTD/Flowers, EuroSAT partial); (b) augmentation control (ours @ crop 0.08 vs CLIP-LoRA @ crop 0.08); (c) λ sensitivity. Regenerate `fig_ablation_decoupling.png` caption/labels accordingly (don't label crop0.5 row as 'Plain LoRA'). 5.4 Efficiency (G3: trainable params ours vs CLIP-LoRA both-tower q/k/v; mean train time from JSON; no text-encoder backprop).
6. **Limitations and Future Work** (own section, ~0.75 page, before Conclusion). Content fully specified in **§5 of this plan**. Write each item as *what's missing → why it matters → concrete protocol*, not as apologies. Also note: ImageNet/SUN/UCF slightly below CLIP-LoRA at low shots (text-side LoRA may help large label spaces).
7. **Conclusion**.
8. **Appendix**: per-dataset ±σ tables (compute σ from JSON), 32-shot table (ImageNet †single seed), full ablation tables, hyperparameter + augmentation table, vflip policy.

## 4. Writer instructions

- Start from `docs/arxiv_template/template.tex`; build a real `references.bib` (it has 3 entries). Required cites: CLIP, CoOp, CoCoOp, KgCoOp, ProGrad, MaPLe, PromptSRC, PLOT++, CLIP-Adapter, Tip-Adapter, TaskRes, LoRA, CLIP-LoRA (arXiv:2405.18541), BiomedCoOp, MedMNIST, HAM10000.
- Copy numbers **only** from `main7.tex` tables / JSON summaries; recompute any new means from JSON.
- Config facts are already verified — use the **Verified configuration** table above; don't re-derive from `main7.tex`.
- Setup must state: full aug pipeline, 250·N iters, final checkpoint, no validation/TTA, r/α/lr inherited from CLIP-LoRA, λ_kg chosen on 4 DS.
- Tone: technical, no hype words ("conclusively", "resolves", "SOTA" everywhere). Use "improves over" and report σ.
- Compile with `pdflatex + bibtex`; check overfull tables (`\resizebox` main table, `table*`).

## 5. Limitations & Future Work section — required content (FINAL)

Group into 4 short paragraphs (bold run-in headings). Every item must name a concrete protocol so it reads as a research agenda.

**(a) Completing the ablation**
1. *Residual-only (no LoRA)* row (= TaskRes + KgCoOp anchor) on FGVC/DTD/EuroSAT/Flowers → isolates the vision-LoRA contribution; plus the missing vision-LoRA-only EuroSAT row.
2. *Both-tower LoRA vs vision-only under identical crop/aug* → separates "where to adapt" from augmentation (the confound in Part A).
3. *Augmentation extras* (ColorJitter, Gaussian/S&P noise) on/off → their share of the gain vs literature.
4. *Faithful CLIP-LoRA reproduction* with our seeds/splits/pipeline (`original_implementation/`) instead of copied numbers.

**(b) Generalization and forgetting** (the strongest future-work story — the anchor is *designed* to limit forgetting, but it is not measured yet)
1. *Forgetting analysis*: after few-shot adaptation on dataset A, evaluate the adapted image encoder with frozen zero-shot templates on the other 10 datasets; report Δ vs zero-shot CLIP (forgetting), comparing CLIP-LoRA (both towers), ours λ=0, ours λ=10. Hypothesis: text untouched + anchored prototypes → less forgetting.
2. *Prototype drift diagnostic*: mean cos(w_k, f_k⁽⁰⁾) and ‖Δf_k‖ vs shots and λ — computable from existing checkpoints, links the anchor to the Food/Pets fix.
3. *Domain generalization*: ImageNet 16-shot checkpoints → ImageNet-V2/-Sketch/-A/-R (eval-only).
4. *Base-to-novel*: per-class Δf cannot transfer to unseen classes; protocol = base classes use f⁽⁰⁾+Δf, novel use f⁽⁰⁾ with the adapted vision encoder; report base/novel/HM vs KgCoOp/CoOp/CLIP-LoRA. Possible extension: a shared (class-agnostic) residual or a text-conditioned residual generator.

**(c) Protocol / rigor**
1. λ_kg selected on test accuracy of 4 datasets → future: select on a held-out few-shot validation split or use a shot-adaptive λ (e.g. λ ∝ 1/N).
2. Single backbone (ViT-B/16) → ViT-B/32, ViT-L/14.
3. ImageNet 32-shot is single-seed.
4. Baselines limited to CLIP-LoRA Tab. 3 methods → add newer ones (PromptSRC, CLAP, LP++, 2SFS, etc.) where numbers exist on the same protocol.

**(d) Cost and scope**
1. Report wall-clock/GPU memory vs CLIP-LoRA measured on the same hardware (we only have our own times).
2. Beyond natural-image benchmarks (specialized domains, e.g. medical/remote sensing at larger scale) — mention briefly as future work only; **no medical numbers in the paper**.

> [!NOTE]
> In the Introduction contributions and Conclusion, add one sentence pointing to this agenda ("we outline a forgetting and generalization protocol for anchored asymmetric adaptation in §6").

## 6. Hand-off checklist for the writing agent
1. Read this whole plan; the **Locked decisions** box and **Verified configuration** table override everything else (incl. `main7.tex` text).
2. Write into a new folder `paper/` (copy `docs/arxiv_template/*`, reuse figures from `docs/figures/`).
3. Build `references.bib` (§4 list), use `\method` macro.
4. Recompute ±σ and mean train times from `experiments_output/*/all_shots_summary.json`.
5. Fix figure labels for Part A per the confound warning.
6. Compile (`pdflatex → bibtex → pdflatex ×2`), zero undefined refs, no overfull tables.
7. Append a line to `explanations.md` per workspace rule.
