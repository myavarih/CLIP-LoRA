# Deep Review Report

**Paper**: `/home/emmwhy/Projects/CV_Lab/CLIP-LoRA/paper/main.tex` | **Language**: EN | **Mode**: deep-review
**Generated**: 2026-11-10 17:38
**Artifacts**: `/home/emmwhy/Projects/CV_Lab/CLIP-LoRA/review_results/anchored-residual-lora-asymmetric-vision-language-adaptation-for-few-shot-image-classification`

## Overall Assessment

Deep review found 1 major, 1 moderate, 0 minor issues. The highest-priority concerns are: Abstract and conclusion claims need explicit evidence traceability; Comparison protocol should make fairness assumptions explicit.

- **Major**: 1
- **Moderate**: 1
- **Minor**: 0

## Academic Pre-Review Committee

### Editor (Desk Reject Screen)

## Editor Pre-Screen (1-10)

Score: 7.5/10
Verdict: Pass to Review

### Desk-Reject Triggers (if any)
- Abstract and conclusion claims need explicit evidence traceability

### Top 3 Reasons (no hedging)
1. Abstract and conclusion claims need explicit evidence traceability

### Fast Fixes (within 1-2 days)
- Clarify abstract to address abstract and conclusion claims need explicit evidence traceability.

### Reviewer 1 (Theory Contribution)

## Theory Contribution Review

### 3 Fatal Theory Holes
1. (abstract) Abstract and conclusion claims need explicit evidence traceability — At least one headline claim was detected. Deep review should check whether experiments and conclusion language trace back to the same bounded evidence base.

### Concrete Moves
- Tighten the paper's theoretical positioning in abstract to resolve abstract and conclusion claims need explicit evidence traceability.

### Reviewer 3 (Literature Dialogue)

## Literature Dialogue Review

### Closest Prior Work Risks
- No literature-grounding risk was surfaced by the fallback pass.

### Gap Claim Risks
- No selective-citation concern was surfaced.

### Fast Fixes
- Add one sentence identifying the closest prior work and the exact novelty delta.

### Reviewer 2 (Methodology & Transparency)

## Methodology Transparency Review (SRQR-aware)

### MUST-FIX (submission blockers)
- No methodology blocker was surfaced by the fallback pass.

### SHOULD-FIX (quality improvements)
- (results) Comparison protocol should make fairness assumptions explicit — Comparative evaluation language was detected. Deep review should verify that baseline tuning, data splits, and reporting conventions are described symmetrically.

### SRQR Checklist Deltas
- Sampling rationale: clarify how the evidence base supports the paper's strongest claims.
- Data collection details (time/place/duration): add context when results depend on specific settings.
- Coding process (stages, coders, disagreement resolution): specify if qualitative or hybrid analysis is used.
- Saturation: state whether the evidence scope is exhaustive or bounded.
- Triangulation: explain whether multiple evidence sources were reconciled.
- Reflexivity: acknowledge researcher choices that shape interpretation.

### Reviewer 4 (Logic Chain)

## Logic Chain Review

### Breakpoints
- (abstract) Abstract and conclusion claims need explicit evidence traceability — At least one headline claim was detected. Deep review should check whether experiments and conclusion language trace back to the same bounded evidence base.

### Structural Fix Moves
- Add one explicit bridge sentence in abstract so the argument chain closes cleanly.

### Committee Consensus

## Committee Consensus

Overall Score: 6.8/10
Editor Verdict: Pass to Review

### Score Formula
- base 9.0
- minus 1.5 * major (1)
- minus 0.7 * moderate (1)
- minus 0.2 * minor (0)
- floor 1.0
- desk reject cap 4.0

### Top 3 Issues To Fix First
1. Abstract and conclusion claims need explicit evidence traceability
2. Comparison protocol should make fairness assumptions explicit

## Paper Summary

# Paper Summary: Anchored Residual LoRA: Asymmetric Vision--Language Adaptation for Few-Shot Image Classification

## Research Question
- Parameter-efficient fine-tuning (PEFT) of vision--language models (VLMs) under few-shot data regimes requires adapting visual representations while preserving generalizable multimodal semantics

## Core Thesis
- To address these bottlenecks, we propose an asymmetric adaptation framework, Anchored Residual LoRA (), grounded in the principle that few-shot domain shifts are predominantly visual whereas the textual branch requires only bounded feature-space calibration. applies rank- updates exclusively to the query, key, and value projections of the vision transformer while keeping the text transformer entirely frozen and excluded from the backward pass.

## Headline Claims
- To address these bottlenecks, we propose an asymmetric adaptation framework, Anchored Residual LoRA (), grounded in the principle that few-shot domain shifts are predominantly visual whereas the textual branch requires only bounded feature-space calibration. applies rank- updates exclusively to the query, key, and value projections of the vision transformer while keeping the text transformer entirely frozen and excluded from the backward pass.

## Section Map
- abstract (60-62): 265 words

## Closure Targets
- No closure target was extracted automatically.

## Major Issues

### M1: Abstract and conclusion claims need explicit evidence traceability
- **Type**: claim_accuracy
- **Source**: [LLM] via `claims_vs_evidence`
- **Confidence**: low
- **Section**: abstract
- **Related Sections**: abstract, results, conclusion
- **Root Cause Key**: `abstract-and-conclusion-claims-need-explicit-evidence-traceability`
- **Quote Verified**: no
- **Quote**: —
- **Explanation**: At least one headline claim was detected. Deep review should check whether experiments and conclusion language trace back to the same bounded evidence base.

## Moderate Issues

### M1: Comparison protocol should make fairness assumptions explicit
- **Type**: methodology
- **Source**: [LLM] via `evaluation_fairness_and_reproducibility`
- **Confidence**: low
- **Section**: results
- **Related Sections**: results
- **Root Cause Key**: `comparison-protocol-should-make-fairness-assumptions-explicit`
- **Quote Verified**: no
- **Quote**: —
- **Explanation**: Comparative evaluation language was detected. Deep review should verify that baseline tuning, data splits, and reporting conventions are described symmetrically.

## Phase 0 Automated Findings

### [Script] BIB

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | Check: /home/emmwhy/Projects/CV_Lab/CLIP-LoRA/paper/references.bib |
| --- | Minor | WARNING |
| --- | Minor | entries: 33 |
| --- | Minor | entries: 33 |
| --- | Minor | @radford2021learning: [IEEE] 12 authors listed; style uses et al. after 6. Ensure bibliography style handles truncation. |
| --- | Minor | @radford2021learning: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @chen2023plot: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @gao2024clip: [IEEE] 8 authors listed; style uses et al. after 6. Ensure bibliography style handles truncation. |
| --- | Minor | @zhang2022tip: [IEEE] 8 authors listed; style uses et al. after 6. Ensure bibliography style handles truncation. |
| --- | Minor | @hu2022lora: [IEEE] 8 authors listed; style uses et al. after 6. Ensure bibliography style handles truncation. |
| --- | Minor | @hu2022lora: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @silva2024closer: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @koleilat2026clip: [IEEE] Missing recommended field 'volume' for article |
| --- | Minor | @koleilat2026clip: [IEEE] Missing recommended field 'pages' for article |
| --- | Minor | @koleilat2026clip: [IEEE] DOI recommended for article entries. |
| --- | Minor | @mrabah2025sparsity: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @deng2026efficiently: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @farina2025rethinking: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @lee2025auxiliary: [IEEE] Missing recommended field 'volume' for article |
| --- | Minor | @lee2025auxiliary: [IEEE] Missing recommended field 'pages' for article |
| --- | Minor | @lee2025auxiliary: [IEEE] DOI recommended for article entries. |
| --- | Minor | @pratt2023does: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | @bendou2025proker: [IEEE] DOI recommended for inproceedings entries. |
| --- | Minor | 13 entries missing DOI/URL (Use --online-check to export list) |
| --- | Minor | AI-generated citations have ~40% error rate. Verify entries without DOI/URL using Semantic Scholar API or CrossRef. See references/citations/verification.md for verification workflow. |

### [Script] CITATIONS

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | No citation stacking issues found. |

### [Script] DEAI

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | Use --analyze for full analysis |

### [Script] EXPERIMENT

| Line | Severity | Issue |
|------|----------|-------|
| --- | Major | (sec_experiments.tex:161) : Performance claim is not tied to a concrete metric or numeric result. |
| --- | Major | (sec_experiments.tex:162) : Performance claim lacks an explicit baseline or comparator. |
| --- | Minor | (sec_conclusion.tex:1) : Conclusion lacks implications or broader impact statement. |
| --- | Minor | (sec_conclusion.tex:1) : Conclusion lacks explicit summary of core findings. |

### [Script] FIGURES

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | figures in /home/emmwhy/Projects/CV_Lab/CLIP-LoRA/paper/main.tex... |
| --- | Minor | 5 figures. |
| --- | Minor | sec_intro.tex:14: figures/fig_macro_gains_bar.pdf |
| --- | Minor | sec_experiments.tex:109: figures/fig_public_11_grid.pdf |
| --- | Minor | sec_experiments.tex:156: figures/fig_competitor_comparison.pdf |
| --- | Minor | sec_experiments.tex:237: figures/fig_ablation_decoupling.pdf |
| --- | Minor | sec_experiments.tex:288: figures/fig_ablation_lambda_sensitivity.pdf |
| --- | Minor | All figures passed check. |

### [Script] FORMAT

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | ============================================================ |
| --- | Minor | Format Check Report |
| --- | Minor | ============================================================ |
| --- | Minor | /home/emmwhy/Projects/CV_Lab/CLIP-LoRA/paper/main.tex |
| --- | Minor | WARNING |
| --- | Minor | Found 85 issues |
| --- | Minor | Found |
| --- | Minor | (5 issues) |
| --- | Minor | 62: You should enclose the previous parenthesis with `{}'. |
| --- | Minor | 64: You should enclose the previous parenthesis with `{}'. |
| --- | Minor | 85: You should enclose the previous parenthesis with `{}'. |
| --- | Minor | 85: You should enclose the previous parenthesis with `{}'. |
| --- | Minor | 100: You should enclose the previous parenthesis with `{}'. |
| --- | Minor | (18 issues) |
| --- | Minor | 34: Wrong length of dash may have been used. |
| --- | Minor | 47: Wrong length of dash may have been used. |
| --- | Minor | 61: Wrong length of dash may have been used. |
| --- | Minor | 61: Wrong length of dash may have been used. |
| --- | Minor | 64: Wrong length of dash may have been used. |
| --- | Minor | ... and 13 more |
| --- | Minor | (2 issues) |
| --- | Minor | 64: You should not use punctuation in front of quotes. |
| --- | Minor | 119: Use ` to begin quotation, not '. |
| --- | Minor | (60 issues) |
| --- | Minor | 34: Intersentence spacing (`\@') should perhaps be used. |
| --- | Minor | 38: Command terminated with space. |
| --- | Minor | 39: Command terminated with space. |
| --- | Minor | 41: Command terminated with space. |
| --- | Minor | 51: Intersentence spacing (`\@') should perhaps be used. |
| --- | Minor | ... and 55 more |
| --- | Minor | ============================================================ |

### [Script] GRAMMAR

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | [Script]: goal=grammar strength=minimal |
| --- | Minor | No rule-based issues detected in selected scope. |

### [Script] LOGIC

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | /METHODOLOGY: No rule-based coherence issues detected. |

### [Script] PRESUBMISSION

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | [A1] Abstract five-element check is incomplete; missing background, conclusion. |
| 60 | Minor | [G2] Long paragraph detected (276 words, 8 sentences); split or add a clearer topic sentence. |

### [Script] SENTENCES

| Line | Severity | Issue |
|------|----------|-------|
| --- | Minor | [Script]: goal=grammar strength=minimal |
| --- | Minor | SENTENCE (sec_intro.tex:4, 37 words, 5 clauses)  [Script] |
| --- | Minor | Despite strong zero-shot generalization on broad natural categories, adapting CLIP to specialized visual domains, such as fine-grained aircraft variants~\citep{maji2013fine}, satellite land-use imagery~\citep{helber2019eurosat}, or surface textures~\citep{cimpoi2014describing}, under strict few-shot constraints remains challenging. |
| --- | Minor | Despite strong zero-shot generalization on broad natural categories. adapting CLIP to specialized visual domains. such as fine-grained aircraft variants~\citep{maji2013fine}. satellite land-use imagery~\citep{helber2019eurosat}. or surface textures~\citep{cimpoi2014describing}. under strict few-shot constraints remains challenging.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_intro.tex:4, 47 words, 11 clauses)  [Script] |
| --- | Minor | Because full fine-tuning of both encoders quickly overfits when only   labeled examples per class are available, prior work has developed parameter-efficient fine-tuning (PEFT) across three main families: prompt learning~\citep{zhou2022learning, zhou2022conditional, khattak2023maple, khattak2023self}, feature-space adapters~\citep{gao2024clip, zhang2022tip, yu2023task}, and low-rank weight adaptation~\citep{hu2022lora, zanella2024low}. |
| --- | Minor | Because full fine-tuning of both encoders quickly overfits when only   labeled examples per class are available. prior work has developed parameter-efficient fine-tuning (PEFT) across three main families: prompt learning~\citep{zhou2022learning. zhou2022conditional. khattak2023maple. khattak2023self}. feature-space adapters~\citep{gao2024clip. zhang2022tip. yu2023task}. and low-rank weight adaptation~\citep{hu2022lora. zanella2024low}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_intro.tex:8, 64 words, 6 clauses)  [Script] |
| --- | Minor | Rather than proposing new architectural primitives, we formulate an \textbf{asymmetric adaptation principle}, \textbf{Anchored Residual LoRA (\method{})}, that combines three established mechanisms into a decoupled vision--language design: (1) low-rank attention adaptation on the vision tower~\citep{zanella2024low}, (2) direct feature-space class residuals on the text side following TaskRes~\citep{yu2023task}, and (3) knowledge-guided cosine anchoring to frozen zero-shot prototypes following KgCoOp~\citep{yao2023visual}. |
| --- | Minor | Rather than proposing new architectural primitives. we formulate an \textbf{asymmetric adaptation principle}. \textbf{Anchored Residual LoRA (\method{})}. that combines three established mechanisms into a decoupled vision--language design: (1) low-rank attention adaptation on the vision tower~\citep{zanella2024low}. (2) direct feature-space class residuals on the text side following TaskRes~\citep{yu2023task}. and (3) knowledge-guided cosine anchoring to frozen zero-shot prototypes following KgCoOp~\citep{yao2023visual}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_intro.tex:8, 29 words, 4 clauses)  [Script] |
| --- | Minor | Our central hypothesis is that \emph{few-shot domain shift in CLIP is predominantly visual, whereas the text branch only requires a bounded, lightweight calibration around the pretrained language prior}. |
| --- | Minor | Our central hypothesis is that \emph{few-shot domain shift in CLIP is predominantly visual. whereas the text branch only requires a bounded. lightweight calibration around the pretrained language prior}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_intro.tex:19, 59 words, 4 clauses)  [Script] |
| --- | Minor | Our contributions can be summarized as follows: \begin{itemize} \item \textbf{Asymmetric Vision--Text Adaptation Principle:} We show that replacing text-encoder LoRA with a precomputed, cosine-anchored feature-space residual classifier (\method{}) removes all text-transformer backward passes while consistently outperforming dual-encoder CLIP-LoRA on the 11-dataset benchmark suite under the exact same iteration budget (  iterations, batch size 32) and a single hyperparameter configuration. |
| --- | Minor | Our contributions can be summarized as follows: \begin{itemize} \item \textbf{Asymmetric Vision--Text Adaptation Principle:} We show that replacing text-encoder LoRA with a precomputed. cosine-anchored feature-space residual classifier (\method{}) removes all text-transformer backward passes while consistently outperforming dual-encoder CLIP-LoRA on the 11-dataset benchmark suite under the exact same iteration budget (  iterations. batch size 32) and a single hyperparameter configuration.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_intro.tex:19, 65 words, 4 clauses)  [Script] |
| --- | Minor | \item \textbf{Mitigating Prototype Drift Without Sacrificing Plasticity:} We demonstrate that anchoring the feature-space residual ( ) resolves the low-shot degradation documented in CLIP-LoRA on Food-101 (+3.38 pp at 4-shot) and Oxford-Pets (+2.07 pp at 4-shot), while simultaneously improving accuracy on visually distant benchmarks such as EuroSAT (+7.05 pp at 1-shot) and FGVC-Aircraft (+4.40 pp at 16-shot), as illustrated in \Cref{fig:teaser_gains}. |
| --- | Minor | \item \textbf{Mitigating Prototype Drift Without Sacrificing Plasticity:} We demonstrate that anchoring the feature-space residual ( ) resolves the low-shot degradation documented in CLIP-LoRA on Food-101 (+3.38 pp at 4-shot) and Oxford-Pets (+2.07 pp at 4-shot). while simultaneously improving accuracy on visually distant benchmarks such as EuroSAT (+7.05 pp at 1-shot) and FGVC-Aircraft (+4.40 pp at 16-shot). as illustrated in \Cref{fig:teaser_gains}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_intro.tex:19, 67 words, 10 clauses)  [Script] |
| --- | Minor | \item \textbf{Controlled Component, Augmentation, and Sensitivity Analysis:} Across four representative datasets (FGVC-Aircraft, Describable Textures Dataset [DTD], EuroSAT, and Oxford Flowers), we evaluate component progression from vision-only LoRA to unregularized and anchored residuals, verify that \method{} outperforms published CLIP-LoRA even under the exact literature cropping range  , map the sensitivity landscape across  , and outline a concrete protocol for evaluating cross-dataset generalization in anchored asymmetric adaptation (\Cref{sec:limitations}). |
| --- | Minor | \item \textbf{Controlled Component. Augmentation. and Sensitivity Analysis:} Across four representative datasets (FGVC-Aircraft. Describable Textures Dataset [DTD]. EuroSAT. and Oxford Flowers). we evaluate component progression from vision-only LoRA to unregularized and anchored residuals. verify that \method{} outperforms published CLIP-LoRA even under the exact literature cropping range. map the sensitivity landscape across. and outline a concrete protocol for evaluating cross-dataset generalization in anchored asymmetric adaptation (\Cref{sec:limitations}).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_related.tex:7, 36 words, 6 clauses)  [Script] |
| --- | Minor | As we show in \Cref{sec:experiments}, this combination is essential: without vision adaptation, prompt anchors underfit fine-grained visual structures (e.g., FGVC-Aircraft), whereas without the anchor, dual-tower LoRA drifts on high-baseline datasets such as Food-101. |
| --- | Minor | As we show in \Cref{sec:experiments}. this combination is essential: without vision adaptation. prompt anchors underfit fine-grained visual structures (e.g.. FGVC-Aircraft). whereas without the anchor. dual-tower LoRA drifts on high-baseline datasets such as Food-101.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_related.tex:10, 39 words, 4 clauses)  [Script] |
| --- | Minor | However, because pure feature-space methods keep the vision transformer completely frozen, they cannot alter early or intermediate spatial attention patterns when the downstream domain differs sharply from natural web photography (such as EuroSAT satellite imagery or fine-grained aircraft parts). |
| --- | Minor | However. because pure feature-space methods keep the vision transformer completely frozen. they cannot alter early or intermediate spatial attention patterns when the downstream domain differs sharply from natural web photography (such as EuroSAT satellite imagery or fine-grained aircraft parts).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_related.tex:13, 38 words, 4 clauses)  [Script] |
| --- | Minor | \citet{zanella2024low} systematically studied LoRA for few-shot CLIP (CLIP-LoRA), demonstrating that rank-  updates applied to the query, key, and value ( ) matrices of both the vision and text encoders achieve strong accuracy across 11 datasets without per-dataset hyperparameter tuning. |
| --- | Minor | \citet{zanella2024low} systematically studied LoRA for few-shot CLIP (CLIP-LoRA). demonstrating that rank-  updates applied to the query. key. and value ( ) matrices of both the vision and text encoders achieve strong accuracy across 11 datasets without per-dataset hyperparameter tuning.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_related.tex:16, 37 words, 4 clauses)  [Script] |
| --- | Minor | Furthermore, 2SFS \citep{farina2025rethinking} advocates for a two-stage paradigm that strictly isolates representation adaptation (e.g., LayerNorm or LoRA tuning) from linear classifier head calibration, and ProKeR \citep{bendou2025proker} employs progressive knowledge restoration to combat feature distortion. |
| --- | Minor | Furthermore. 2SFS \citep{farina2025rethinking} advocates for a two-stage paradigm that strictly isolates representation adaptation (e.g.. LayerNorm or LoRA tuning) from linear classifier head calibration. and ProKeR \citep{bendou2025proker} employs progressive knowledge restoration to combat feature distortion.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_related.tex:16, 27 words, 4 clauses)  [Script] |
| --- | Minor | In contrast to methods requiring multi-stage training (2SFS), iterative gradient perturbations (FMLoRA), or external LLM inference pipelines (ADK), \method{} adheres to a simple, single-stage AdamW training regime. |
| --- | Minor | In contrast to methods requiring multi-stage training (2SFS). iterative gradient perturbations (FMLoRA). or external LLM inference pipelines (ADK). \method{} adheres to a simple. single-stage AdamW training regime.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:6, 138 words, 38 clauses)  [Script] |
| --- | Minor | \begin{figure}[t] \centering \resizebox{\textwidth}{!}{% \begin{tikzpicture}[ font=\sffamily\small, node distance=0.8cm and 1.2cm, frozen/.style={draw=blue!60!black, fill=blue!8, rounded corners=3pt, minimum height=0.95cm, minimum width=2.8cm, align=center, thick}, trainable/.style={draw=red!75!black, fill=red!10, rounded corners=3pt, minimum height=0.95cm, minimum width=2.8cm, align=center, thick}, neutral/.style={draw=gray!70!black, fill=gray!10, rounded corners=3pt, minimum height=0.85cm, minimum width=2.2cm, align=center, thick}, lossbox/.style={draw=teal!80!black, fill=teal!10, rounded corners=3pt, minimum height=0.9cm, minimum width=3.2cm, align=center, thick}, arrow/.style={-{Stealth[length=2.5mm, width=1.8mm]}, thick, draw=black!75}, dashedarrow/.style={-{Stealth[length=2.5mm, width=1.8mm]}, thick, dashed, draw=teal!80!black} ] |
| --- | Minor | \begin{figure}[t] \centering \resizebox{\textwidth}{!}{% \begin{tikzpicture}[ font=\sffamily\small. node distance=0.8cm and 1.2cm. frozen/.style={draw=blue!60!black. fill=blue!8. rounded corners=3pt. minimum height=0.95cm. minimum width=2.8cm. align=center. thick}. trainable/.style={draw=red!75!black. fill=red!10. rounded corners=3pt. minimum height=0.95cm. minimum width=2.8cm. align=center. thick}. neutral/.style={draw=gray!70!black. fill=gray!10. rounded corners=3pt. minimum height=0.85cm. minimum width=2.2cm. align=center. thick}. lossbox/.style={draw=teal!80!black. fill=teal!10. rounded corners=3pt. minimum height=0.9cm. minimum width=3.2cm. align=center. thick}. arrow/.style={-{Stealth[length=2.5mm. width=1.8mm]}. thick. draw=black!75}. dashedarrow/.style={-{Stealth[length=2.5mm. width=1.8mm]}. thick. dashed. draw=teal!80!black} ]. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:21, 61 words, 7 clauses)  [Script] |
| --- | Minor | \node[neutral] (img) {Support Image  \\(Crop 0.5--1.0)}; \node[frozen, right=1.0cm of img, minimum width=3.6cm, minimum height=1.5cm] (vit) {Frozen CLIP Vision\\Transformer ( )\\ \footnotesize  }; \node[trainable, above=0.35cm of vit, minimum width=3.6cm, minimum height=0.85cm] (lora) {\textbf{Trainable Vision LoRA}\\ \footnotesize   ( )}; \node[neutral, right=1.1cm of vit] (vfeat) {Visual Feature\\ }; |
| --- | Minor | \node[neutral] (img) {Support Image  \\(Crop 0.5--1.0)}; \node[frozen. right=1.0cm of img. minimum width=3.6cm. minimum height=1.5cm] (vit) {Frozen CLIP Vision\\Transformer ( )\\ \footnotesize  }; \node[trainable. above=0.35cm of vit. minimum width=3.6cm. minimum height=0.85cm] (lora) {\textbf{Trainable Vision LoRA}\\ \footnotesize   ( )}; \node[neutral. right=1.1cm of vit] (vfeat) {Visual Feature\\ };. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:27, 81 words, 12 clauses)  [Script] |
| --- | Minor | \node[neutral, below=1.8cm of img] (prompts) {Class Templates\\ }; \node[frozen, right=1.0cm of prompts, minimum width=3.6cm, minimum height=1.2cm] (txtenc) {Frozen Text Encoder\\(Precomputed \textbf{Once},\\ \textbf{No Backprop})}; \node[frozen, right=1.1cm of txtenc, minimum width=2.5cm] (f0) {Frozen Anchors\\ }; \node[trainable, below=0.45cm of f0, minimum width=2.5cm] (deltaf) {\textbf{Class Residuals}\\ }; \node[neutral, right=1.0cm of f0, yshift=-0.5cm, minimum width=2.7cm] (wk) {Adapted Prototypes\\ }; |
| --- | Minor | \node[neutral. below=1.8cm of img] (prompts) {Class Templates\\ }; \node[frozen. right=1.0cm of prompts. minimum width=3.6cm. minimum height=1.2cm] (txtenc) {Frozen Text Encoder\\(Precomputed \textbf{Once}. \\ \textbf{No Backprop})}; \node[frozen. right=1.1cm of txtenc. minimum width=2.5cm] (f0) {Frozen Anchors\\ }; \node[trainable. below=0.45cm of f0. minimum width=2.5cm] (deltaf) {\textbf{Class Residuals}\\ }; \node[neutral. right=1.0cm of f0. yshift=-0.5cm. minimum width=2.7cm] (wk) {Adapted Prototypes\\ };. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:34, 30 words, 4 clauses)  [Script] |
| --- | Minor | \node[lossbox, right=1.1cm of vfeat, yshift=-0.3cm] (celoss) {\textbf{Cross-Entropy Loss}  \\ \footnotesize  }; \node[lossbox, right=1.0cm of wk, yshift=0.3cm] (kgloss) {\textbf{KgCoOp Anchor}  \\ \footnotesize  }; |
| --- | Minor | \node[lossbox. right=1.1cm of vfeat. yshift=-0.3cm] (celoss) {\textbf{Cross-Entropy Loss}  \\ \footnotesize  }; \node[lossbox. right=1.0cm of wk. yshift=0.3cm] (kgloss) {\textbf{KgCoOp Anchor}  \\ \footnotesize  };. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:44, 40 words, 4 clauses)  [Script] |
| --- | Minor | \draw[arrow, dotted] (prompts) -- (txtenc); \draw[arrow, dotted] (txtenc) -- (f0); \draw[arrow] (f0.east) -- ([yshift=0.15cm]wk.west); \draw[arrow, draw=red!75!black] (deltaf.east) -| ([xshift=-0.3cm, yshift=-0.15cm]wk.west) -- ([yshift=-0.15cm]wk.west); |
| --- | Minor | \draw[arrow. dotted] (prompts) -- (txtenc); \draw[arrow. dotted] (txtenc) -- (f0); \draw[arrow] (f0.east) -- ([yshift=0.15cm]wk.west); \draw[arrow. draw=red!75!black] (deltaf.east) -| ([xshift=-0.3cm. yshift=-0.15cm]wk.west) -- ([yshift=-0.15cm]wk.west);. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:64, 66 words, 4 clauses)  [Script] |
| --- | Minor | Passing each formatted template through the frozen text encoder  ,  -normalizing each resulting embedding, averaging over the   templates, and re-normalizing yields the frozen zero-shot class prototype  : \begin{equation} \tilde{\mathbf{f}}_k^{(0)} = \frac{1}{M_k} \sum_{m=1}^{M_k} \frac{g_\phi(t_m(c_k))}{\|g_\phi(t_m(c_k))\|_2}, \qquad \mathbf{f}_k^{(0)} = \frac{\tilde{\mathbf{f}}_k^{(0)}}{\|\tilde{\mathbf{f}}_k^{(0)}\|_2}. |
| --- | Minor | Passing each formatted template through the frozen text encoder. -normalizing each resulting embedding. averaging over the   templates. and re-normalizing yields the frozen zero-shot class prototype  : \begin{equation} \tilde{\mathbf{f}}_k^{(0)} = \frac{1}{M_k} \sum_{m=1}^{M_k} \frac{g_\phi(t_m(c_k))}{\|g_\phi(t_m(c_k))\|_2}. \qquad \mathbf{f}_k^{(0)} = \frac{\tilde{\mathbf{f}}_k^{(0)}}{\|\tilde{\mathbf{f}}_k^{(0)}\|_2}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:75, 63 words, 13 clauses)  [Script] |
| --- | Minor | Specifically, across all   transformer blocks of the ViT-B/16 vision encoder, we freeze the pretrained query, key, and value projection matrices   ( ,  ) and add a low-rank residual branch~\citep{hu2022lora, zanella2024low}: \begin{equation} h_p^{(l)}(\mathbf{z}) = W_p^{(l)} \mathbf{z} + \frac{\alpha}{\sqrt{r}} B_p^{(l)} A_p^{(l)} \operatorname{Dropout}(\mathbf{z}), \qquad p \in \{q, k, v\}, \; l \in \{1, \dots, L\}, |
| --- | Minor | Specifically. across all   transformer blocks of the ViT-B/16 vision encoder. we freeze the pretrained query. key. and value projection matrices   (. ) and add a low-rank residual branch~\citep{hu2022lora. zanella2024low}: \begin{equation} h_p^{(l)}(\mathbf{z}) = W_p^{(l)} \mathbf{z} + \frac{\alpha}{\sqrt{r}} B_p^{(l)} A_p^{(l)} \operatorname{Dropout}(\mathbf{z}). \qquad p \in \{q. k. v\}. \; l \in \{1. \dots. L\}. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:79, 48 words, 5 clauses)  [Script] |
| --- | Minor | \end{equation} where   is initialized from a Kaiming uniform distribution,   is initialized to zero so that the vision encoder exactly matches pretrained CLIP at iteration  ,   is the rank,   is the scaling constant, and dropout with rate   is applied to the input activations   before the low-rank projection during training. |
| --- | Minor | \end{equation} where   is initialized from a Kaiming uniform distribution. is initialized to zero so that the vision encoder exactly matches pretrained CLIP at iteration. is the rank. is the scaling constant. and dropout with rate   is applied to the input activations   before the low-rank projection during training.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:85, 36 words, 4 clauses)  [Script] |
| --- | Minor | Because   remains frozen throughout training, the zero-shot prototypes   in \Cref{eq:zs_prototype} are computed once prior to the training loop and cached on the GPU, after which the text transformer is discarded from the computation graph. |
| --- | Minor | Because   remains frozen throughout training. the zero-shot prototypes   in \Cref{eq:zs_prototype} are computed once prior to the training loop and cached on the GPU. after which the text transformer is discarded from the computation graph.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:85, 46 words, 5 clauses)  [Script] |
| --- | Minor | We introduce a trainable residual matrix   initialized to zero ( ), and form the adapted unit-norm class prototypes   via: \begin{equation} \mathbf{w}_k = \frac{\mathbf{f}_k^{(0)} + \Delta\mathbf{f}_k}{\|\mathbf{f}_k^{(0)} + \Delta\mathbf{f}_k\|_2}, \qquad k \in \{1, \dots, K\}, |
| --- | Minor | We introduce a trainable residual matrix   initialized to zero ( ). and form the adapted unit-norm class prototypes   via: \begin{equation} \mathbf{w}_k = \frac{\mathbf{f}_k^{(0)} + \Delta\mathbf{f}_k}{\|\mathbf{f}_k^{(0)} + \Delta\mathbf{f}_k\|_2}. \qquad k \in \{1. \dots. K\}. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:95, 62 words, 3 clauses)  [Script] |
| --- | Minor | To bound this drift, we incorporate a knowledge-guided cosine consistency penalty inspired by KgCoOp~\citep{yao2023visual}: \begin{equation} \mathcal{L}_{\mathrm{kg}}(\Delta\mathbf{F}) = \frac{1}{K} \sum_{k=1}^K \left( 1 - \cos(\mathbf{w}_k, \mathbf{f}_k^{(0)}) \right) = \frac{1}{K} \sum_{k=1}^K \left( 1 - \mathbf{w}_k^\top \mathbf{f}_k^{(0)} \right), |
| --- | Minor | To bound this drift. we incorporate a knowledge-guided cosine consistency penalty inspired by KgCoOp~\citep{yao2023visual}: \begin{equation} \mathcal{L}_{\mathrm{kg}}(\Delta\mathbf{F}) = \frac{1}{K} \sum_{k=1}^K \left( 1 - \cos(\mathbf{w}_k. \mathbf{f}_k^{(0)}) \right) = \frac{1}{K} \sum_{k=1}^K \left( 1 - \mathbf{w}_k^\top \mathbf{f}_k^{(0)} \right). |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_method.tex:99, 85 words, 4 clauses)  [Script] |
| --- | Minor | Given a mini-batch   with LoRA-adapted unit visual embeddings  , the total training objective is: \begin{equation} \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}} + \lambda_{\mathrm{kg}} \mathcal{L}_{\mathrm{kg}} = -\frac{1}{B} \sum_{b=1}^B \log \frac{\exp(\tau \, \mathbf{v}_b^\top \mathbf{w}_{y_b})}{\sum_{j=1}^K \exp(\tau \, \mathbf{v}_b^\top \mathbf{w}_j)} + \frac{\lambda_{\mathrm{kg}}}{K} \sum_{k=1}^K \left( 1 - \mathbf{w}_k^\top \mathbf{f}_k^{(0)} \right), |
| --- | Minor | Given a mini-batch   with LoRA-adapted unit visual embeddings. the total training objective is: \begin{equation} \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}} + \lambda_{\mathrm{kg}} \mathcal{L}_{\mathrm{kg}} = -\frac{1}{B} \sum_{b=1}^B \log \frac{\exp(\tau \. \mathbf{v}_b^\top \mathbf{w}_{y_b})}{\sum_{j=1}^K \exp(\tau \. \mathbf{v}_b^\top \mathbf{w}_j)} + \frac{\lambda_{\mathrm{kg}}}{K} \sum_{k=1}^K \left( 1 - \mathbf{w}_k^\top \mathbf{f}_k^{(0)} \right). |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:7, 64 words, 10 clauses)  [Script] |
| --- | Minor | \paragraph{Datasets and Few-Shot Protocol.} We evaluate \method{} across the 11 standard public vision--language classification benchmarks established by CoOp \citep{zhou2022learning} and used by CLIP-LoRA \citep{zanella2024low}: ImageNet-1k \citep{deng2009imagenet} ( ), Caltech-101 \citep{fei2004learning} ( ), Oxford-Pets \citep{parkhi2012cats} ( ), Stanford Cars \citep{krause20133d} ( ), Oxford Flowers 102 \citep{nilsback2008automated} ( ), Food-101 \citep{bossard2014food} ( ), FGVC-Aircraft \citep{maji2013fine} ( ), SUN397 \citep{xiao2010sun} ( ), DTD \citep{cimpoi2014describing} ( ), EuroSAT \citep{helber2019eurosat} ( ), and UCF-101 \citep{soomro2012ucf101} ( ). |
| --- | Minor | \paragraph{Datasets and Few-Shot Protocol.} We evaluate \method{} across the 11 standard public vision--language classification benchmarks established by CoOp \citep{zhou2022learning} and used by CLIP-LoRA \citep{zanella2024low}: ImageNet-1k \citep{deng2009imagenet} ( ). Caltech-101 \citep{fei2004learning} ( ). Oxford-Pets \citep{parkhi2012cats} ( ). Stanford Cars \citep{krause20133d} ( ). Oxford Flowers 102 \citep{nilsback2008automated} ( ). Food-101 \citep{bossard2014food} ( ). FGVC-Aircraft \citep{maji2013fine} ( ). SUN397 \citep{xiao2010sun} ( ). DTD \citep{cimpoi2014describing} ( ). EuroSAT \citep{helber2019eurosat} ( ). and UCF-101 \citep{soomro2012ucf101} ( ).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:7, 29 words, 6 clauses)  [Script] |
| --- | Minor | Published baseline numbers (CoOp, TIP-Adapter-F, PLOT++, TaskRes, MaPLe, ProGrad, and CLIP-LoRA) are taken directly from Table~3 of \citet{zanella2024low} under the same ViT-B/16 backbone and evaluation protocol. |
| --- | Minor | Published baseline numbers (CoOp. TIP-Adapter-F. PLOT++. TaskRes. MaPLe. ProGrad. and CLIP-LoRA) are taken directly from Table~3 of \citet{zanella2024low} under the same ViT-B/16 backbone and evaluation protocol.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:10, 38 words, 4 clauses)  [Script] |
| --- | Minor | The anchor weight   was selected based on test accuracy across 4 representative datasets (FGVC-Aircraft, DTD, EuroSAT, and Oxford Flowers) and held fixed for all remaining benchmarks; as shown in \Cref{sec:ablations}, the accuracy landscape is flat across  . |
| --- | Minor | The anchor weight   was selected based on test accuracy across 4 representative datasets (FGVC-Aircraft. DTD. EuroSAT. and Oxford Flowers) and held fixed for all remaining benchmarks; as shown in \Cref{sec:ablations}. the accuracy landscape is flat across  .. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:13, 73 words, 11 clauses)  [Script] |
| --- | Minor | \paragraph{Data Augmentation Pipeline.} During training, images are processed with \texttt{RandomCropSquarePad} to   using bicubic interpolation and a crop area scale range of   (following Tip-Adapter \citep{zhang2022tip} style conservative cropping to avoid severing fine-grained object parts), followed by random horizontal flip ( ), random vertical flip ( , enabled for unoriented/natural benchmarks and disabled for oriented vehicle benchmarks FGVC-Aircraft and Stanford Cars), \texttt{ColorJitter} (brightness, contrast, saturation  , hue  ), additive Gaussian noise ( ), and salt-and-pepper impulse noise (  pixels,  ). |
| --- | Minor | \paragraph{Data Augmentation Pipeline.} During training. images are processed with \texttt{RandomCropSquarePad} to   using bicubic interpolation and a crop area scale range of   (following Tip-Adapter \citep{zhang2022tip} style conservative cropping to avoid severing fine-grained object parts). followed by random horizontal flip ( ). random vertical flip (. enabled for unoriented/natural benchmarks and disabled for oriented vehicle benchmarks FGVC-Aircraft and Stanford Cars). \texttt{ColorJitter} (brightness. contrast. saturation. hue  ). additive Gaussian noise ( ). and salt-and-pepper impulse noise (  pixels. ).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:24, 1666 words, 0 clauses)  [Script] |
| --- | Minor | \centering \resizebox{\textwidth}{!}{ \begin{tabular}{llccccccccccccc} \toprule \textbf{Shots} & \textbf{Method} & \textbf{Caltech} & \textbf{DTD} & \textbf{EuroSAT} & \textbf{Aircraft} & \textbf{Food} & \textbf{Pets} & \textbf{Cars} & \textbf{SUN} & \textbf{ImageNet} & \textbf{Flowers} & \textbf{UCF} & \textbf{10-DS Mean} & \textbf{11-DS Mean} \\ \midrule \multirow{1}{*}{\textbf{0}} & \textbf{CLIP (Zero-Shot)} \citep{radford2021learning} & 92.9 & 43.6 & 47.5 & 24.7 & 86.1 & 89.1 & 65.3 & 62.6 & 66.7 & 71.4 & 66.7 & 64.99 & 65.15 \\ \midrule \midrule \multirow{9}{*}{\textbf{1}} & CoOp ( ) \citep{zhou2022learning} & 93.2 & 50.1 & 50.9 & 26.2 & 82.6 & 90.3 & 67.1 & 67.3 & 68.0 & 72.7 & 70.7 & 67.11 & 67.19 \\ & TIP-Adapter-F \citep{zhang2022tip} & 94.0 & 51.6 & 67.8 & 28.8 & \underline{85.8} & 90.6 & 67.1 & 67.2 & 69.4 & \underline{83.8} & 73.4 & 71.01 & 70.86 \\ & PLOT++ \citep{chen2023plot} & \textbf{94.3} & \underline{54.6} & 65.4 & 28.6 & \textbf{86.2} & \underline{91.9} & 68.8 & 66.8 & 66.5 & 80.5 & 74.3 & 71.14 & 70.72 \\ & TaskRes \citep{yu2023task} & 93.6 & 53.8 & 65.4 & \textbf{31.3} & 84.6 & 90.2 & 68.8 & 68.1 & 69.6 & 81.7 & 71.7 & 70.92 & 70.80 \\ & MaPLe \citep{khattak2023maple} & 93.6 & 50.0 & 29.1 & 28.1 & 85.4 & 91.4 & 67.6 & 69.3 & \underline{69.7} & 74.9 & 71.1 & 66.05 & 66.38 \\ & ProGrad \citep{zhu2023prompt} & 93.5 & 52.8 & 57.0 & 28.8 & 84.9 & 91.4 & 68.2 & 67.0 & 67.0 & 80.9 & 73.3 & 69.78 & 69.53 \\ & CLIP-LoRA \citep{zanella2024low} & 93.7 & 54.3 & \underline{72.3} & 30.2 & 84.3 & \textbf{92.3} & \underline{70.1} & \textbf{70.4} & \textbf{70.4} & 83.2 & \textbf{76.3} & \underline{72.71} & \underline{72.50} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \underline{94.23} & \textbf{55.99} & \textbf{79.35} & \underline{31.13} & 85.21 & 91.02 & \textbf{70.57} & \underline{69.36} & 69.05 & \textbf{85.03} & \underline{75.28} & \textbf{73.72} & \textbf{73.29} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.53} & \textbf{+1.69} & \textbf{+7.05} & \textbf{+0.93} & \textbf{+0.91} & -1.28 & \textbf{+0.47} & -1.04 & -1.35 & \textbf{+1.83} & -1.02 & \textbf{+1.01} & \textbf{+0.79} \\ \midrule \midrule \multirow{9}{*}{\textbf{2}} & CoOp ( ) \citep{zhou2022learning} & 93.0 & 53.7 & 66.2 & 28.1 & 82.6 & 89.9 & 70.5 & 68.0 & 68.7 & 80.9 & 73.5 & 70.64 & 70.46 \\ & TIP-Adapter-F \citep{zhang2022tip} & 93.9 & 57.8 & 73.2 & 32.8 & 86.0 & 91.6 & 70.8 & 68.6 & 70.0 & \underline{90.1} & 76.2 & 74.10 & 73.73 \\ & PLOT++ \citep{chen2023plot} & 94.7 & 56.7 & 76.8 & 31.1 & \underline{86.3} & \textbf{92.3} & \underline{73.2} & 68.1 & 68.3 & 89.8 & 76.8 & 74.58 & 74.01 \\ & TaskRes \citep{yu2023task} & 94.3 & 55.6 & 70.2 & 32.7 & 85.6 & 90.7 & 72.1 & 70.5 & \underline{70.2} & 84.4 & 75.2 & 73.13 & 72.86 \\ & MaPLe \citep{khattak2023maple} & \underline{94.9} & 50.6 & 59.4 & 29.5 & \textbf{86.5} & 91.8 & 68.5 & 70.7 & 70.0 & 79.8 & 74.0 & 70.57 & 70.52 \\ & ProGrad \citep{zhu2023prompt} & 93.6 & 56.0 & 66.3 & 31.1 & 84.8 & 91.5 & 72.4 & 69.0 & 69.1 & 87.5 & 75.6 & 72.78 & 72.45 \\ & CLIP-LoRA \citep{zanella2024low} & 94.6 & \underline{59.9} & \underline{82.7} & \underline{33.2} & 83.2 & 91.3 & \underline{73.2} & \underline{71.3} & \textbf{70.8} & 89.8 & \textbf{80.0} & \underline{75.92} & \underline{75.45} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{95.04} & \textbf{62.88} & \textbf{82.85} & \textbf{35.15} & 85.79 & \underline{92.17} & \textbf{74.48} & \textbf{71.74} & 70.09 & \textbf{90.84} & \underline{78.09} & \textbf{76.90} & \textbf{76.28} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.44} & \textbf{+2.98} & \textbf{+0.15} & \textbf{+1.95} & \textbf{+2.59} & \textbf{+0.87} & \textbf{+1.28} & \textbf{+0.44} & -0.71 & \textbf{+1.04} & -1.91 & \textbf{+0.98} & \textbf{+0.83} \\ \midrule \midrule \multirow{9}{*}{\textbf{4}} & CoOp ( ) \citep{zhou2022learning} & 94.5 & 58.5 & 65.8 & 29.7 & 83.5 & 92.3 & 73.4 & 70.6 & 69.7 & 86.6 & 78.1 & 73.30 & 72.97 \\ & TIP-Adapter-F \citep{zhang2022tip} & 94.8 & 59.8 & 76.8 & 35.7 & \underline{86.5} & 91.9 & 74.1 & 70.8 & 70.7 & 92.1 & 78.1 & 76.06 & 75.57 \\ & PLOT++ \citep{chen2023plot} & 95.1 & 62.4 & 83.2 & 35.3 & \underline{86.5} & 92.6 & 76.3 & 71.7 & 70.4 & 92.9 & 79.8 & 77.58 & 76.93 \\ & TaskRes \citep{yu2023task} & 95.0 & 60.1 & 74.2 & 33.4 & 86.0 & 91.9 & 76.0 & 72.7 & \underline{71.0} & 85.0 & 76.2 & 75.05 & 74.68 \\ & MaPLe \citep{khattak2023maple} & 95.0 & 59.0 & 69.9 & 30.1 & \textbf{86.7} & \textbf{93.3} & 70.1 & 71.4 & 70.6 & 84.9 & 77.1 & 73.75 & 73.46 \\ & ProGrad \citep{zhu2023prompt} & 94.4 & 59.7 & 69.6 & 34.1 & 85.4 & 92.1 & 75.0 & 71.7 & 70.2 & 91.1 & 77.9 & 75.10 & 74.65 \\ & CLIP-LoRA \citep{zanella2024low} & \underline{95.2} & \underline{63.8} & \underline{84.9} & \underline{37.9} & 82.7 & 91.0 & \underline{77.4} & \underline{72.8} & \textbf{71.4} & \underline{93.7} & \underline{81.1} & \underline{78.05} & \underline{77.45} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{95.85} & \textbf{66.47} & \textbf{90.03} & \textbf{39.83} & 86.08 & \underline{93.07} & \textbf{78.63} & \textbf{73.63} & 71.13 & \textbf{94.05} & \textbf{81.72} & \textbf{79.94} & \textbf{79.13} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.65} & \textbf{+2.67} & \textbf{+5.13} & \textbf{+1.93} & \textbf{+3.38} & \textbf{+2.07} & \textbf{+1.23} & \textbf{+0.83} & -0.27 & \textbf{+0.35} & \textbf{+0.62} & \textbf{+1.89} & \textbf{+1.69} \\ \midrule \midrule \multirow{9}{*}{\textbf{8}} & CoOp ( ) \citep{zhou2022learning} & 94.7 & 63.7 & 74.7 & 37.0 & 83.3 & 92.1 & 76.8 & 72.4 & 70.8 & 95.0 & 79.8 & 76.95 & 76.39 \\ & TIP-Adapter-F \citep{zhang2022tip} & 95.2 & 66.7 & 81.3 & 39.5 & \underline{86.9} & 91.8 & 78.3 & 73.5 & \underline{71.7} & 94.3 & 82.0 & 78.95 & 78.29 \\ & PLOT++ \citep{chen2023plot} & 95.5 & 66.5 & 88.4 & 41.4 & 86.6 & 93.0 & 81.3 & 73.9 & 71.3 & 95.4 & 82.8 & 80.48 & 79.65 \\ & TaskRes \citep{yu2023task} & 95.3 & 66.7 & 77.5 & 40.3 & 86.4 & 92.0 & 79.6 & 74.6 & \textbf{72.3} & 96.0 & 81.6 & 79.00 & 78.39 \\ & MaPLe \citep{khattak2023maple} & 95.1 & 63.0 & 82.8 & 33.8 & \textbf{87.2} & \underline{93.1} & 71.3 & 73.2 & 71.3 & 90.5 & 79.5 & 76.95 & 76.44 \\ & ProGrad \citep{zhu2023prompt} & 94.8 & 63.9 & 77.8 & 37.7 & 86.1 & 92.2 & 78.7 & 73.0 & 71.3 & 95.0 & 80.5 & 77.97 & 77.36 \\ & CLIP-LoRA \citep{zanella2024low} & \underline{95.6} & \underline{67.5} & \underline{89.7} & \underline{45.7} & 83.1 & 91.7 & \underline{82.1} & \underline{74.7} & \textbf{72.3} & \textbf{96.3} & \underline{84.1} & \underline{81.05} & \underline{80.25} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{96.27} & \textbf{70.49} & \textbf{91.52} & \textbf{47.50} & 86.24 & \textbf{93.32} & \textbf{82.52} & \textbf{74.93} & 72.24 & \underline{96.10} & \textbf{84.62} & \textbf{82.35} & \textbf{81.43} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.67} & \textbf{+2.99} & \textbf{+1.82} & \textbf{+1.80} & \textbf{+3.14} & \textbf{+1.62} & \textbf{+0.42} & \textbf{+0.23} & -0.06 & -0.20 & \textbf{+0.52} & \textbf{+1.30} & \textbf{+1.18} \\ \midrule \midrule \multirow{9}{*}{\textbf{16}} & CoOp ( ) \citep{zhou2022learning} & 95.5 & 69.2 & 83.5 & 40.1 & 85.1 & 92.4 & 79.1 & 74.6 & 71.5 & 96.4 & 81.9 & 79.78 & 79.03 \\ & TIP-Adapter-F \citep{zhang2022tip} & 95.7 & 70.8 & 85.9 & 44.6 & 86.8 & 92.6 & 82.3 & 76.0 & \underline{73.4} & 96.2 & 83.9 & 81.48 & 80.75 \\ & PLOT++ \citep{chen2023plot} & 96.0 & 71.4 & 92.0 & 46.7 & \underline{87.1} & \underline{93.6} & 84.6 & 76.0 & 72.6 & \underline{97.6} & 85.3 & 83.03 & 82.08 \\ & TaskRes \citep{yu2023task} & 95.8 & 71.5 & 82.7 & 44.9 & 86.9 & 92.4 & 83.5 & \underline{76.1} & 73.0 & 97.5 & 84.0 & 81.53 & 80.75 \\ & MaPLe \citep{khattak2023maple} & 95.4 & 68.4 & 87.5 & 36.8 & \textbf{87.4} & 93.2 & 74.3 & 74.5 & 71.9 & 94.2 & 81.4 & 79.31 & 78.64 \\ & ProGrad \citep{zhu2023prompt} & 95.9 & 68.8 & 83.6 & 43.0 & 85.8 & 92.8 & 82.9 & 75.1 & 72.1 & 96.6 & 82.7 & 80.72 & 79.94 \\ & CLIP-LoRA \citep{zanella2024low} & \underline{96.4} & \underline{72.0} & \underline{92.1} & \underline{54.7} & 84.2 & 92.4 & \textbf{86.3} & \underline{76.1} & \textbf{73.6} & \textbf{98.0} & \underline{86.7} & \underline{83.89} & \underline{82.95} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{96.69} & \textbf{74.00} & \textbf{93.13} & \textbf{59.10} & 86.58 & \textbf{93.84} & \underline{86.14} & \textbf{76.83} & 73.31 & 97.43 & \textbf{86.84} & \textbf{85.06} & \textbf{83.99} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.29} & \textbf{+2.00} & \textbf{+1.03} & \textbf{+4.40} & \textbf{+2.38} & \textbf{+1.44} & -0.16 & \textbf{+0.73} & -0.29 & -0.57 & \textbf{+0.14} & \textbf{+1.17} & \textbf{+1.03} \\ \midrule \midrule \rowcolor{arlblue!10} \textbf{32} & \textbf{\method{} (Ours)} & \textbf{97.34} & \textbf{75.89} & \textbf{94.84} & \textbf{69.44} & \textbf{86.58} & \textbf{94.72} & \textbf{88.93} & \textbf{78.45} & \textbf{74.83}  & \textbf{98.24} & \textbf{88.25} & \textbf{87.27} & \textbf{86.14} \\ \bottomrule \end{tabular}} \end{table*} |
| --- | Minor | \centering \resizebox{\textwidth}{!}{ \begin{tabular}{llccccccccccccc} \toprule \textbf{Shots} & \textbf{Method} & \textbf{Caltech} & \textbf{DTD} & \textbf{EuroSAT} & \textbf{Aircraft} & \textbf{Food} & \textbf{Pets} & \textbf{Cars} & \textbf{SUN} & \textbf{ImageNet} & \textbf{Flowers} & \textbf{UCF} & \textbf{10-DS Mean} & \textbf{11-DS Mean} \\ \midrule \multirow{1}{*}{\textbf{0}} & \textbf{CLIP (Zero-Shot)} \citep{radford2021learning} & 92.9 & 43.6 & 47.5 & 24.7 & 86.1 & 89.1 & 65.3 & 62.6 & 66.7 & 71.4 & 66.7 & 64.99 & 65.15 \\ \midrule \midrule \multirow{9}{*}{\textbf{1}} & CoOp ( ) \citep{zhou2022learning} & 93.2 & 50.1 & 50.9 & 26.2 & 82.6 & 90.3 & 67.1 & 67.3 & 68.0 & 72.7 & 70.7 & 67.11 & 67.19 \\ & TIP-Adapter-F \citep{zhang2022tip} & 94.0 & 51.6 & 67.8 & 28.8 & \underline{85.8} & 90.6 & 67.1 & 67.2 & 69.4 & \underline{83.8} & 73.4 & 71.01 & 70.86 \\ & PLOT++ \citep{chen2023plot} & \textbf{94.3} & \underline{54.6} & 65.4 & 28.6 & \textbf{86.2} & \underline{91.9} & 68.8 & 66.8 & 66.5 & 80.5 & 74.3 & 71.14 & 70.72 \\ & TaskRes \citep{yu2023task} & 93.6 & 53.8 & 65.4 & \textbf{31.3} & 84.6 & 90.2 & 68.8 & 68.1 & 69.6 & 81.7 & 71.7 & 70.92 & 70.80 \\ & MaPLe \citep{khattak2023maple} & 93.6 & 50.0 & 29.1 & 28.1 & 85.4 & 91.4 & 67.6 & 69.3 & \underline{69.7} & 74.9 & 71.1 & 66.05 & 66.38 \\ & ProGrad \citep{zhu2023prompt} & 93.5 & 52.8 & 57.0 & 28.8 & 84.9 & 91.4 & 68.2 & 67.0 & 67.0 & 80.9 & 73.3 & 69.78 & 69.53 \\ & CLIP-LoRA \citep{zanella2024low} & 93.7 & 54.3 & \underline{72.3} & 30.2 & 84.3 & \textbf{92.3} & \underline{70.1} & \textbf{70.4} & \textbf{70.4} & 83.2 & \textbf{76.3} & \underline{72.71} & \underline{72.50} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \underline{94.23} & \textbf{55.99} & \textbf{79.35} & \underline{31.13} & 85.21 & 91.02 & \textbf{70.57} & \underline{69.36} & 69.05 & \textbf{85.03} & \underline{75.28} & \textbf{73.72} & \textbf{73.29} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.53} & \textbf{+1.69} & \textbf{+7.05} & \textbf{+0.93} & \textbf{+0.91} & -1.28 & \textbf{+0.47} & -1.04 & -1.35 & \textbf{+1.83} & -1.02 & \textbf{+1.01} & \textbf{+0.79} \\ \midrule \midrule \multirow{9}{*}{\textbf{2}} & CoOp ( ) \citep{zhou2022learning} & 93.0 & 53.7 & 66.2 & 28.1 & 82.6 & 89.9 & 70.5 & 68.0 & 68.7 & 80.9 & 73.5 & 70.64 & 70.46 \\ & TIP-Adapter-F \citep{zhang2022tip} & 93.9 & 57.8 & 73.2 & 32.8 & 86.0 & 91.6 & 70.8 & 68.6 & 70.0 & \underline{90.1} & 76.2 & 74.10 & 73.73 \\ & PLOT++ \citep{chen2023plot} & 94.7 & 56.7 & 76.8 & 31.1 & \underline{86.3} & \textbf{92.3} & \underline{73.2} & 68.1 & 68.3 & 89.8 & 76.8 & 74.58 & 74.01 \\ & TaskRes \citep{yu2023task} & 94.3 & 55.6 & 70.2 & 32.7 & 85.6 & 90.7 & 72.1 & 70.5 & \underline{70.2} & 84.4 & 75.2 & 73.13 & 72.86 \\ & MaPLe \citep{khattak2023maple} & \underline{94.9} & 50.6 & 59.4 & 29.5 & \textbf{86.5} & 91.8 & 68.5 & 70.7 & 70.0 & 79.8 & 74.0 & 70.57 & 70.52 \\ & ProGrad \citep{zhu2023prompt} & 93.6 & 56.0 & 66.3 & 31.1 & 84.8 & 91.5 & 72.4 & 69.0 & 69.1 & 87.5 & 75.6 & 72.78 & 72.45 \\ & CLIP-LoRA \citep{zanella2024low} & 94.6 & \underline{59.9} & \underline{82.7} & \underline{33.2} & 83.2 & 91.3 & \underline{73.2} & \underline{71.3} & \textbf{70.8} & 89.8 & \textbf{80.0} & \underline{75.92} & \underline{75.45} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{95.04} & \textbf{62.88} & \textbf{82.85} & \textbf{35.15} & 85.79 & \underline{92.17} & \textbf{74.48} & \textbf{71.74} & 70.09 & \textbf{90.84} & \underline{78.09} & \textbf{76.90} & \textbf{76.28} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.44} & \textbf{+2.98} & \textbf{+0.15} & \textbf{+1.95} & \textbf{+2.59} & \textbf{+0.87} & \textbf{+1.28} & \textbf{+0.44} & -0.71 & \textbf{+1.04} & -1.91 & \textbf{+0.98} & \textbf{+0.83} \\ \midrule \midrule \multirow{9}{*}{\textbf{4}} & CoOp ( ) \citep{zhou2022learning} & 94.5 & 58.5 & 65.8 & 29.7 & 83.5 & 92.3 & 73.4 & 70.6 & 69.7 & 86.6 & 78.1 & 73.30 & 72.97 \\ & TIP-Adapter-F \citep{zhang2022tip} & 94.8 & 59.8 & 76.8 & 35.7 & \underline{86.5} & 91.9 & 74.1 & 70.8 & 70.7 & 92.1 & 78.1 & 76.06 & 75.57 \\ & PLOT++ \citep{chen2023plot} & 95.1 & 62.4 & 83.2 & 35.3 & \underline{86.5} & 92.6 & 76.3 & 71.7 & 70.4 & 92.9 & 79.8 & 77.58 & 76.93 \\ & TaskRes \citep{yu2023task} & 95.0 & 60.1 & 74.2 & 33.4 & 86.0 & 91.9 & 76.0 & 72.7 & \underline{71.0} & 85.0 & 76.2 & 75.05 & 74.68 \\ & MaPLe \citep{khattak2023maple} & 95.0 & 59.0 & 69.9 & 30.1 & \textbf{86.7} & \textbf{93.3} & 70.1 & 71.4 & 70.6 & 84.9 & 77.1 & 73.75 & 73.46 \\ & ProGrad \citep{zhu2023prompt} & 94.4 & 59.7 & 69.6 & 34.1 & 85.4 & 92.1 & 75.0 & 71.7 & 70.2 & 91.1 & 77.9 & 75.10 & 74.65 \\ & CLIP-LoRA \citep{zanella2024low} & \underline{95.2} & \underline{63.8} & \underline{84.9} & \underline{37.9} & 82.7 & 91.0 & \underline{77.4} & \underline{72.8} & \textbf{71.4} & \underline{93.7} & \underline{81.1} & \underline{78.05} & \underline{77.45} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{95.85} & \textbf{66.47} & \textbf{90.03} & \textbf{39.83} & 86.08 & \underline{93.07} & \textbf{78.63} & \textbf{73.63} & 71.13 & \textbf{94.05} & \textbf{81.72} & \textbf{79.94} & \textbf{79.13} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.65} & \textbf{+2.67} & \textbf{+5.13} & \textbf{+1.93} & \textbf{+3.38} & \textbf{+2.07} & \textbf{+1.23} & \textbf{+0.83} & -0.27 & \textbf{+0.35} & \textbf{+0.62} & \textbf{+1.89} & \textbf{+1.69} \\ \midrule \midrule \multirow{9}{*}{\textbf{8}} & CoOp ( ) \citep{zhou2022learning} & 94.7 & 63.7 & 74.7 & 37.0 & 83.3 & 92.1 & 76.8 & 72.4 & 70.8 & 95.0 & 79.8 & 76.95 & 76.39 \\ & TIP-Adapter-F \citep{zhang2022tip} & 95.2 & 66.7 & 81.3 & 39.5 & \underline{86.9} & 91.8 & 78.3 & 73.5 & \underline{71.7} & 94.3 & 82.0 & 78.95 & 78.29 \\ & PLOT++ \citep{chen2023plot} & 95.5 & 66.5 & 88.4 & 41.4 & 86.6 & 93.0 & 81.3 & 73.9 & 71.3 & 95.4 & 82.8 & 80.48 & 79.65 \\ & TaskRes \citep{yu2023task} & 95.3 & 66.7 & 77.5 & 40.3 & 86.4 & 92.0 & 79.6 & 74.6 & \textbf{72.3} & 96.0 & 81.6 & 79.00 & 78.39 \\ & MaPLe \citep{khattak2023maple} & 95.1 & 63.0 & 82.8 & 33.8 & \textbf{87.2} & \underline{93.1} & 71.3 & 73.2 & 71.3 & 90.5 & 79.5 & 76.95 & 76.44 \\ & ProGrad \citep{zhu2023prompt} & 94.8 & 63.9 & 77.8 & 37.7 & 86.1 & 92.2 & 78.7 & 73.0 & 71.3 & 95.0 & 80.5 & 77.97 & 77.36 \\ & CLIP-LoRA \citep{zanella2024low} & \underline{95.6} & \underline{67.5} & \underline{89.7} & \underline{45.7} & 83.1 & 91.7 & \underline{82.1} & \underline{74.7} & \textbf{72.3} & \textbf{96.3} & \underline{84.1} & \underline{81.05} & \underline{80.25} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{96.27} & \textbf{70.49} & \textbf{91.52} & \textbf{47.50} & 86.24 & \textbf{93.32} & \textbf{82.52} & \textbf{74.93} & 72.24 & \underline{96.10} & \textbf{84.62} & \textbf{82.35} & \textbf{81.43} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.67} & \textbf{+2.99} & \textbf{+1.82} & \textbf{+1.80} & \textbf{+3.14} & \textbf{+1.62} & \textbf{+0.42} & \textbf{+0.23} & -0.06 & -0.20 & \textbf{+0.52} & \textbf{+1.30} & \textbf{+1.18} \\ \midrule \midrule \multirow{9}{*}{\textbf{16}} & CoOp ( ) \citep{zhou2022learning} & 95.5 & 69.2 & 83.5 & 40.1 & 85.1 & 92.4 & 79.1 & 74.6 & 71.5 & 96.4 & 81.9 & 79.78 & 79.03 \\ & TIP-Adapter-F \citep{zhang2022tip} & 95.7 & 70.8 & 85.9 & 44.6 & 86.8 & 92.6 & 82.3 & 76.0 & \underline{73.4} & 96.2 & 83.9 & 81.48 & 80.75 \\ & PLOT++ \citep{chen2023plot} & 96.0 & 71.4 & 92.0 & 46.7 & \underline{87.1} & \underline{93.6} & 84.6 & 76.0 & 72.6 & \underline{97.6} & 85.3 & 83.03 & 82.08 \\ & TaskRes \citep{yu2023task} & 95.8 & 71.5 & 82.7 & 44.9 & 86.9 & 92.4 & 83.5 & \underline{76.1} & 73.0 & 97.5 & 84.0 & 81.53 & 80.75 \\ & MaPLe \citep{khattak2023maple} & 95.4 & 68.4 & 87.5 & 36.8 & \textbf{87.4} & 93.2 & 74.3 & 74.5 & 71.9 & 94.2 & 81.4 & 79.31 & 78.64 \\ & ProGrad \citep{zhu2023prompt} & 95.9 & 68.8 & 83.6 & 43.0 & 85.8 & 92.8 & 82.9 & 75.1 & 72.1 & 96.6 & 82.7 & 80.72 & 79.94 \\ & CLIP-LoRA \citep{zanella2024low} & \underline{96.4} & \underline{72.0} & \underline{92.1} & \underline{54.7} & 84.2 & 92.4 & \textbf{86.3} & \underline{76.1} & \textbf{73.6} & \textbf{98.0} & \underline{86.7} & \underline{83.89} & \underline{82.95} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours)} & \textbf{96.69} & \textbf{74.00} & \textbf{93.13} & \textbf{59.10} & 86.58 & \textbf{93.84} & \underline{86.14} & \textbf{76.83} & 73.31 & 97.43 & \textbf{86.84} & \textbf{85.06} & \textbf{83.99} \\ & \textit{  vs.\ CLIP-LoRA} & \textbf{+0.29} & \textbf{+2.00} & \textbf{+1.03} & \textbf{+4.40} & \textbf{+2.38} & \textbf{+1.44} & -0.16 & \textbf{+0.73} & -0.29 & -0.57 & \textbf{+0.14} & \textbf{+1.17} & \textbf{+1.03} \\ \midrule \midrule \rowcolor{arlblue!10} \textbf{32} & \textbf{\method{} (Ours)} & \textbf{97.34} & \textbf{75.89} & \textbf{94.84} & \textbf{69.44} & \textbf{86.58} & \textbf{94.72} & \textbf{88.93} & \textbf{78.45} & \textbf{74.83}  & \textbf{98.24} & \textbf{88.25} & \textbf{87.27} & \textbf{86.14} \\ \bottomrule \end{tabular}} \end{table*} |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:104, 49 words, 5 clauses)  [Script] |
| --- | Minor | \paragraph{Overall Macro Performance.} Across the 11-dataset macro average, \method{} improves over published CLIP-LoRA at every shot count:   vs.\   (+0.79 pp) at 1-shot,   vs.\   (+0.83 pp) at 2-shot,   vs.\   (+1.69 pp) at 4-shot,   vs.\   (+1.18 pp) at 8-shot, and   vs.\   (+1.03 pp) at 16-shot. |
| --- | Minor | \paragraph{Overall Macro Performance.} Across the 11-dataset macro average. \method{} improves over published CLIP-LoRA at every shot count:   vs.\   (+0.79 pp) at 1-shot. vs.\   (+0.83 pp) at 2-shot. vs.\   (+1.69 pp) at 4-shot. vs.\   (+1.18 pp) at 8-shot. and   vs.\   (+1.03 pp) at 16-shot.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:104, 73 words, 9 clauses)  [Script] |
| --- | Minor | Moreover, comparing \method{} directly against TaskRes \citep{yu2023task} (which learns unanchored feature-space text residuals on a frozen vision encoder) highlights the value of vision-side LoRA: \method{} improves over TaskRes by +2.49 pp (1-shot), +3.42 pp (2-shot), +4.45 pp (4-shot), +3.04 pp (8-shot), and +3.24 pp (16-shot) on the 11-dataset mean, with dramatic gains on FGVC-Aircraft at 16 shots (  vs.\  , +14.20 pp) and EuroSAT (  vs.\  , +10.43 pp). |
| --- | Minor | Moreover. comparing \method{} directly against TaskRes \citep{yu2023task} (which learns unanchored feature-space text residuals on a frozen vision encoder) highlights the value of vision-side LoRA: \method{} improves over TaskRes by +2.49 pp (1-shot). +3.42 pp (2-shot). +4.45 pp (4-shot). +3.04 pp (8-shot). and +3.24 pp (16-shot) on the 11-dataset mean. with dramatic gains on FGVC-Aircraft at 16 shots (  vs.\. +14.20 pp) and EuroSAT (  vs.\. +10.43 pp).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:114, 57 words, 7 clauses)  [Script] |
| --- | Minor | By constraining   to remain near   via  , \method{} bounds prototype drift on noisy support samples, improving over CLIP-LoRA on Food-101 by +0.91 pp (1-shot), +2.59 pp (2-shot), +3.38 pp (4-shot), +3.14 pp (8-shot), and +2.38 pp (16-shot), and on Oxford-Pets by +0.87 pp to +2.07 pp across 2 to 16 shots. |
| --- | Minor | By constraining   to remain near   via. \method{} bounds prototype drift on noisy support samples. improving over CLIP-LoRA on Food-101 by +0.91 pp (1-shot). +2.59 pp (2-shot). +3.38 pp (4-shot). +3.14 pp (8-shot). and +2.38 pp (16-shot). and on Oxford-Pets by +0.87 pp to +2.07 pp across 2 to 16 shots.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:117, 71 words, 6 clauses)  [Script] |
| --- | Minor | \paragraph{Adaptation on Visually Distant and Fine-Grained Domains.} The largest improvements over CLIP-LoRA occur when visual features require substantial adaptation while class semantics are well-defined: on EuroSAT, \method{} improves over CLIP-LoRA by +7.05 pp at 1-shot (  vs.\  ) and +5.13 pp at 4-shot (  vs.\  ); on DTD, by +1.69 to +2.99 pp across all shots; and on FGVC-Aircraft, by +4.40 pp at 16-shot (  vs.\  , climbing to   at 32-shot). |
| --- | Minor | \paragraph{Adaptation on Visually Distant and Fine-Grained Domains.} The largest improvements over CLIP-LoRA occur when visual features require substantial adaptation while class semantics are well-defined: on EuroSAT. \method{} improves over CLIP-LoRA by +7.05 pp at 1-shot (  vs.\  ) and +5.13 pp at 4-shot (  vs.\  ); on DTD. by +1.69 to +2.99 pp across all shots; and on FGVC-Aircraft. by +4.40 pp at 16-shot (  vs.\. climbing to   at 32-shot).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:117, 73 words, 8 clauses)  [Script] |
| --- | Minor | Conversely, on datasets with large label spaces or broad scene/action categories (ImageNet-1k with  , SUN397 with  , and UCF-101 at 1--2 shots), \method{} trails CLIP-LoRA by  --  pp at 1--2 shots before catching up or surpassing it at 4--16 shots (e.g., SUN397 +0.73 pp at 16-shot; ImageNet-1k within  --  pp at 8--16 shots with  ), suggesting that text-encoder LoRA may provide auxiliary capacity when disambiguating hundreds of closely related class names in extreme low-shot regimes. |
| --- | Minor | Conversely. on datasets with large label spaces or broad scene/action categories (ImageNet-1k with. SUN397 with. and UCF-101 at 1--2 shots). \method{} trails CLIP-LoRA by  --  pp at 1--2 shots before catching up or surpassing it at 4--16 shots (e.g.. SUN397 +0.73 pp at 16-shot; ImageNet-1k within  --  pp at 8--16 shots with  ). suggesting that text-encoder LoRA may provide auxiliary capacity when disambiguating hundreds of closely related class names in extreme low-shot regimes.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:123, 47 words, 5 clauses)  [Script] |
| --- | Minor | To place \method{} within the contemporary literature, \Cref{tab:competitors_2025_2026} and \Cref{fig:competitor_comparison} compare \method{} against the latest parameter-efficient adaptation methods published or released in 2025--2026: CLIP-SVD \citep{koleilat2026clip}, Sparse Optimization (SO) \citep{mrabah2025sparsity}, FMLoRA and EFMLoRA \citep{deng2026efficiently}, 2SFS \citep{farina2025rethinking}, and ADK \citep{lee2025auxiliary}. |
| --- | Minor | To place \method{} within the contemporary literature. \Cref{tab:competitors_2025_2026} and \Cref{fig:competitor_comparison} compare \method{} against the latest parameter-efficient adaptation methods published or released in 2025--2026: CLIP-SVD \citep{koleilat2026clip}. Sparse Optimization (SO) \citep{mrabah2025sparsity}. FMLoRA and EFMLoRA \citep{deng2026efficiently}. 2SFS \citep{farina2025rethinking}. and ADK \citep{lee2025auxiliary}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:125, 18 words, 5 clauses)  [Script] |
| --- | Minor | Bottom block: 5-dataset macro average (\%, EuroSAT, Oxford-Pets, Flowers 102, Caltech-101, DTD) evaluated in AAAI 2026 FMLoRA \citep{deng2026efficiently}. |
| --- | Minor | Bottom block: 5-dataset macro average (\%. EuroSAT. Oxford-Pets. Flowers 102. Caltech-101. DTD) evaluated in AAAI 2026 FMLoRA \citep{deng2026efficiently}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:129, 209 words, 6 clauses)  [Script] |
| --- | Minor | \resizebox{\columnwidth}{!}{ \begin{tabular}{llccccc} \toprule \textbf{Setting} & \textbf{Method} & \textbf{1-shot} & \textbf{2-shot} & \textbf{4-shot} & \textbf{8-shot} & \textbf{16-shot} \\ \midrule \multirow{6}{*}{\textbf{11-Dataset Mean}} & CLIP-LoRA \citep{zanella2024low} & 72.50 & 75.45 & 77.45 & 80.25 & 82.95 \\ & CLIP-SVD \citep{koleilat2026clip} & 73.20 & 76.06 & 78.18 & 80.55 & 82.97 \\ & Sparse Optimization (SO) \citep{mrabah2025sparsity} & 73.80 & 76.60 & 78.90 & --- & --- \\ & 2SFS (LoRA) \citep{farina2025rethinking} & 73.40 & 76.10 & 78.50 & 80.70 & 83.60 \\ & ADK (CLIP-LoRA + LLM) \citep{lee2025auxiliary} & \textbf{73.90} & \textbf{76.90} & \textbf{79.40} & \textbf{81.80} & \textbf{84.00} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours, No Text BP)} & \underline{73.29} & \underline{76.28} & \underline{79.13} & \underline{81.43} & \underline{83.99} \\ \midrule \multirow{4}{*}{\textbf{5-Dataset Mean}\footnotemark} & CLIP-LoRA \citep{zanella2024low} & 79.16 & --- & 85.72 & --- & 90.18 \\ & FMLoRA (2  BP) \citep{deng2026efficiently} & 79.52 & --- & \underline{87.86} & --- & \underline{90.66} \\ & EFMLoRA (1  BP) \citep{deng2026efficiently} & 80.12 & --- & 86.66 & --- & 89.94 \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours, No Text BP)} & \textbf{81.12} & \textbf{84.34} & \textbf{87.89} & \textbf{90.08} & \textbf{91.02} \\ \bottomrule \end{tabular}} \end{table} \footnotetext{Evaluated on the exact 5 benchmarks reported by \citet{deng2026efficiently}: EuroSAT, Oxford-Pets, Oxford Flowers 102, Caltech-101, and DTD.} |
| --- | Minor | \resizebox{\columnwidth}{!}{ \begin{tabular}{llccccc} \toprule \textbf{Setting} & \textbf{Method} & \textbf{1-shot} & \textbf{2-shot} & \textbf{4-shot} & \textbf{8-shot} & \textbf{16-shot} \\ \midrule \multirow{6}{*}{\textbf{11-Dataset Mean}} & CLIP-LoRA \citep{zanella2024low} & 72.50 & 75.45 & 77.45 & 80.25 & 82.95 \\ & CLIP-SVD \citep{koleilat2026clip} & 73.20 & 76.06 & 78.18 & 80.55 & 82.97 \\ & Sparse Optimization (SO) \citep{mrabah2025sparsity} & 73.80 & 76.60 & 78.90 & --- & --- \\ & 2SFS (LoRA) \citep{farina2025rethinking} & 73.40 & 76.10 & 78.50 & 80.70 & 83.60 \\ & ADK (CLIP-LoRA + LLM) \citep{lee2025auxiliary} & \textbf{73.90} & \textbf{76.90} & \textbf{79.40} & \textbf{81.80} & \textbf{84.00} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours. No Text BP)} & \underline{73.29} & \underline{76.28} & \underline{79.13} & \underline{81.43} & \underline{83.99} \\ \midrule \multirow{4}{*}{\textbf{5-Dataset Mean}\footnotemark} & CLIP-LoRA \citep{zanella2024low} & 79.16 & --- & 85.72 & --- & 90.18 \\ & FMLoRA (2  BP) \citep{deng2026efficiently} & 79.52 & --- & \underline{87.86} & --- & \underline{90.66} \\ & EFMLoRA (1  BP) \citep{deng2026efficiently} & 80.12 & --- & 86.66 & --- & 89.94 \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Ours. No Text BP)} & \textbf{81.12} & \textbf{84.34} & \textbf{87.89} & \textbf{90.08} & \textbf{91.02} \\ \bottomrule \end{tabular}} \end{table} \footnotetext{Evaluated on the exact 5 benchmarks reported by \citet{deng2026efficiently}: EuroSAT. Oxford-Pets. Oxford Flowers 102. Caltech-101. and DTD.}. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:157, 28 words, 4 clauses)  [Script] |
| --- | Minor | (a) 11-dataset macro-average accuracy across 1 to 16 shots against CLIP-LoRA \citep{zanella2024low}, CLIP-SVD \citep{koleilat2026clip}, Sparse Optimization (SO) \citep{mrabah2025sparsity}, 2SFS \citep{farina2025rethinking}, and ADK \citep{lee2025auxiliary}. |
| --- | Minor | (a) 11-dataset macro-average accuracy across 1 to 16 shots against CLIP-LoRA \citep{zanella2024low}. CLIP-SVD \citep{koleilat2026clip}. Sparse Optimization (SO) \citep{mrabah2025sparsity}. 2SFS \citep{farina2025rethinking}. and ADK \citep{lee2025auxiliary}.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:161, 52 words, 6 clauses)  [Script] |
| --- | Minor | \paragraph{Analysis against Low-Rank, SVD, and Sparse Tuning.} As shown in \Cref{tab:competitors_2025_2026} and \Cref{fig:competitor_comparison}a, \method{} achieves   and   top-1 macro accuracy at 4- and 16-shot regimes, outperforming contemporary PEFT paradigms on the 11-dataset benchmark (e.g., CLIP-SVD at   and  ; 2SFS at   and  ) while strictly requiring zero text-encoder backpropagation. |
| --- | Minor | \paragraph{Analysis against Low-Rank. SVD. and Sparse Tuning.} As shown in \Cref{tab:competitors_2025_2026} and \Cref{fig:competitor_comparison}a. \method{} achieves   and   top-1 macro accuracy at 4- and 16-shot regimes. outperforming contemporary PEFT paradigms on the 11-dataset benchmark (e.g.. CLIP-SVD at   and  ; 2SFS at   and  ) while strictly requiring zero text-encoder backpropagation.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:161, 45 words, 5 clauses)  [Script] |
| --- | Minor | \method{} outperforms 2SFS (LoRA) at every shot count (+0.63 pp at 4-shot, +0.73 pp at 8-shot, +0.39 pp at 16-shot) in a single-stage, end-to-end AdamW loop, because our continuous cosine anchor   regularizes the classifier throughout training rather than freezing the backbone early. |
| --- | Minor | \method{} outperforms 2SFS (LoRA) at every shot count (+0.63 pp at 4-shot. +0.73 pp at 8-shot. +0.39 pp at 16-shot) in a single-stage. end-to-end AdamW loop. because our continuous cosine anchor   regularizes the classifier throughout training rather than freezing the backbone early.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:161, 59 words, 7 clauses)  [Script] |
| --- | Minor | \item \emph{vs.\ FMLoRA and EFMLoRA \citep{deng2026efficiently}:} On the 5-dataset benchmark evaluated in AAAI 2026 (\Cref{tab:competitors_2025_2026}, bottom block, and \Cref{fig:competitor_comparison}b), \method{} outperforms both FMLoRA and EFMLoRA at 1-shot (  vs.\   and  ), 4-shot (  vs.\   and  ), and 16-shot (  vs.\   and  ), demonstrating that structural asymmetry provides a stronger inductive bias for few-shot VLMs than optimizer-level SAM perturbations. |
| --- | Minor | \item \emph{vs.\ FMLoRA and EFMLoRA \citep{deng2026efficiently}:} On the 5-dataset benchmark evaluated in AAAI 2026 (\Cref{tab:competitors_2025_2026}. bottom block. and \Cref{fig:competitor_comparison}b). \method{} outperforms both FMLoRA and EFMLoRA at 1-shot (  vs.\   and  ). 4-shot (  vs.\   and  ). and 16-shot (  vs.\   and  ). demonstrating that structural asymmetry provides a stronger inductive bias for few-shot VLMs than optimizer-level SAM perturbations.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:180, 478 words, 0 clauses)  [Script] |
| --- | Minor | \resizebox{\textwidth}{!}{ \begin{tabular}{llccccccccc} \toprule \textbf{Dataset} & \textbf{Configuration} & \textbf{Towers} & \textbf{Crop} & \textbf{Res.\  } &   & \textbf{1-shot} & \textbf{2-shot} & \textbf{4-shot} & \textbf{8-shot} & \textbf{16-shot} \\ \midrule \multirow{5}{*}{\textbf{FGVC-Aircraft}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 30.20 & 33.20 & 37.90 & 45.70 & 54.70 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & 30.66 & 33.99 & 37.20 & 45.12 & 55.70 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & 27.84 & 31.92 & 35.93 & 41.91 & 48.44 \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & 31.12 & \textbf{35.37} & 39.76 & \textbf{47.51} & 58.24 \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & \textbf{31.13} & 35.15 & \textbf{39.83} & 47.50 & \textbf{59.10} \\ \midrule \multirow{5}{*}{\textbf{DTD}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 54.30 & 59.90 & 63.80 & 67.50 & 72.00 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & 55.73 & 62.47 & 65.37 & 70.06 & 73.84 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & 48.21 & 54.51 & 59.04 & 65.92 & 70.43 \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & \textbf{56.09} & \textbf{63.14} & \textbf{67.00} & \textbf{71.18} & \textbf{75.71} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & 55.99 & 62.88 & 66.47 & 70.49 & 74.00 \\ \midrule \multirow{4}{*}{\textbf{EuroSAT}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 72.30 & 82.70 & 84.90 & 89.70 & 92.10 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & \textbf{79.41} & 80.42 & 88.70 & 90.21 & 92.00 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & --- & --- & --- & --- & --- \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & 79.28 & 81.74 & \textbf{90.15} & 91.00 & 93.10 \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & 79.35 & \textbf{82.85} & 90.03 & \textbf{91.52} & \textbf{93.13} \\ \midrule \multirow{5}{*}{\textbf{Oxford Flowers}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 83.20 & 89.80 & 93.70 & 96.30 & 98.00 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & 84.72 & 91.07 & 94.34 & 96.63 & 98.09 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & 73.04 & 79.62 & 86.83 & 92.68 & 96.10 \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & \textbf{85.22} & \textbf{91.35} & \textbf{94.68} & \textbf{97.27} & \textbf{98.32} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & 85.03 & 90.84 & 94.05 & 96.10 & 97.43 \\ \bottomrule \end{tabular}} \end{table} |
| --- | Minor | \resizebox{\textwidth}{!}{ \begin{tabular}{llccccccccc} \toprule \textbf{Dataset} & \textbf{Configuration} & \textbf{Towers} & \textbf{Crop} & \textbf{Res.\  } &   & \textbf{1-shot} & \textbf{2-shot} & \textbf{4-shot} & \textbf{8-shot} & \textbf{16-shot} \\ \midrule \multirow{5}{*}{\textbf{FGVC-Aircraft}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 30.20 & 33.20 & 37.90 & 45.70 & 54.70 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & 30.66 & 33.99 & 37.20 & 45.12 & 55.70 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & 27.84 & 31.92 & 35.93 & 41.91 & 48.44 \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & 31.12 & \textbf{35.37} & 39.76 & \textbf{47.51} & 58.24 \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & \textbf{31.13} & 35.15 & \textbf{39.83} & 47.50 & \textbf{59.10} \\ \midrule \multirow{5}{*}{\textbf{DTD}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 54.30 & 59.90 & 63.80 & 67.50 & 72.00 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & 55.73 & 62.47 & 65.37 & 70.06 & 73.84 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & 48.21 & 54.51 & 59.04 & 65.92 & 70.43 \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & \textbf{56.09} & \textbf{63.14} & \textbf{67.00} & \textbf{71.18} & \textbf{75.71} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & 55.99 & 62.88 & 66.47 & 70.49 & 74.00 \\ \midrule \multirow{4}{*}{\textbf{EuroSAT}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 72.30 & 82.70 & 84.90 & 89.70 & 92.10 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & \textbf{79.41} & 80.42 & 88.70 & 90.21 & 92.00 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & --- & --- & --- & --- & --- \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & 79.28 & 81.74 & \textbf{90.15} & 91.00 & 93.10 \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & 79.35 & \textbf{82.85} & 90.03 & \textbf{91.52} & \textbf{93.13} \\ \midrule \multirow{5}{*}{\textbf{Oxford Flowers}} & CLIP-LoRA (Lit.) \citep{zanella2024low} & Vis+Txt & 0.08 & No & --- & 83.20 & 89.80 & 93.70 & 96.30 & 98.00 \\ & \method{} (Literature Crop) & Vis & 0.08 & Yes & 10.0 & 84.72 & 91.07 & 94.34 & 96.63 & 98.09 \\ \cmidrule(lr){2-11} & Vision-LoRA Only (Frozen ZS Text) & Vis & 0.50 & No & --- & 73.04 & 79.62 & 86.83 & 92.68 & 96.10 \\ & \method{} w/o Anchor (TaskRes+LoRA) & Vis & 0.50 & Yes & 0.0 & \textbf{85.22} & \textbf{91.35} & \textbf{94.68} & \textbf{97.27} & \textbf{98.32} \\ \rowcolor{bestgreen!50} & \textbf{\method{} (Full)} & Vis & 0.50 & Yes & 10.0 & 85.03 & 90.84 & 94.05 & 96.10 & 97.43 \\ \bottomrule \end{tabular}} \end{table} |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:224, 74 words, 4 clauses)  [Script] |
| --- | Minor | \paragraph{(a) Partial Component Ablation.} The bottom three rows of each block in \Cref{tab:ablation_decoupling} (visualized in \Cref{fig:ablation_decoupling}) trace a controlled component progression under identical augmentation (\texttt{Crop 0.5}, same color jitter and noise): \begin{enumerate} \item \emph{Vision-LoRA Only (frozen zero-shot text prototypes  ):} Adapting only the vision encoder while keeping the text classifier completely fixed underperforms by a wide margin (  on 16-shot FGVC-Aircraft,   on 16-shot DTD,   on 1-shot Flowers). |
| --- | Minor | \paragraph{(a) Partial Component Ablation.} The bottom three rows of each block in \Cref{tab:ablation_decoupling} (visualized in \Cref{fig:ablation_decoupling}) trace a controlled component progression under identical augmentation (\texttt{Crop 0.5}. same color jitter and noise): \begin{enumerate} \item \emph{Vision-LoRA Only (frozen zero-shot text prototypes  ):} Adapting only the vision encoder while keeping the text classifier completely fixed underperforms by a wide margin (  on 16-shot FGVC-Aircraft. on 16-shot DTD. on 1-shot Flowers).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:224, 74 words, 6 clauses)  [Script] |
| --- | Minor | (Note: because this row uses \texttt{--encoder vision} under Crop 0.5 whereas published CLIP-LoRA adapts both towers under Crop 0.08, their difference reflects both removing text adaptation and changing crop scale.) \item \emph{Adding Feature-Space Residuals ( , TaskRes+LoRA):} Introducing the   learnable residual   yields a large gain over Vision-LoRA Only across all tested datasets: +9.80 pp on 16-shot FGVC-Aircraft ( ), +5.28 pp on 16-shot DTD ( ), and +12.18 pp on 1-shot Flowers ( ). |
| --- | Minor | (Note: because this row uses \texttt{--encoder vision} under Crop 0.5 whereas published CLIP-LoRA adapts both towers under Crop 0.08. their difference reflects both removing text adaptation and changing crop scale.) \item \emph{Adding Feature-Space Residuals (. TaskRes+LoRA):} Introducing the   learnable residual   yields a large gain over Vision-LoRA Only across all tested datasets: +9.80 pp on 16-shot FGVC-Aircraft ( ). +5.28 pp on 16-shot DTD ( ). and +12.18 pp on 1-shot Flowers ( ).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:232, 42 words, 4 clauses)  [Script] |
| --- | Minor | Under identical   cropping, \method{} still improves over published CLIP-LoRA across all four datasets:   vs.\   (+1.00 pp) on 16-shot FGVC-Aircraft,   vs.\   (+1.84 pp) on 16-shot DTD,   vs.\   (+7.11 pp) on 1-shot EuroSAT, and   vs.\   on 16-shot Flowers (  vs.\   at 1-shot). |
| --- | Minor | Under identical   cropping. \method{} still improves over published CLIP-LoRA across all four datasets:   vs.\   (+1.00 pp) on 16-shot FGVC-Aircraft. vs.\   (+1.84 pp) on 16-shot DTD. vs.\   (+7.11 pp) on 1-shot EuroSAT. and   vs.\   on 16-shot Flowers (  vs.\   at 1-shot).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:246, 299 words, 0 clauses)  [Script] |
| --- | Minor | \footnotesize \begin{tabularx}{\textwidth}{ll *{5}{>{\centering\arraybackslash}X}} \toprule \textbf{Dataset} & \textbf{Anchor Weight  } & \textbf{1-shot} & \textbf{2-shot} & \textbf{4-shot} & \textbf{8-shot} & \textbf{16-shot} \\ \midrule \multirow{5}{*}{\textbf{FGVC-Aircraft}} &   (No Anchor) & 31.12 & 35.37 & 39.76 & 47.51 & 58.24 \\ &   & 31.13 & \textbf{35.41} & 39.71 & 47.51 & 58.48 \\ &   & 31.09 & 35.34 & 39.71 & \textbf{47.52} & 58.47 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 31.13 & 35.15 & \textbf{39.83} & 47.50 & \textbf{59.10} \\ &   & \textbf{31.19} & 35.31 & 39.79 & 47.48 & 58.66 \\ \midrule \multirow{5}{*}{\textbf{DTD}} &   (No Anchor) & 56.09 & \textbf{63.14} & 67.00 & 71.18 & \textbf{75.71} \\ &   & \textbf{56.11} & 63.10 & \textbf{67.02} & \textbf{71.34} & 75.59 \\ &   & 56.03 & 62.83 & 66.94 & 70.92 & 74.72 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 55.99 & 62.88 & 66.47 & 70.49 & 74.00 \\ &   & 56.05 & 62.81 & 65.92 & 70.09 & 74.00 \\ \midrule \multirow{5}{*}{\textbf{EuroSAT}} &   (No Anchor) & 79.28 & 81.74 & \textbf{90.15} & 91.00 & 93.10 \\ &   & 79.29 & 81.99 & 90.11 & 91.30 & \textbf{93.62} \\ &   & 79.29 & 82.31 & 90.02 & 91.47 & 93.48 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 79.35 & 82.85 & 90.03 & 91.52 & 93.13 \\ &   & \textbf{79.44} & \textbf{83.19} & 89.84 & \textbf{91.56} & 93.12 \\ \midrule \multirow{5}{*}{\textbf{Oxford Flowers}} &   (No Anchor) & \textbf{85.22} & \textbf{91.35} & \textbf{94.68} & \textbf{97.27} & \textbf{98.32} \\ &   & 85.21 & 91.15 & 94.63 & 97.06 & 98.20 \\ &   & 85.13 & 91.00 & 94.42 & 96.78 & 97.75 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 85.03 & 90.84 & 94.05 & 96.10 & 97.43 \\ &   & 84.95 & 90.53 & 93.69 & 95.83 & 97.20 \\ \bottomrule \end{tabularx} \end{table} |
| --- | Minor | \footnotesize \begin{tabularx}{\textwidth}{ll *{5}{>{\centering\arraybackslash}X}} \toprule \textbf{Dataset} & \textbf{Anchor Weight  } & \textbf{1-shot} & \textbf{2-shot} & \textbf{4-shot} & \textbf{8-shot} & \textbf{16-shot} \\ \midrule \multirow{5}{*}{\textbf{FGVC-Aircraft}} &   (No Anchor) & 31.12 & 35.37 & 39.76 & 47.51 & 58.24 \\ &   & 31.13 & \textbf{35.41} & 39.71 & 47.51 & 58.48 \\ &   & 31.09 & 35.34 & 39.71 & \textbf{47.52} & 58.47 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 31.13 & 35.15 & \textbf{39.83} & 47.50 & \textbf{59.10} \\ &   & \textbf{31.19} & 35.31 & 39.79 & 47.48 & 58.66 \\ \midrule \multirow{5}{*}{\textbf{DTD}} &   (No Anchor) & 56.09 & \textbf{63.14} & 67.00 & 71.18 & \textbf{75.71} \\ &   & \textbf{56.11} & 63.10 & \textbf{67.02} & \textbf{71.34} & 75.59 \\ &   & 56.03 & 62.83 & 66.94 & 70.92 & 74.72 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 55.99 & 62.88 & 66.47 & 70.49 & 74.00 \\ &   & 56.05 & 62.81 & 65.92 & 70.09 & 74.00 \\ \midrule \multirow{5}{*}{\textbf{EuroSAT}} &   (No Anchor) & 79.28 & 81.74 & \textbf{90.15} & 91.00 & 93.10 \\ &   & 79.29 & 81.99 & 90.11 & 91.30 & \textbf{93.62} \\ &   & 79.29 & 82.31 & 90.02 & 91.47 & 93.48 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 79.35 & 82.85 & 90.03 & 91.52 & 93.13 \\ &   & \textbf{79.44} & \textbf{83.19} & 89.84 & \textbf{91.56} & 93.12 \\ \midrule \multirow{5}{*}{\textbf{Oxford Flowers}} &   (No Anchor) & \textbf{85.22} & \textbf{91.35} & \textbf{94.68} & \textbf{97.27} & \textbf{98.32} \\ &   & 85.21 & 91.15 & 94.63 & 97.06 & 98.20 \\ &   & 85.13 & 91.00 & 94.42 & 96.78 & 97.75 \\ \rowcolor{bestgreen!50} & \textbf{  (Default)} & 85.03 & 90.84 & 94.05 & 96.10 & 97.43 \\ &   & 84.95 & 90.53 & 93.69 & 95.83 & 97.20 \\ \bottomrule \end{tabularx} \end{table} |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_experiments.tex:305, 125 words, 0 clauses)  [Script] |
| --- | Minor | \resizebox{\textwidth}{!}{ \begin{tabular}{lccccccc} \toprule \textbf{Method / Dataset Group} & \textbf{Vision LoRA} & \textbf{Text Side} & \textbf{Total Trainable} & \textbf{Text Encoder} & \multicolumn{3}{c}{\textbf{Mean Train Time (\method{})}} \\ \cmidrule(lr){6-8} & \textbf{Params} & \textbf{Params} & \textbf{Params} & \textbf{Backprop?} & \textbf{1-shot} & \textbf{4-shot} & \textbf{16-shot} \\ \midrule CLIP-LoRA~\citep{zanella2024low} (All  ) &   &   (LoRA) &   & Yes (Every Step) & --- & --- & --- \\ \midrule \method{}: EuroSAT ( ) &   &   ( ) &   ( ) & \textbf{No (0 Steps)} & 2.5m & 9.8m & 35.4m \\ \method{}: Pets / DTD ( ) &   &   &   & \textbf{No (0 Steps)} & 2.4m & 8.1m & 24.0m \\ \method{}:   (5 Datasets) &   &   &   & \textbf{No (0 Steps)} & 2.1m & 7.2m & 24.6m \\ \method{}: Cars / SUN ( ) &   &   &   & \textbf{No (0 Steps)} & 2.5m & 8.2m & 30.6m \\ \method{}: ImageNet-1k ( ) &   &   ( ) &   & \textbf{No (0 Steps)} & 1.5m & 5.7m & 22.5m \\ \bottomrule \end{tabular}} \end{table} |
| --- | Minor | \resizebox{\textwidth}{!}{ \begin{tabular}{lccccccc} \toprule \textbf{Method / Dataset Group} & \textbf{Vision LoRA} & \textbf{Text Side} & \textbf{Total Trainable} & \textbf{Text Encoder} & \multicolumn{3}{c}{\textbf{Mean Train Time (\method{})}} \\ \cmidrule(lr){6-8} & \textbf{Params} & \textbf{Params} & \textbf{Params} & \textbf{Backprop?} & \textbf{1-shot} & \textbf{4-shot} & \textbf{16-shot} \\ \midrule CLIP-LoRA~\citep{zanella2024low} (All  ) &   &   (LoRA) &   & Yes (Every Step) & --- & --- & --- \\ \midrule \method{}: EuroSAT ( ) &   &   ( ) &   ( ) & \textbf{No (0 Steps)} & 2.5m & 9.8m & 35.4m \\ \method{}: Pets / DTD ( ) &   &   &   & \textbf{No (0 Steps)} & 2.4m & 8.1m & 24.0m \\ \method{}:   (5 Datasets) &   &   &   & \textbf{No (0 Steps)} & 2.1m & 7.2m & 24.6m \\ \method{}: Cars / SUN ( ) &   &   &   & \textbf{No (0 Steps)} & 2.5m & 8.2m & 30.6m \\ \method{}: ImageNet-1k ( ) &   &   ( ) &   & \textbf{No (0 Steps)} & 1.5m & 5.7m & 22.5m \\ \bottomrule \end{tabular}} \end{table} |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_limitations.tex:4, 29 words, 4 clauses)  [Script] |
| --- | Minor | While \method{} consistently matches or outperforms published CLIP-LoRA and contemporary 2025--2026 PEFT baselines across the 11-dataset benchmark suite, several architectural extensions, generalization questions, and domain boundaries warrant thorough investigation. |
| --- | Minor | While \method{} consistently matches or outperforms published CLIP-LoRA and contemporary 2025--2026 PEFT baselines across the 11-dataset benchmark suite. several architectural extensions. generalization questions. and domain boundaries warrant thorough investigation.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_limitations.tex:6, 91 words, 9 clauses)  [Script] |
| --- | Minor | In preliminary investigations on fine-grained biomedical benchmarks, we observe that \method{} excels under extreme distribution shifts: on colorectal histopathology (\textbf{PathMNIST}, 9 classes), \method{} jumps from a   zero-shot baseline to \textbf{87.93\%} at 16-shot (+8.88 pp over CVPR 2025 BiomedCoOp and +7.50 pp over Tip-Adapter-F); on peripheral blood cell microscopy (\textbf{BloodMNIST}, 8 classes), it climbs from   to \textbf{85.77\%} at 16-shot (+75.54 pp gain); and on dermatoscopic skin lesions (\textbf{HAM10000}, 7 classes), it rises from   to \textbf{57.68\%} at 16-shot, reaching   at 32-shot. |
| --- | Minor | In preliminary investigations on fine-grained biomedical benchmarks. we observe that \method{} excels under extreme distribution shifts: on colorectal histopathology (\textbf{PathMNIST}. 9 classes). \method{} jumps from a   zero-shot baseline to \textbf{87.93\%} at 16-shot (+8.88 pp over CVPR 2025 BiomedCoOp and +7.50 pp over Tip-Adapter-F); on peripheral blood cell microscopy (\textbf{BloodMNIST}. 8 classes). it climbs from   to \textbf{85.77\%} at 16-shot (+75.54 pp gain); and on dermatoscopic skin lesions (\textbf{HAM10000}. 7 classes). it rises from   to \textbf{57.68\%} at 16-shot. reaching   at 32-shot.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_limitations.tex:19, 36 words, 4 clauses)  [Script] |
| --- | Minor | However, our sensitivity analysis (\Cref{tab:ablation_lambda}) reveals that strong anchoring is most critical in ultra-low-shot regimes ( ) to prevent erratic prototype collapse, whereas higher-shot regimes ( ) benefit from slightly greater optimization freedom to fit complex visual distributions. |
| --- | Minor | However. our sensitivity analysis (\Cref{tab:ablation_lambda}) reveals that strong anchoring is most critical in ultra-low-shot regimes ( ) to prevent erratic prototype collapse. whereas higher-shot regimes ( ) benefit from slightly greater optimization freedom to fit complex visual distributions.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_limitations.tex:23, 41 words, 5 clauses)  [Script] |
| --- | Minor | \lambda_{\mathrm{kg}}(N) = \frac{\lambda_0}{\sqrt{N}}, \quad \text{with } \lambda_0 \approx 10.0, \end{equation} which automatically provides rigid semantic trust-region regularization at 1-shot ( ) while smoothly decaying to   at 16-shot and   at 32-shot, eliminating manual hyperparameter adjustments across regimes. |
| --- | Minor | \lambda_{\mathrm{kg}}(N) = \frac{\lambda_0}{\sqrt{N}}. \quad \text{with } \lambda_0 \approx 10.0. \end{equation} which automatically provides rigid semantic trust-region regularization at 1-shot ( ) while smoothly decaying to   at 16-shot and   at 32-shot. eliminating manual hyperparameter adjustments across regimes.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_limitations.tex:27, 43 words, 5 clauses)  [Script] |
| --- | Minor | Evaluating our 16-shot ImageNet-1k checkpoints directly across the four standard out-of-distribution suites—\textbf{ImageNet-V2}, \textbf{ImageNet-Sketch}, \textbf{ImageNet-A}, and \textbf{ImageNet-R}—without any parameter retraining will determine whether asymmetric vision-only adaptation preserves CLIP's renowned robustness against natural corruptions, artistic renditions, and adversarial textures. |
| --- | Minor | Evaluating our 16-shot ImageNet-1k checkpoints directly across the four standard out-of-distribution suites—\textbf{ImageNet-V2}. \textbf{ImageNet-Sketch}. \textbf{ImageNet-A}. and \textbf{ImageNet-R}—without any parameter retraining will determine whether asymmetric vision-only adaptation preserves CLIP's renowned robustness against natural corruptions. artistic renditions. and adversarial textures.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_limitations.tex:30, 40 words, 4 clauses)  [Script] |
| --- | Minor | \paragraph{Multi-Template and LLM Knowledge Anchoring.} Finally, while \method{} relies on simple hand-crafted prompt templates, recent studies such as CuPL \citep{pratt2023does} and ADK \citep{lee2025auxiliary} demonstrate that ensembling descriptive text prompts generated by large language models enriches category representation. |
| --- | Minor | \paragraph{Multi-Template and LLM Knowledge Anchoring.} Finally. while \method{} relies on simple hand-crafted prompt templates. recent studies such as CuPL \citep{pratt2023does} and ADK \citep{lee2025auxiliary} demonstrate that ensembling descriptive text prompts generated by large language models enriches category representation.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_conclusion.tex:4, 45 words, 7 clauses)  [Script] |
| --- | Minor | In summary, we present an asymmetric adaptation strategy for few-shot vision--language transfer, \textbf{Anchored Residual LoRA (\method{})}, that confines low-rank weight updates (  on  ) to the vision transformer while replacing text-encoder backpropagation with precomputed zero-shot class embeddings, learnable feature-space residuals, and a knowledge-guided cosine consistency anchor ( ). |
| --- | Minor | In summary. we present an asymmetric adaptation strategy for few-shot vision--language transfer. \textbf{Anchored Residual LoRA (\method{})}. that confines low-rank weight updates (  on  ) to the vision transformer while replacing text-encoder backpropagation with precomputed zero-shot class embeddings. learnable feature-space residuals. and a knowledge-guided cosine consistency anchor ( ).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_conclusion.tex:4, 80 words, 5 clauses)  [Script] |
| --- | Minor | Our experimental findings show that across the 11-dataset benchmark suite on ViT-B/16 under the exact same   iteration budget and a single fixed hyperparameter configuration, \method{} consistently improves over published CLIP-LoRA at every shot count on the 11-dataset macro average (+0.79 to +1.69 pp across 1--16 shots, reaching 86.14\% at 32 shots), resolves the low-shot accuracy degradation of unregularized LoRA on Food-101 and Oxford-Pets, and achieves large gains on visually distant tasks such as EuroSAT and FGVC-Aircraft. |
| --- | Minor | Our experimental findings show that across the 11-dataset benchmark suite on ViT-B/16 under the exact same   iteration budget and a single fixed hyperparameter configuration. \method{} consistently improves over published CLIP-LoRA at every shot count on the 11-dataset macro average (+0.79 to +1.69 pp across 1--16 shots. reaching 86.14\% at 32 shots). resolves the low-shot accuracy degradation of unregularized LoRA on Food-101 and Oxford-Pets. and achieves large gains on visually distant tasks such as EuroSAT and FGVC-Aircraft.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_conclusion.tex:4, 34 words, 6 clauses)  [Script] |
| --- | Minor | Furthermore, head-to-head comparisons against contemporary 2025--2026 PEFT paradigms confirm that \method{} consistently matches or outperforms SVD tuning (CLIP-SVD), sparse optimization (SO), two-stage adaptation (2SFS), and sharpness-aware LoRA (FMLoRA/EFMLoRA) while requiring zero text-encoder backpropagation. |
| --- | Minor | Furthermore. head-to-head comparisons against contemporary 2025--2026 PEFT paradigms confirm that \method{} consistently matches or outperforms SVD tuning (CLIP-SVD). sparse optimization (SO). two-stage adaptation (2SFS). and sharpness-aware LoRA (FMLoRA/EFMLoRA) while requiring zero text-encoder backpropagation.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (sec_conclusion.tex:4, 29 words, 5 clauses)  [Script] |
| --- | Minor | Finally, we formulate an actionable research roadmap spanning extreme biomedical domain shifts, cross-dataset catastrophic forgetting matrices, base-to-novel generalization, adaptive trust-region schedules, and zero-overhead LLM knowledge anchoring (\Cref{sec:limitations}). |
| --- | Minor | Finally. we formulate an actionable research roadmap spanning extreme biomedical domain shifts. cross-dataset catastrophic forgetting matrices. base-to-novel generalization. adaptive trust-region schedules. and zero-overhead LLM knowledge anchoring (\Cref{sec:limitations}).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (main.tex:60, 61 words, 5 clauses)  [Script] |
| --- | Minor | However, conventional bilateral adaptation strategies that fine-tune both visual and textual branches introduce critical limitations in the text encoder: backpropagating through deep text transformers over static class prompts incurs redundant computational overhead, while unconstrained optimization on scarce support samples causes class prototypes to drift from the pretrained semantic geometry, leading to accuracy degradation below zero-shot baselines on datasets such as Food-101. |
| --- | Minor | However. conventional bilateral adaptation strategies that fine-tune both visual and textual branches introduce critical limitations in the text encoder: backpropagating through deep text transformers over static class prompts incurs redundant computational overhead. while unconstrained optimization on scarce support samples causes class prototypes to drift from the pretrained semantic geometry. leading to accuracy degradation below zero-shot baselines on datasets such as Food-101.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (main.tex:60, 35 words, 5 clauses)  [Script] |
| --- | Minor | To address these bottlenecks, we propose an asymmetric adaptation framework, \textbf{Anchored Residual LoRA (\method{})}, grounded in the principle that few-shot domain shifts are predominantly visual whereas the textual branch requires only bounded feature-space calibration. |
| --- | Minor | To address these bottlenecks. we propose an asymmetric adaptation framework. \textbf{Anchored Residual LoRA (\method{})}. grounded in the principle that few-shot domain shifts are predominantly visual whereas the textual branch requires only bounded feature-space calibration.. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |
| --- | Minor | SENTENCE (main.tex:60, 84 words, 12 clauses)  [Script] |
| --- | Minor | Evaluated across the 11-dataset benchmark suite on ViT-B/16 under a single hyperparameter configuration and the same   iteration budget as CLIP-LoRA, \method{} improves 11-dataset macro-average accuracy at 1, 2, 4, 8, and 16 shots by +0.79, +0.83, +1.69, +1.18, and +1.03 percentage points, respectively (reaching 86.14\% at 32 shots), while resolving early-shot degradation on Food-101 (+3.38 pp at 4-shot) and yielding large gains on EuroSAT (+7.05 pp at 1-shot) and FGVC-Aircraft (+4.40 pp at 16-shot). |
| --- | Minor | Evaluated across the 11-dataset benchmark suite on ViT-B/16 under a single hyperparameter configuration and the same   iteration budget as CLIP-LoRA. \method{} improves 11-dataset macro-average accuracy at 1. 2. 4. 8. and 16 shots by +0.79. +0.83. +1.69. +1.18. and +1.03 percentage points. respectively (reaching 86.14\% at 32 shots). while resolving early-shot degradation on Food-101 (+3.38 pp at 4-shot) and yielding large gains on EuroSAT (+7.05 pp at 1-shot) and FGVC-Aircraft (+4.40 pp at 16-shot).. |
| --- | Minor | Sentence exceeds complexity threshold, split for readability. Applying the split needs --strength moderate or higher. |
| --- | Minor | none (split proposal only; source not rewritten) |
| --- | Minor | none |
| --- | Minor | Check: NEEDS-LLM |
| --- | Minor | Flags:    not-assessed |

## Decision Signals

- **Committee Score**: 6.8/10
- **Editor Verdict**: Pass to Review
- **Reviewer Recommendation**: Major Revision
- **Issue Bundle**: 1 major / 1 moderate / 0 minor

## Revision Roadmap

### Priority 1 --- Must Address (Blocking)

- [ ] Abstract and conclusion claims need explicit evidence traceability ([LLM]; abstract)

### Priority 2 --- Strongly Recommended

- [ ] Comparison protocol should make fairness assumptions explicit ([LLM]; results)
