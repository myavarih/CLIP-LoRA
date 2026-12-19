# Paper Improvement Recommendations

## Overall Assessment

The paper has a credible empirical result and a potentially useful method, but the current narrative claims more than the experiments isolate. The strongest defensible contribution is:

> Deep text-transformer adaptation is not necessary to achieve competitive few-shot accuracy; precomputed text embeddings plus lightweight residuals can eliminate text-encoder backpropagation.

The current evidence does not yet establish that domain shift is predominantly visual, that anchoring prevents vision-representation drift, or that ARL is faster than CLIP-LoRA.

Overall, this is a promising paper that needs major revision.

## Improvements Without Additional Runs

### 1. Reframe the central contribution

Frame the contribution around **computational asymmetry**, rather than a predominantly visual domain-shift principle. Vision-only LoRA performs substantially worse, while adding text-side residuals produces large gains. The ablation therefore supports “deep text adaptation is unnecessary,” but not “text adaptation is mostly unnecessary.”

Relevant source: `paper/sec_experiments.tex`, beginning around line 224.

### 2. Present the anchor as a trade-off, not a decisively validated component

Across the four sensitivity datasets, `lambda_kg = 10` is generally not better than `lambda_kg = 0`, especially at 4–16 shots. The anchor's strongest motivating datasets—Food-101 and Oxford-Pets—are absent from the anchor ablation.

Until the anchor is tested directly on those datasets, describe it as a regularization trade-off rather than an essential or universally beneficial component.

### 3. Address test-set hyperparameter selection

The manuscript states that `lambda_kg = 10` was selected using test accuracy on four datasets (`paper/sec_experiments.tex`, around line 11). This is a serious methodological vulnerability.

Without new runs:

- Designate FGVC-Aircraft, DTD, EuroSAT, and Oxford Flowers as development datasets.
- Report the remaining seven datasets as a held-out analysis.
- State clearly that this is a retrospective exploratory analysis rather than a prospectively defined test.

From the existing artifacts, the approximate seven-dataset macro differences relative to published CLIP-LoRA are:

| Shots | ARL minus CLIP-LoRA |
|---:|---:|
| 1 | -0.40 pp |
| 2 | +0.43 pp |
| 4 | +1.21 pp |
| 8 | +0.93 pp |
| 16 | +0.65 pp |

This is more accurate than claiming consistent improvement at every shot on held-out data.

### 4. Correct the Food-101 interpretation

ARL obtains 85.21%, 85.79%, and 86.08% at 1, 2, and 4 shots, respectively, against the reported zero-shot value of 86.10%. It therefore does not fully resolve below-zero-shot degradation at those shot counts. It largely closes the gap and surpasses zero-shot performance from 8 shots onward.

The abstract, introduction, results, and conclusion should use this bounded interpretation consistently.

### 5. Recast imported-baseline comparisons

Replace “head-to-head comparison” with **cross-paper contextual comparison**. The contemporary baseline values were imported rather than reproduced under matched seeds, support sets, augmentations, implementations, and model-selection rules.

Remove unsupported causal interpretations such as:

- “because our continuous cosine anchor...”
- “demonstrating a stronger inductive bias”
- Mechanistic explanations for small cross-paper differences such as +0.09 or +0.23 percentage points

Relevant source: `paper/sec_experiments.tex`, beginning around line 161.

### 6. Remove the unsupported speed claim

The efficiency table reports ARL training times but no matched CLIP-LoRA time or memory measurements. Until such measurements exist, claim only that ARL:

- Eliminates text-encoder backpropagation
- Avoids recomputing trainable text-transformer representations at each step
- Changes the number of trainable parameters according to class count

Do not call it “faster” without a measured baseline.

Relevant source: `paper/sec_experiments.tex`, beginning around line 296.

### 7. Separate method gains from augmentation gains

The main configuration changes more than the adaptation architecture. It also uses a different crop range, a dataset-dependent vertical-flip policy, color jitter, Gaussian noise, and salt-and-pepper noise. The crop-only control does not isolate the complete augmentation bundle.

Without new runs, explicitly acknowledge this confounding factor and avoid attributing the entire gain to ARL's architecture.

### 8. Tighten the manuscript

- Shorten the abstract, which is currently dense and approximately 265 words.
- Move the full per-dataset table and most contemporary comparisons to the appendix.
- Consider using the architecture diagram as Figure 1. The current gain-bar teaser emphasizes a confounded cross-paper comparison.
- Replace the long “Future Roadmap” with the paper's actual limitations: test-set tuning, imported baselines, class-specific residuals, one backbone, and unmeasured drift.
- Move the biomedical results out of the limitations section unless their complete protocol, baselines, and variance are reported.
- Remove speculative future architectures and LLM-anchor discussion unless they are central to the submission.
- Reduce repetition of the same macro-average improvements across the abstract, introduction, results, and conclusion.

### 9. Temper the theoretical terminology

The method currently describes the cosine penalty as a “von Mises–Fisher prior” and a “trust region.” It is implemented as a soft cosine regularizer, not an enforced trust-region constraint.

Either provide a formal probabilistic derivation and an explicit constraint interpretation, or use the more precise phrase **cosine anchoring regularizer**.

Relevant source: `paper/sec_method.tex`, beginning around line 92.

### 10. Clarify the parameter-efficiency claim

ARL has fewer trainable parameters than CLIP-LoRA only when the class count is sufficiently small. For ImageNet-1k, the class-specific residual matrix makes ARL substantially larger in trainable-parameter count. Emphasize avoided transformer computation rather than implying universal parameter savings.

### 11. Avoid inferential claims unsupported by baseline uncertainty

The paper reports variance for ARL but generally only point estimates for imported baselines. Therefore, differences cannot be interpreted as statistically established improvements.

For context, the existing ARL macro averages across seeds have approximate 95% t-interval half-widths of 0.73, 0.57, 0.31, 0.14, and 0.15 percentage points at 1, 2, 4, 8, and 16 shots. These are descriptive estimates based on only three seeds and do not include baseline uncertainty.

## Recommended Additional Experiments

Assuming a generous compute budget, the following experiments are ordered by importance.

### Priority 1: Reproduce CLIP-LoRA under a matched protocol

Run ARL and dual-tower CLIP-LoRA in the same codebase with identical:

- Few-shot support subsets
- Random seeds
- Data augmentations
- Batch size and precision
- Optimizer and learning-rate schedule
- Training iterations
- Checkpoint-selection rule
- Test preprocessing

Use at least five paired seeds, and preferably ten, at 1, 4, and 16 shots across all 11 datasets. This is the single most important experiment for the paper.

### Priority 2: Run a clean factorial ablation

Under identical conditions, compare:

1. Zero-shot CLIP
2. Vision LoRA only
3. Feature-space residual classifier only
4. Vision LoRA plus residual classifier with `lambda_kg = 0`
5. Vision LoRA plus residual classifier with `lambda_kg = 10`
6. Dual-tower CLIP-LoRA
7. Optionally, dual-tower CLIP-LoRA plus anchoring

This experiment separates the effects of vision adaptation, text residuals, anchoring, and removal of text-transformer LoRA.

### Priority 3: Use a valid hyperparameter-selection protocol

Select `lambda_kg` using validation accuracy only, freeze it, and then evaluate the test sets. Strong options include:

- Selecting one global value on designated development datasets
- Leave-one-dataset-out hyperparameter selection
- Reporting validation-selected performance alongside a fixed prior-derived value

Do not choose the value using test accuracy from datasets included in the main result.

### Priority 4: Test the anchor on its motivating datasets

Run `lambda_kg` in `{0, 2, 5, 10, 15}` on Food-101 and Oxford-Pets using paired support subsets and seeds.

During training, log:

- Cosine similarity between adapted and zero-shot prototypes
- Residual-vector norms
- Accuracy over training
- Per-class prototype drift
- Calibration metrics, if practical

This would test whether anchoring actually limits drift and whether reduced drift predicts improved generalization.

### Priority 5: Benchmark efficiency directly

On the same GPU and software environment, compare ARL with CLIP-LoRA using:

- Median step time after warm-up
- End-to-end training time
- Peak allocated and reserved GPU memory
- Images or iterations per second
- Trainable parameters
- Optional FLOP estimates

Measure representative class counts such as `K = 10`, `100`, `397`, and `1000`. Separate model compute from data-loading and augmentation time.

### Priority 6: Evaluate base-to-novel generalization

The class-indexed residuals cannot directly produce adapted classifiers for unseen classes. Evaluate at least:

- Adapted prototypes for base classes plus zero-shot anchors for novel classes
- Harmonic mean of base and novel accuracy
- Retention of zero-shot performance on novel classes
- Comparisons with CLIP-LoRA, TaskRes, and KgCoOp

This is likely to be a central reviewer concern for a CLIP adaptation method.

### Priority 7: Isolate the augmentation contribution

Use a factorial or staged augmentation study comparing:

1. The original CLIP-LoRA augmentation
2. Crop lower bound changed from 0.08 to 0.5
3. Added color jitter
4. Added Gaussian and impulse noise
5. Added or removed vertical flipping
6. The complete ARL augmentation bundle

Run both ARL and reproduced CLIP-LoRA with the same augmentation configurations. This prevents preprocessing improvements from being mistaken for architectural gains.

### Priority 8: Add paired statistical analysis

Use identical support subsets for each method and report paired method differences. Recommended outputs include:

- Mean and confidence interval of paired differences
- Per-dataset win/loss counts
- A hierarchical or mixed-effects summary across datasets and seeds
- Correction or clear labeling when many per-dataset comparisons are made

Avoid declaring small differences meaningful solely because one point estimate is larger.

### Priority 9: Test robustness and scale

After completing the matched core evaluation, add:

- ImageNet to ImageNet-V2, ImageNet-Sketch, ImageNet-A, and ImageNet-R transfer
- At least one additional backbone, such as ViT-B/32 or ViT-L/14
- A bounded cross-dataset forgetting study
- Reproduced TaskRes, KgCoOp, and at least one recent strong PEFT baseline

### Lower-Priority Extensions

These should follow, not replace, the matched core experiments:

- Biomedical datasets
- Dynamic shot-dependent anchor schedules
- LLM-generated anchor descriptions
- A complete 11-by-11 forgetting matrix
- Additional custom agricultural datasets

## Recommended Paper Story After Revision

A stronger and more defensible story would be:

1. Dual-tower LoRA repeatedly recomputes and backpropagates through static class prompts.
2. Deep text-transformer adaptation can be replaced by inexpensive feature-space residuals.
3. This asymmetric design preserves or improves accuracy under a rigorously matched protocol while reducing text-side training computation.
4. Cosine anchoring provides a controllable stability–plasticity trade-off, particularly on high-zero-shot-accuracy datasets.
5. The method's limits are class-indexed residuals, class-count-dependent parameter scaling, and uncertain novel-class/OOD behavior.

This story is narrower than the present one, but it is more coherent, testable, and resistant to reviewer criticism.

