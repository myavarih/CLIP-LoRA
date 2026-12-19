# Learnings Log

## [LRN-001] eval.image_accumulation_policy
- **Pattern-Key**: `eval.large_dataset_memory`
- **Category**: `best_practice`
- **Insight**: In evaluation loops where downstream visualization tasks (e.g. EigenCAM, sample prediction grids) only inspect a fixed small batch of samples (e.g. 20 samples), never accumulate raw input images (`all_images.append(images.cpu())`) for the entire dataset into memory. Large evaluation benchmarks (Food-101 with 25k images, ImageNet with 50k images) will crash host RAM during concatenation. Instead, cap accumulated visualization images to a constant buffer (e.g. 50 images) while calculating evaluation predictions, targets, and confusion matrices over compact 1D int64/float32 metric tensors.

## [LRN-20261105-01] best_practice

**Logged**: 2026-11-05T14:29:30+03:30
**Priority**: medium
**Status**: resolved
**Area**: docs

### Summary
Automated LaTeX manuscript auditing (`paper-audit` and `latex-paper-en`) requires vector PDF figures, zero unused BibTeX keys, explicit comparator prepositions (`over`, `against`, `versus`, `compared with`) on experimental claim sentences, and post-equation `where` definitions within 3 lines of `\end{equation}`.

### Details
When auditing LaTeX papers with `paper-audit` (`audit.py --mode quick-audit`):
1. Exporting matplotlib figures as `.pdf` alongside `.png` and referencing `.pdf` in `\includegraphics` eliminates DPI/raster warnings in `check_figures.py`.
2. `analyze_experiment.py` flags any sentence containing claim verbs (`outperform`, `improve`, `gain`) as `P1 Major` (`Performance claim lacks an explicit baseline or comparator`) unless it also contains a comparator preposition (`over`, `against`, `vs.`, `than`, `compared with`) and avoids claim nouns like `Gains` inside `\paragraph{...}` headings.
3. `analyze_logic.py` checks that the Abstract, Introduction contributions, and Conclusion all include explicit contribution markers (`we present`, `we propose`, `we introduce`, `contribution`) and that display equations are followed within 3 lines by a `where ...` variable definition clause.

### Suggested Action
Run `python3 -B ~/.agents/skills/paper-audit/scripts/audit.py paper/main.tex --mode quick-audit` after manuscript edits to verify `0` Critical and `0` Major issues.

### Metadata
- Source: user_feedback
- Related Files: paper/main.tex, paper/sec_experiments.tex, paper/sec_method.tex, paper/generate_paper_figures.py
- Tags: latex, paper-audit, verification, academic-writing
- Pattern-Key: docs.paper-audit-compliance
- Recurrence-Count: 1
- First-Seen: 2026-11-05
- Last-Seen: 2026-11-05

---
