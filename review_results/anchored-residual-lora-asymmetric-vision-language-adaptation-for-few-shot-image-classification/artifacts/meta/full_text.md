article
arxiv
inputenc 
fontenc 
hyperref 
url 
booktabs 
amsfonts 
amsmath 
amssymb 
nicefrac 
microtype 
cleveref 
graphicx
natbib
doi
multirow
tabularx
colortbl
xcolor
tikz
shapes.geometric, arrows.meta, positioning, calc, fit, backgrounds
ARL
bestgreenHTMLC8E6C9
lightgraycellHTMLF5F5F5
arlblueHTML1A237E
Anchored Residual LoRA: Asymmetric Vision--Language Adaptation for Few-Shot Image Classification
 -2.5em
: Asymmetric Vision--Language Adaptation for Few-Shot Image Classification
hidelinks,
pdftitle=Anchored Residual LoRA: Asymmetric Vision-Language Adaptation for Few-Shot Image Classification,
pdfsubject=cs.CV, cs.LG,
pdfauthor=Anonymous Draft,
pdfkeywords=Vision-Language Models, CLIP, Low-Rank Adaptation, Few-Shot Learning, Parameter-Efficient Fine-Tuning,
document
abstract
Parameter-efficient fine-tuning (PEFT) of vision--language models (VLMs) under few-shot data regimes requires adapting visual representations while preserving generalizable multimodal semantics. However, conventional bilateral adaptation strategies that fine-tune both visual and textual branches introduce critical limitations in the text encoder: backpropagating through deep text transformers over static class prompts incurs redundant computational overhead, while unconstrained optimization on scarce support samples causes class prototypes to drift from the pretrained semantic geometry, leading to accuracy degradation below zero-shot baselines on datasets such as Food-101. To address these bottlenecks, we propose an asymmetric adaptation framework, Anchored Residual LoRA (), grounded in the principle that few-shot domain shifts are predominantly visual whereas the textual branch requires only bounded feature-space calibration. applies rank- updates exclusively to the query, key, and value projections of the vision transformer while keeping the text transformer entirely frozen and excluded from the backward pass. On the text side, we precompute frozen zero-shot template embeddings once and learn per-class feature residuals constrained by a knowledge-guided cosine anchor (). Evaluated across the 11-dataset benchmark suite on ViT-B/16 under a single hyperparameter configuration and the same iteration budget as CLIP-LoRA, improves 11-dataset macro-average accuracy at 1, 2, 4, 8, and 16 shots by +0.79, +0.83, +1.69, +1.18, and +1.03 percentage points, respectively (reaching 86.14\% at 32 shots), while resolving early-shot degradation on Food-101 (+3.38 pp at 4-shot) and yielding large gains on EuroSAT (+7.05 pp at 1-shot) and FGVC-Aircraft (+4.40 pp at 16-shot). Therefore, pairing vision-only low-rank adaptation with anchored output-space residuals provides a faster, drift-resistant, and more accurate framework for few-shot vision--language transfer.
abstract
Vision--Language Models CLIP Low-Rank Adaptation Few-Shot Classification Asymmetric Adaptation
sec_intro
sec_related
sec_method
sec_experiments
sec_limitations
sec_conclusion
unsrtnat
references
sec_appendix
document