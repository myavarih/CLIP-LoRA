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