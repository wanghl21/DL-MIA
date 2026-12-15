# Towards Membership Inference on the Pretraining Data of Diffusion Language Models

Official repository for **DL-MIA**, accepted to **AAAI 2027**.

Yuanhong Huang, Huili Wang, Yufeng Ma, Yi Luo, and Tao Qi

## Overview

DL-MIA audits whether a text sample was part of a diffusion language model's pretraining data. The framework has three components, named as in the paper:

1. **Diffusion-aligned Positional Anchor Selection** identifies semantically informative positions to probe.
2. **Diffusion-aware Preference Dynamics Modeling** compares the model's preference for the original tokens over syntactically compatible alternatives across denoising steps.
3. **Capability-adaptive Membership Inference** uses token-level prediction scores in the gray-box setting and final generated text in the black-box setting.

The paper evaluates DL-MIA on LLaDA, LLaDA-2.0-Mini, and Dream using the Wikipedia and WikiBook benchmarks.

## Appendix

The [supplementary appendix](./appendix.pdf) provides experimental setup details, additional analyses, and an algorithm overview.

## Datasets

- [Wikipedia](./data/wikipedia.jsonl)
- [WikiBook](./data/wikibook.jsonl)

## Usage

### Prepare Candidate Alternatives and Score Anchors

Generate synonym candidates first, then score the candidate positions with a proxy embedding model. The paper uses BGE-M3 by default.

```bash
python synonym_perturb.py \
    --input data/wikipedia.jsonl \
    --output wikipedia-perturb.jsonl

python embedding_word_importance.py \
    --input wikipedia-perturb.jsonl \
    --output wikipedia-scored.jsonl \
    --model BAAI/bge-m3
```

### Run Gray-Box or Black-Box Inference

Pass the scored JSONL file to the corresponding script. Replace `path-to-your-dlm` with the target model path.

```bash
# gray-box setting
python dl-mia-gray.py \
    --model_name path-to-your-dlm \
    --data_path wikipedia-scored.jsonl \
    --output_path results/wikipedia-gray

# black-box setting
python dl-mia-black.py \
    --model_name path-to-your-dlm \
    --data_path wikipedia-scored.jsonl \
    --output_path results/wikipedia-black
```
