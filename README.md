# Diffusion is Not Forgetful: Membership Inference in Language Diffusion Models

## Dataset
Dataset is available in `./data/wikibook.jsonl` and `./data/wikipedia.jsonl`

## Code
### Diffusion-aligned Salient Token Selection

Run the following code:

```
python embedding_word_importance.py \
    --input <path-to-your-dataset> \
    --output <path-to-your-processed-dataset> \
    --model <path-to-your-proxy-model>
python synonym_perturb.py \
  --input <path-to-your-dataset> \
  --output <path-to-your-processed-dataset>
```

### Diffusion-aware Membership Signal Modeling & Capability-adaptive Membership Inference

Run the following code:

```
# gray-box setting
python dl-mia-gray.py \
    --model_name <path-to-your-dlm> \
    --data_path <path-to-your-processed-dataset>

# black-box setting
python dl-mia-black.py \
    --model_name <path-to-your-dlm> \
    --data_path <path-to-your-processed-dataset>
```