import json
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import torch
import argparse
import tqdm
import os
import pandas as pd
from sklearn.metrics import roc_auc_score
from typing import Dict, Any, List
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from pathlib import Path
import torch.nn.functional as F
import nltk
from nltk import pos_tag, word_tokenize
import random
from src.generate_util import generate_util
from concurrent.futures import ProcessPoolExecutor, as_completed


def _mia_worker(worker_rank: int, device_id: str, data_chunk, base_args_dict: dict):
    """Top-level worker function so it can be pickled by multiprocessing.

    Each worker loads its own model on the given GPU and processes a data chunk.
    """
    # reconstruct args namespace and set device
    local_args = argparse.Namespace(**base_args_dict)
    local_args.device = device_id

    if "TraDo" in local_args.model_name or 'LLaDA2.0' in local_args.model_name:
        model = AutoModelForCausalLM.from_pretrained(
            local_args.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(local_args.device).eval()
    else:
        model = AutoModel.from_pretrained(
            local_args.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(local_args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(local_args.model_name, trust_remote_code=True)

    if model.__class__.__name__ == 'LLaDAModelLM':
        mask_id = 126336
        mask_token = '<|mdm_mask|>'
    else:
        mask_id = tokenizer.mask_token_id
        mask_token = tokenizer.mask_token

    sub_results = []
    for data_entry in data_chunk:
        sub_results.append(mia_perturb(
            model=model,
            tokenizer=tokenizer,
            data=data_entry,
            args=local_args,
            mask_id=mask_id,
            mask_token=mask_token,
        ))
    return sub_results


def save_score_distributions(y_true: list, y_scores: list, save_dir: str) -> None:
    """Save distribution plots for y_scores across labels 0, 1 using PDF (KDE) line plots. If all values are identical or too few, plot a vertical line or point instead of KDE."""
    label_map = {
        0: 0,  # Human
        1: 1   # AIGT
    }
    color_map = {0: 'tab:blue', 1: 'tab:orange'}
    line_map = {0: 'solid', 1: 'dashed'}
    label_names = {0: 'non-member', 1: 'member'}
    # Gather data for each label
    score_data = {0: [], 1: []}
    for t, s in zip(y_true, y_scores):
        score_data[t].append(s)
    plt.figure(figsize=(7, 5))
    for label in [0, 1]:
        values = score_data[label]
        if len(values) > 1:
            unique_vals = np.unique(values)
            if len(unique_vals) == 1:
                # All values are the same, plot a vertical line
                plt.axvline(unique_vals[0], color=color_map[label], label=label_names[label] +
                            " (const)", linestyle=line_map[label], linewidth=2)
            else:
                try:
                    kde = gaussian_kde(values)
                    x_min, x_max = min(values), max(values)
                    x_range = np.linspace(x_min, x_max, 200)
                    plt.plot(x_range, kde(
                        x_range), color=color_map[label], label=label_names[label], linestyle=line_map[label], linewidth=2)
                except Exception as e:
                    # fallback: plot as points
                    plt.scatter(values, np.zeros_like(
                        values), color=color_map[label], label=label_names[label]+" (err)")
        elif len(values) == 1:
            # Only one value, plot as a point
            plt.scatter(values[0], 0, color=color_map[label],
                        label=label_names[label]+" (single)")
    plt.title("PDF of Scores")
    plt.xlabel("Score")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir)
    plt.close()
    print(f"Saved score PDF distribution to: {save_dir}")

def apply_chat_template_TraDo(prompt_template, tokenizer, add_generation_prompt=True, tokenize=True):
    """
    Apply chat template for TraDo model (Qwen2-style).
    prompt_template: List[{"role": "system"|"user"|"assistant", "content": str}]
    If tokenize=True, return dict with "input_ids"; else return raw string.
    """
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"
    eos = tokenizer.eos_token if tokenizer.eos_token is not None else "<|endoftext|>"

    # Normalize roles (Qwen2-compatible).
    def norm_role(role: str) -> str:
        role = role.lower()
        if role in ["system", "user", "assistant"]:
            return role
        # Map unknown roles to "user".
        return "user"

    pieces = []

    # If the first message is not "system" and you want to enforce a default system
    # prompt, you can inject it here. We intentionally keep `prompt_template`
    # unchanged (no implicit default system message).

    for i, msg in enumerate(prompt_template):
        role = norm_role(msg.get("role", "user"))
        content = msg.get("content", "")

        # Qwen2-style: <|im_start|>role\ncontent<|im_end|>
        pieces.append(im_start + role + "\n")
        pieces.append(content)
        # Always close each message with `im_end`. If we need to generate a reply,
        # the generation prompt is appended separately after the loop.
        pieces.append(im_end)

    # If generating a reply, append an assistant header without a closing token.
    if add_generation_prompt:
        pieces.append(im_start + "assistant\n")

    text = "".join(pieces)

    # Usually there's no need to append EOS, because the tokenizer config already
    # provides `eos_token_id`. If you want to force termination, append EOS here:
    # text += eos

    if not tokenize:
        return text

    # When tokenize=True, mimic HF `tokenizer.apply_chat_template` by returning input_ids.
    enc = tokenizer(text, add_special_tokens=False, return_tensors=None)
    return enc["input_ids"] if "input_ids" in enc else enc

def build_prompt(mask_text: str, perturb_word: List[str], tokenizer) -> str:
    PROMPT_TEMPLATE = [
        {'role': 'system', 'content': 'You will be shown one long text with a masked word. Your task is to find the most suitable and natural word to fill the [MASK]. Only output the single best word without any additional explanation.'},
        {'role': 'user', 'content': f'Text: {mask_text}\n\nOptions: {", ".join(perturb_word)}\n\nPlease provide the best word to fill the [MASK].'},
    ]
    if "TraDo" in tokenizer.name_or_path:
        prompt = apply_chat_template_TraDo(PROMPT_TEMPLATE, tokenizer, add_generation_prompt=True, tokenize=False)
    else:
        prompt = tokenizer.apply_chat_template(PROMPT_TEMPLATE, add_generation_prompt=True, tokenize=False)
    return prompt

@ torch.inference_mode()
def mia_perturb(model, tokenizer, data, args, mask_id: int, mask_token: str) -> List[str]:
    orig_text = data["text"]
    text_tokens = word_tokenize(orig_text)
    for perturb_entry in data["perturb"]:
        if args.word_class is not None:
            if perturb_entry["pos"] not in args.word_class:
                continue
        # Replace the original word with a mask token at `perturb_index`.
        # For spaCy-based perturbations, one entry may cover multiple indices.
        if "spacy" in perturb_entry['pos']:
            start = perturb_entry["index"]
            end = perturb_entry["index"] + perturb_entry["span_len"]
            perturb_indices = list(range(start, end))
        else:
            perturb_indices = [perturb_entry["index"]]

        masked_tokens = text_tokens[:]
        # Use a single [MASK] to cover the full span: delete the span and insert
        # [MASK] at the start position.
        first_idx = perturb_indices[0]
        last_idx = perturb_indices[-1]
        masked_tokens = (
            masked_tokens[:first_idx]
            + ['[MASK]']
            + masked_tokens[last_idx + 1:]
        )
        masked_text = " ".join(masked_tokens)
        # Full candidate set (before shuffling).
        candidates = perturb_entry["new"] + [perturb_entry["orig"]]

        max_retries = 5
        choosen_word = None
        final_gen = None

        for _ in range(max_retries):
            # Reshuffle candidates on each retry.
            shuffled_candidates = random.sample(candidates, k=len(candidates))
            prompt = build_prompt(masked_text, shuffled_candidates, tokenizer)
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(args.device)

            with torch.no_grad():
                outputs = generate_util(
                    model=model,
                    input_ids=input_ids,
                    steps=args.steps,
                    gen_length=args.gen_length,
                    block_length=args.block_length,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    remasking=args.remasking,
                    mask_id=mask_id,
                )

            gen = tokenizer.batch_decode(outputs[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
            final_gen = gen

            # Case B: no explicit index returned, but exactly one candidate appears
            # in the model output.
            lowered_gen = gen.lower()
            matched_words = []
            for w in shuffled_candidates:
                if w.lower() in lowered_gen:
                    matched_words.append(w)
            if len(matched_words) == 1:
                choosen_word = matched_words[0]
                break

        if choosen_word is None:
            score = 0
        else:
            score = int(choosen_word.lower() == perturb_entry["orig"].lower())

        perturb_entry['results'] = {
            "gen": final_gen,
            "choosen_word": choosen_word,
            "score": score,
        }
    return data
            

def mia(args):
    with open(args.data_path, "r") as f:
        if args.data_path.endswith('.jsonl'):
            data = [json.loads(line) for line in f]
        elif args.data_path.endswith('.json'):
            data = json.load(f)
        else:
            raise ValueError("Unsupported data file format. Use .jsonl or .json")
    if args.N > 0:
        data = data[:args.N]

    # Determine available GPUs and how many workers to launch
    if args.num_gpus > 0:
        world_size = args.num_gpus
        device_ids = [f"cuda:{i}" for i in range(args.num_gpus)]
    else:
        # fallback: use single device from args.device
        world_size = 1
        device_ids = [args.device]

    # split data for each worker
    # pack args dict once for pickling
    base_args_dict = vars(args)

    if world_size == 1:
        if "TraDo" in args.model_name or 'LLaDA2.0' in args.model_name:
            model = AutoModelForCausalLM.from_pretrained(args.model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(args.device).eval()
        else:
            model = AutoModel.from_pretrained(args.model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(args.device).eval()
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
        if model.__class__.__name__ == 'LLaDAModelLM':
            mask_id = 126336
            mask_token = '<|mdm_mask|>'
        else:
            mask_id = tokenizer.mask_token_id
            mask_token = tokenizer.mask_token
        # Single-GPU path with a global progress bar.
        results = []
        for entry in tqdm.tqdm(data, desc="MIA", total=len(data)):
            results.append(
                mia_perturb(
                    model=model,
                    tokenizer=tokenizer,
                    data=entry,
                    args=args,
                    mask_id=mask_id,
                    mask_token=mask_token,
                )
            )
    else:
        chunk_size = (len(data) + world_size - 1) // world_size
        data_chunks = [data[i * chunk_size:(i + 1) * chunk_size] for i in range(world_size)]
        # trim empty chunks
        data_chunks = [c for c in data_chunks if len(c) > 0]

        # Count total items for a global progress bar.
        total_items = sum(len(chunk) for chunk in data_chunks)
        processed = 0
        results = []
        with ProcessPoolExecutor(max_workers=len(data_chunks)) as executor:
            futures = []
            for rank, chunk in enumerate(data_chunks):
                device_id = device_ids[rank % len(device_ids)]
                futures.append(executor.submit(_mia_worker, rank, device_id, chunk, base_args_dict))

            with tqdm.tqdm(total=total_items, desc="MIA", dynamic_ncols=True) as pbar:
                for fut in as_completed(futures):
                    sub_results = fut.result()
                    results.extend(sub_results)
                    # Each worker returns `len(sub_results)` processed samples.
                    processed += len(sub_results)
                    pbar.update(len(sub_results))
    os.makedirs(args.output_path, exist_ok=True)

    with open(os.path.join(args.output_path, "mia_results.json"), "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    with open(os.path.join(args.output_path, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=4, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--device", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str, default="./results")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=5, help="Block length for AR. Note: Dream is not supported.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0, help="Top-p sampling parameter. Note: LLaDA is not supported.")
    parser.add_argument("--top_k", type=int, default=0, help="Top-k sampling parameter. Note: LLaDA and Dream is not supported.")
    parser.add_argument("--gen_length", type=int, default=5)
    parser.add_argument("--N", type=int, default=-1, help="Number of samples to use from the dataset. -1 means all.")
    parser.add_argument("--word_class", type=str, default=None, help="Word class for perturbation, split by comma, e.g., NOUN,VERB.")
    parser.add_argument('--remasking', type=str, default=None, help='for LLaDA; options: low_confidence, random; for TraDo: sequential, low_confidence_dynamic, low_confidence_static; for Dream: origin, maskgit_plus, topk_margin, entropy')
    parser.add_argument('--num_gpus', type=int, default=1, help='Number of GPUs to use (one worker per GPU).')
    parser.add_argument("--nltk_data_dir", type=str, help="custom NLTK data directory")

    args = parser.parse_args()
    if args.word_class is not None:
        args.word_class = args.word_class.split(',')
    nltk.data.path.append(args.nltk_data_dir)
    mia(args)

if __name__ == "__main__":
    main()