import json
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import torch
import argparse
import tqdm
import os
from typing import Any, List, Tuple
import numpy as np
import torch.nn.functional as F
from nltk import word_tokenize
import nltk
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Manager
import queue
import traceback
import time
import math


def _load_model_and_tokenizer(model_name: str, device: str):
    """Load model/tokenizer exactly once per process (same as original settings)."""
    if "TraDo" in model_name or 'LLaDA2.0' in model_name:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device).eval()
    else:
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=True,
    )

    if model.__class__.__name__ == 'LLaDAModelLM':
        mask_id = 126336
        mask_token = '<|mdm_mask|>'
    else:
        mask_id = tokenizer.mask_token_id
        mask_token = tokenizer.mask_token

    return model, tokenizer, mask_id, mask_token


# Map NLTK token indices back to character spans (start, end) in the original text.
def get_word_char_spans(text: str, tokens: List[str]):
    spans = []
    pos = 0
    for tok in tokens:
        # Skip leading whitespace.
        while pos < len(text) and text[pos].isspace():
            pos += 1
        start = text.find(tok, pos)
        if start == -1:
            # Best-effort fallback when alignment fails (avoid crashing).
            spans.append((pos, pos))
            continue
        end = start + len(tok)
        spans.append((start, end))
        pos = end
    return spans

def _mia_worker(worker_rank: int, device_id: str, data_chunk, base_args_dict: dict,
                progress_queue=None, error_queue=None, done_queue=None, result_queue=None):
    """Top-level worker function so it can be pickled by multiprocessing.

    Each worker loads its own model on the given GPU and processes a data chunk.
    """
    sub_results = []
    try:
        # reconstruct args namespace and set device
        local_args = argparse.Namespace(**base_args_dict)
        local_args.device = device_id

        model, tokenizer, mask_id, mask_token = _load_model_and_tokenizer(
            local_args.model_name,
            local_args.device,
        )

        def _run_one(data_entry):
            return mia_perturb(
                model=model,
                tokenizer=tokenizer,
                data=data_entry,
                args=local_args,
                mask_id=mask_id,
                mask_token=mask_token,
                steps=local_args.steps,
                batch_size=local_args.batch_size,
            )

        # data_chunk can be either:
        # - an iterable of samples (static mode)
        # - a multiprocessing queue proxy (dynamic mode, get() -> sample/None)
        if hasattr(data_chunk, "get") and callable(getattr(data_chunk, "get")):
            while True:
                data_entry = data_chunk.get()
                if data_entry is None:
                    break
                result = _run_one(data_entry)
                sub_results.append(result)
                if result_queue is not None:
                    # Send each sample result to the main process immediately.
                    result_queue.put(result)
                if progress_queue is not None:
                    # Report progress to the main process for each processed sample.
                    progress_queue.put(1)
        else:
            for data_entry in data_chunk:
                result = _run_one(data_entry)
                sub_results.append(result)
                if result_queue is not None:
                    # Send each sample result to the main process immediately.
                    result_queue.put(result)
                if progress_queue is not None:
                    # Report progress to the main process for each processed sample.
                    progress_queue.put(1)
    except Exception:
        # If anything fails in the worker, proactively report the traceback to the main process.
        if error_queue is not None:
            tb_str = traceback.format_exc()
            error_queue.put((worker_rank, tb_str))
    finally:
        if done_queue is not None:
            # Notify the main process that this worker has finished (success or failure).
            done_queue.put(worker_rank)

    return sub_results


@ torch.inference_mode()
def mia_perturb(model, tokenizer, data, args, mask_id: int, mask_token: str, steps: int, batch_size) -> List[str]:
    """Compute per-perturb-word loglikelihood curves for one sample.

        Semantics (important):
        - If `args.group_by_pos` is True: group entries by identical `pos` and compute
            with UNION masking within the group.
        - If `args.group_by_pos` is False (default): each entry is computed independently
            (equivalent to grouping size = 1).
        - For one group evaluation, each entry's candidates are evaluated by replacing
            ONLY that entry (anchor/driver) in the text.
        - Masking is a UNION over entries in the group, but loss is recorded separately:
            each candidate only scores its own mask indices.
    """

    # `steps` supports two modes:
    # - int >= 1: absolute number of steps (backward compatible)
    # - float in (0, 1]: relative ratio w.r.t. each pattern's ctx_len (1.0 means steps == ctx_len)
    steps_ratio = None
    if isinstance(steps, float) and 0 < steps <= 1:
        steps_ratio = float(steps)
        steps_abs = None
    else:
        steps_abs = max(1, int(steps))

    # -------------------------
    # 0) Helpers (kept minimal)
    # -------------------------
    def _is_spacy_entry(entry: dict) -> bool:
        return "spacy" in entry.get("pos", "")

    def _span_len_tokens(entry: dict) -> int:
        # spacy entry may cover multiple NLTK tokens (`span_len`); otherwise assume 1.
        return int(entry.get("span_len", 1)) if _is_spacy_entry(entry) else 1

    def _tokenize(text: str):
        enc = tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        return enc["input_ids"][0], enc["offset_mapping"][0]

    def _mask_indices_from_char_span(offsets_2d: torch.Tensor, char_start: int, char_end: int) -> torch.Tensor:
        # Collect token indices whose offsets overlap [char_start, char_end).
        idxs: List[int] = []
        for i, (tok_start, tok_end) in enumerate(offsets_2d.tolist()):
            if max(tok_start, char_start) < min(tok_end, char_end):
                idxs.append(i)
        return torch.tensor(idxs, dtype=torch.long) if idxs else torch.empty((0,), dtype=torch.long)

    # -------------------------
    # 1) Build patterns/variants
    # -------------------------
    orig_text = data["text"]
    orig_tokens = word_tokenize(orig_text)

    # pattern_map key: tuple(masked_input_ids)
    # pattern_map value: {'input_ids_masked', 'context_positions', 'variants'}
    pattern_map: dict = {}

    # Filter by word_class (blacklist) + init results, then group entries.
    # Default: independent (each entry is its own group).
    group_by_pos = bool(getattr(args, "group_by_pos", False))
    pos_groups: dict = {}
    for entry_i, entry in enumerate(data["perturb"]):
        # `word_class` is a blacklist: if provided, skip entries whose POS is in this set.
        if args.word_class is not None and entry.get("pos") in args.word_class:
            continue
        entry["results"] = []
        group_key = entry["pos"] if group_by_pos else entry_i
        pos_groups.setdefault(group_key, []).append(entry)

    for _pos, group_entries in pos_groups.items():
        # Enumerate so we never call group_entries.index(...) repeatedly.
        for anchor_i, anchor_entry in enumerate(group_entries):
            anchor_index = int(anchor_entry["index"])
            anchor_orig_span = _span_len_tokens(anchor_entry)

            # Each candidate word gets its own result record.
            for candidate_word in [anchor_entry["orig"]] + anchor_entry["new"]:
                result_rec = {"word": candidate_word, "loglikelihood": None, "loglikelihood_all": None}
                anchor_entry["results"].append(result_rec)

                candidate_tokens = word_tokenize(candidate_word)
                anchor_new_span = len(candidate_tokens)

                # Build perturbed NLTK token list by replacing ONLY anchor_entry.
                if _is_spacy_entry(anchor_entry):
                    left = orig_tokens[:anchor_index]
                    right = orig_tokens[anchor_index + anchor_orig_span:]
                else:
                    left = orig_tokens[:anchor_index]
                    right = orig_tokens[anchor_index + 1:]
                pert_tokens = left + candidate_tokens + right
                pert_text = " ".join(pert_tokens)

                # Map NLTK token span -> char span -> tokenizer indices.
                word_char_spans = get_word_char_spans(pert_text, pert_tokens)
                input_ids, offsets = _tokenize(pert_text)

                # If candidate token count changes, later entries' indices shift.
                delta = anchor_new_span - anchor_orig_span

                union_mask = torch.zeros_like(input_ids, dtype=torch.bool)
                anchor_mask_indices = torch.empty((0,), dtype=torch.long)

                for entry_i, entry in enumerate(group_entries):
                    base_index = int(entry["index"])
                    adj_index = base_index + (delta if base_index > anchor_index else 0)
                    if adj_index < 0 or adj_index >= len(word_char_spans):
                        if entry_i == anchor_i:
                            anchor_mask_indices = torch.empty((0,), dtype=torch.long)
                        continue

                    # Anchor span uses NEW token length; others use their original span.
                    span_len = max(1, anchor_new_span) if entry is anchor_entry else max(1, _span_len_tokens(entry))
                    end_token_index = min(adj_index + span_len - 1, len(word_char_spans) - 1)
                    char_start = word_char_spans[adj_index][0]
                    char_end = word_char_spans[end_token_index][1]

                    idx_tensor = _mask_indices_from_char_span(offsets, char_start, char_end)
                    if idx_tensor.numel() > 0:
                        union_mask[idx_tensor] = True
                    if entry_i == anchor_i:
                        anchor_mask_indices = idx_tensor

                # If the anchor itself has no maskable tokenizer tokens, skip scoring.
                if anchor_mask_indices.numel() == 0 or (not union_mask.any()):
                    continue

                masked_ids = input_ids.clone()
                masked_ids[union_mask] = mask_id
                key = tuple(masked_ids.tolist())

                pattern = pattern_map.get(key)
                if pattern is None:
                    context_positions = torch.nonzero(~union_mask, as_tuple=False).view(-1)
                    pattern = {
                        "input_ids_masked": masked_ids,  # CPU 1D tensor
                        "context_positions": context_positions,
                        "variants": [],
                    }
                    pattern_map[key] = pattern

                # Variant records HOW to score (mask_indices) and WHERE to write results.
                pattern["variants"].append(
                    {
                        "labels": input_ids,
                        "mask_indices": anchor_mask_indices,
                        "result": result_rec,
                        "loglikelihood_steps": [],
                    }
                )

    patterns = list(pattern_map.values())

    # Initialize per-pattern state:
    # - step 0 starts with all tokens masked
    # - `remaining_ctx_mask` tracks which context positions are still masked
    for p in patterns:
        input_ids_masked = p['input_ids_masked']
        seq_len = input_ids_masked.size(0)
        context_positions = p['context_positions']
        ctx_len = context_positions.numel()

        # Current token sequence for this step (initialized to all masks).
        p['current_ids'] = torch.full(
            (seq_len,),
            fill_value=mask_id,
            dtype=torch.long,
        )

        # Remaining masked flags for context positions (in `context_positions` index space).
        p['remaining_ctx_mask'] = torch.ones(ctx_len, dtype=torch.bool)
        p['ctx_len'] = ctx_len

        # Per-pattern effective steps:
        # - absolute mode: constant across patterns
        # - ratio mode: proportional to ctx_len
        if steps_ratio is not None:
            effective_steps = max(1, math.ceil(ctx_len * steps_ratio))
        else:
            effective_steps = steps_abs
        p['effective_steps'] = effective_steps

        if effective_steps <= 1 or ctx_len == 0:
            p['tokens_per_step'] = ctx_len
        else:
            p['tokens_per_step'] = max(1, math.ceil(ctx_len / (effective_steps)))

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            pad_token_id = tokenizer.eos_token_id
        else:
            raise ValueError("Tokenizer has no pad_token_id or eos_token_id.")

    is_dream = (model.__class__.__name__ == 'DreamModel')

    # Total steps to run:
    # - absolute mode: steps_abs
    # - ratio mode: max per-pattern effective_steps (so output length is consistent)
    if steps_ratio is not None:
        total_steps = max((p.get('effective_steps', 1) for p in patterns), default=1)
    else:
        total_steps = steps_abs

    # Denoising semantics:
    # - Step 0: all tokens (context + perturb span) are masked.
    # - Final step: all context tokens are unmasked; only the perturb span remains masked.
    def _append_step_score(variant: dict, score):
        variant["loglikelihood_steps"].append(score)

    def _masked_loglikelihood(logits_3d: torch.Tensor, logits_shift_3d, b_idx: int, variant: dict):
        """Return per-step loglikelihood (negative CE) for this variant, or None."""
        mask_indices = variant.get("mask_indices")
        if mask_indices is None or mask_indices.numel() == 0:
            return None

        labels = variant["labels"]
        if is_dream:
            # Dream aligns logits at t with labels at t+1.
            valid = mask_indices[mask_indices > 0]
            if valid.numel() == 0 or labels.size(0) <= 1:
                return None
            shift_indices = valid - 1
            shift_labels = labels[1:labels.size(0)].to(args.device)
            target = shift_labels[shift_indices]
            pred = logits_shift_3d[b_idx, shift_indices, :]
        else:
            labels_dev = labels.to(args.device)
            target = labels_dev[mask_indices]
            pred = logits_3d[b_idx, mask_indices, :]

        loss = F.cross_entropy(pred, target, reduction="mean")
        return -loss.item()

    # -------------------------
    # 2) Iterative scoring loop
    # -------------------------
    for step_idx in range(total_steps):
        for batch_start in range(0, len(patterns), batch_size):
            batch_patterns = patterns[batch_start: batch_start + batch_size]
            max_len = max(p["current_ids"].size(0) for p in batch_patterns)

            batch_inputs = torch.full(
                (len(batch_patterns), max_len),
                fill_value=pad_token_id,
                dtype=torch.long,
                device=args.device,
            )
            for b_idx, p in enumerate(batch_patterns):
                cur = p["current_ids"]
                batch_inputs[b_idx, :cur.size(0)] = cur.to(args.device)

            logits = model(batch_inputs).logits  # [B, L, V]
            logits_shift = logits[:, :-1, :] if is_dream else None

            for b_idx, p in enumerate(batch_patterns):
                # (a) Record this step's score for each variant (separate recording).
                for v in p["variants"]:
                    _append_step_score(v, _masked_loglikelihood(logits, logits_shift, b_idx, v))

                # (b) Unmask a few context tokens unless it's the last step.
                if step_idx >= (p.get('effective_steps', 1) - 1) or p["ctx_len"] == 0:
                    continue
                remaining_ctx_mask = p["remaining_ctx_mask"]
                if not remaining_ctx_mask.any():
                    continue

                context_positions = p["context_positions"]
                remaining_indices = torch.nonzero(remaining_ctx_mask, as_tuple=False).view(-1)
                remaining_abs_pos = context_positions[remaining_indices]
                num_new = min(p["tokens_per_step"], remaining_abs_pos.numel())
                if num_new == 0:
                    continue

                # Use the first variant labels as context ground truth (same for all variants).
                base_labels = p["variants"][0]["labels"]
                if is_dream:
                    valid_mask = remaining_abs_pos > 0
                    valid_pos = remaining_abs_pos[valid_mask]
                    scores = torch.full(
                        (remaining_abs_pos.numel(),),
                        fill_value=-1e9,
                        dtype=logits_shift.dtype,
                        device=args.device,
                    )
                    if valid_pos.numel() > 0:
                        pred_ctx = logits_shift[b_idx, valid_pos - 1, :]
                        target_ctx = base_labels[valid_pos].to(args.device)
                        scores[valid_mask.to(args.device)] = -F.cross_entropy(pred_ctx, target_ctx, reduction="none")
                else:
                    pred_ctx = logits[b_idx, remaining_abs_pos, :]
                    target_ctx = base_labels[remaining_abs_pos].to(args.device)
                    scores = -F.cross_entropy(pred_ctx, target_ctx, reduction="none")

                topk = min(num_new, scores.numel())
                _, top_indices = torch.topk(scores, k=topk)
                for idx in top_indices.tolist():
                    ctx_idx = remaining_indices[idx].item()
                    abs_pos = context_positions[ctx_idx].item()
                    p["current_ids"][abs_pos] = p["input_ids_masked"][abs_pos]
                    remaining_ctx_mask[ctx_idx] = False
                p["remaining_ctx_mask"] = remaining_ctx_mask

    # Write computed scores back into the original `perturb` record structure.
    for p in patterns:
        for v in p['variants']:
            result_rec = v['result']
            if all(x is None for x in v['loglikelihood_steps']):
                result_rec['loglikelihood_all'] = None
                result_rec['loglikelihood'] = None
            else:
                result_rec['loglikelihood_all'] = v['loglikelihood_steps']
                result_rec['loglikelihood'] = np.mean([x for x in v['loglikelihood_steps'] if x is not None]).item()

    return data
            

def mia(args):
    def _normalize_for_compare(v):
        # Normalize common JSON types for stable comparison.
        if isinstance(v, list):
            return sorted(v)
        if isinstance(v, tuple):
            return sorted(list(v))
        return v

    def _check_resume_config_or_raise():
        """When resuming, ensure current args match output_path/config.json."""
        config_path = os.path.join(args.output_path, "config.json")
        if not os.path.exists(config_path):
            return

        with open(config_path, "r") as f:
            prev = json.load(f)

        cur = vars(args)

        # Exclude machine/runtime-specific knobs.
        exclude = {"resume", "device", "num_gpus", "nltk_data_dir", "save_interval"}
        keys = sorted((set(prev.keys()) & set(cur.keys())) - exclude)

        mismatches = []
        for k in keys:
            pv = _normalize_for_compare(prev.get(k))
            cv = _normalize_for_compare(cur.get(k))

            # Numeric normalization (e.g., 128 vs 128.0)
            if isinstance(pv, (int, float)) and isinstance(cv, (int, float)):
                if float(pv) != float(cv):
                    mismatches.append((k, pv, cv))
                continue

            if pv != cv:
                mismatches.append((k, pv, cv))

        if mismatches:
            preview = "\n".join([f"- {k}: saved={pv!r}, current={cv!r}" for k, pv, cv in mismatches[:20]])
            raise ValueError(
                "[Resume] Current args do not match output_path/config.json.\n"
                f"Mismatched fields (showing up to 20):\n{preview}"
            )

    if getattr(args, "resume", False):
        _check_resume_config_or_raise()

    with open(args.data_path, "r") as f:
        if args.data_path.endswith('.jsonl'):
            data = [json.loads(line) for line in f]
        elif args.data_path.endswith('.json'):
            data = json.load(f)
        else:
            raise ValueError("Unsupported data file format. Use .jsonl or .json")
    if args.N > 0:
        data = data[:args.N]

    # Incremental save path (append-only).
    result_jsonl_path = os.path.join(args.output_path, "mia_results.jsonl")

    # Resume logic: when --resume is enabled and result files exist, continue from them.
    done_texts = set()
    if getattr(args, "resume", False):
        # Prefer jsonl for resume (streaming, no huge memory spike)
        if os.path.exists(result_jsonl_path):
            with open(result_jsonl_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                        t = r.get("text")
                        if t is not None:
                            done_texts.add(t)
                    except Exception:
                        # ignore malformed lines
                        continue
        else:
            # Backward compatibility: old json format (may be large)
            result_path = os.path.join(args.output_path, "mia_results.json")
            if os.path.exists(result_path):
                with open(result_path, "r") as f:
                    prev_results = json.load(f)
                for r in prev_results:
                    t = r.get("text")
                    if t is not None:
                        done_texts.add(t)

        num_done = len(done_texts)
        if num_done > 0:
            print(f"[Resume] Found {num_done} existing unique texts, skipping these samples.")
            data = [d for d in data if d.get("text") not in done_texts]
            if not data:
                print("[Resume] All samples already processed. Nothing to do.")
                os.makedirs(args.output_path, exist_ok=True)
                with open(os.path.join(args.output_path, "config.json"), "w") as cf:
                    json.dump(vars(args), cf, indent=4, ensure_ascii=False)
                return

    # Create the output directory early so periodic flushes can write safely.
    os.makedirs(args.output_path, exist_ok=True)

    # Partial save interval (number of samples).
    save_interval = getattr(args, "save_interval", 100)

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

    # Buffer for incremental writes (append-only jsonl)
    pending_to_flush: List[Any] = []

    # Flush policy: either enough buffered items, or periodic time-based flush.
    flush_interval_seconds = 5.0
    last_flush_time = time.time()

    def _flush_pending_jsonl():
        if not pending_to_flush:
            return
        with open(result_jsonl_path, "a") as f:
            for item in pending_to_flush:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        pending_to_flush.clear()

    def _maybe_flush(force: bool = False):
        nonlocal last_flush_time
        if not pending_to_flush:
            return
        now = time.time()
        if force or len(pending_to_flush) >= save_interval or (now - last_flush_time) >= flush_interval_seconds:
            _flush_pending_jsonl()
            last_flush_time = now
            with open(os.path.join(args.output_path, "config.json"), "w") as f:
                json.dump(vars(args), f, indent=4, ensure_ascii=False)

    if world_size == 1:
        model, tokenizer, mask_id, mask_token = _load_model_and_tokenizer(args.model_name, args.device)
        # Single-GPU path with a global progress bar.
        processed_local = 0
        for entry in tqdm.tqdm(data, desc="MIA", total=len(data)):
            res = mia_perturb(
                model=model,
                tokenizer=tokenizer,
                data=entry,
                args=args,
                mask_id=mask_id,
                mask_token=mask_token,
                steps=args.steps,
                batch_size=args.batch_size,
            )
            pending_to_flush.append(res)
            processed_local += 1
            _maybe_flush()
    else:
        # Dynamic scheduling (one-by-one dispatch from main process):
        # main process sends at most one pending sample per worker, and only
        # dispatches the next sample after receiving a completion signal.
        if len(data) == 0:
            print("No data to process.")
            return

        num_workers = min(world_size, len(data))
        total_items = len(data)

        manager = Manager()
        # At most one outstanding task per worker => small queue.
        task_queue = manager.Queue(maxsize=max(1, num_workers))
        progress_queue = manager.Queue()
        error_queue = manager.Queue()
        done_queue = manager.Queue()
        result_queue = manager.Queue()

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = []
            for rank in range(num_workers):
                device_id = device_ids[rank % len(device_ids)]
                futures.append(
                    executor.submit(
                        _mia_worker,
                        rank,
                        device_id,
                        task_queue,
                        base_args_dict,
                        progress_queue,
                        error_queue,
                        done_queue,
                        result_queue,
                    )
                )

            # Prime the workers: send one sample per worker.
            next_index = 0
            for _ in range(num_workers):
                if next_index >= total_items:
                    break
                task_queue.put(data[next_index])
                next_index += 1

            # The main process updates the global progress bar from queue messages;
            # workers proactively report errors via `error_queue`.
            processed = 0
            finished_workers = 0
            stop_sent = False

            with tqdm.tqdm(total=total_items, desc="MIA", dynamic_ncols=True) as pbar:
                while finished_workers < num_workers:
                    # Handle progress updates (non-blocking). After each completion,
                    # dispatch one new task if available.
                    while True:
                        try:
                            inc = progress_queue.get_nowait()
                            processed += inc
                            pbar.update(inc)
                            # dispatch next sample only after one finished
                            if next_index < total_items:
                                task_queue.put(data[next_index])
                                next_index += 1
                        except queue.Empty:
                            break

                    # Handle worker error reports (non-blocking). Log only; do not
                    # interrupt the main process.
                    while True:
                        try:
                            worker_rank, tb_str = error_queue.get_nowait()
                            print(f"[Error] Worker {worker_rank} raised an exception:\n{tb_str}")
                        except queue.Empty:
                            break

                    # Handle worker returned results (non-blocking).
                    new_result = False
                    while True:
                        try:
                            res = result_queue.get_nowait()
                            pending_to_flush.append(res)
                            new_result = True
                        except queue.Empty:
                            break

                    # Flush periodically when new results arrive.
                    if new_result:
                        _maybe_flush()

                    # Handle worker completion events (non-blocking).
                    while True:
                        try:
                            _ = done_queue.get_nowait()
                            finished_workers += 1
                        except queue.Empty:
                            break

                    # All tasks finished: send stop signals once.
                    if (not stop_sent) and processed >= total_items and next_index >= total_items:
                        # ensure workers can exit if they're waiting for tasks
                        for _ in range(num_workers):
                            task_queue.put(None)
                        stop_sent = True

                    if finished_workers < num_workers:
                        time.sleep(0.1)

            # Wait for all workers to finish. Even if errors occurred, partial results
            # may have already been collected via queues.
            for fut in futures:
                try:
                    _ = fut.result()
                except Exception as exc:
                    print("[Warning] Failed to join one worker:", exc)

    # Flush any remaining incremental results
    _maybe_flush(force=True)
    with open(os.path.join(args.output_path, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=4, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--device", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument(
        "--steps",
        type=str,
        default="128",
        help="Number of steps. Accepts an int (e.g., 128) or a ratio in (0,1] w.r.t. ctx_len (e.g., 0.5; 1.0 means steps==ctx_len).",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for different masked_input_ids patterns")
    parser.add_argument("--block_length", type=int, default=5, help="Block length for AR. Note: Dream is not supported.")
    parser.add_argument("--N", type=int, default=-1, help="Number of samples to use from the dataset. -1 means all.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing mia_results.json in output_path")
    parser.add_argument("--save_interval", type=int, default=100, help="Save results to disk every n processed samples")
    parser.add_argument(
        "--word_class",
        type=str,
        default=None,
        help="Word classes to SKIP (blacklist), split by comma, e.g., NOUN,VERB. None means no restriction.",
    )
    parser.add_argument(
        "--group_by_pos",
        action="store_true",
        help="If set, compute perturbations jointly within the same 'pos' group (union-mask). Default: compute each entry independently.",
    )
    parser.add_argument('--num_gpus', type=int, default=1, help='Number of GPUs to use (one worker per GPU).')
    parser.add_argument("--nltk_data_dir", type=str, help="custom NLTK data directory")

    args = parser.parse_args()

    # Backward compatible parsing for steps:
    # - "128" -> int(128)
    # - "0.5" -> float(0.5) (ratio mode)
    try:
        steps_val = float(args.steps)
    except Exception as exc:
        raise ValueError(f"Invalid --steps value: {args.steps!r}") from exc
    if 0 < steps_val <= 1:
        args.steps = float(steps_val)
    else:
        args.steps = int(steps_val)

    if args.word_class is not None:
        args.word_class = args.word_class.split(',')
    nltk.data.path.append(args.nltk_data_dir)
    mia(args)
    with open(os.path.join(args.output_path, "done.txt"), "w") as f:
        f.write("MIA completed successfully.\n")

if __name__ == "__main__":
    main()