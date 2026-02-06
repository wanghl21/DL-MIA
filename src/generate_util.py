import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import numpy as np
import os

def top_k_logits(logits, k):
    if k <= 0:
        return logits
    else:
        values, _ = torch.topk(logits, k)
        min_values = values[..., -1, None]
        return torch.where(logits < min_values, torch.full_like(logits, float('-inf')), logits)


def top_p_logits(logits, p):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_mask = cumulative_probs > p
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
    sorted_mask[..., 0] = False
    mask_indices = torch.scatter(torch.full_like(logits, False, dtype=torch.bool),
                                 -1, sorted_indices, sorted_mask)
    logits = logits.masked_fill(mask_indices, float('-inf'))
    return logits


def sample_with_temperature_topk_topp(logits, temperature=1.0, top_k=0, top_p=1.0):
    orig_shape = logits.shape[:-1]    # [batch, block]
    vocab_size = logits.shape[-1]

    logits = logits.reshape(-1, vocab_size)  # [batch*block, vocab]

    # Temperature handling.
    if temperature == 0.0:
        # Deterministic decoding: take argmax and construct a one-hot distribution.
        token = logits.argmax(dim=-1, keepdim=True)          # [batch*block, 1]
        probs = torch.zeros_like(logits).scatter_(-1, token, 1.0)
        token_prob = torch.gather(probs, -1, token)          # [batch*block, 1]
        return token.view(*orig_shape), token_prob.view(*orig_shape)
    elif temperature != 1.0:
        logits = logits / temperature

    if top_k > 0:
        logits = top_k_logits(logits, top_k)
    if top_p < 1.0:
        logits = top_p_logits(logits, top_p)
    probs = F.softmax(logits, dim=-1)  # shape: [batch*block, vocab]
    assert probs.dim() == 2

    if torch.any(probs < 0):
        raise ValueError("Negative probability in probs")
    row_sum = probs.sum(dim=-1)
    if torch.any(row_sum <= 0):
        raise ValueError("Probability row sum <= 0, invalid distribution")
    if torch.any(torch.isnan(probs)):
        raise ValueError("NaN in probs")

    token = torch.multinomial(probs, num_samples=1)  # [batch*block, 1]
    token_prob = torch.gather(probs, -1, token)      # [batch*block, 1]

    return token.view(*orig_shape), token_prob.view(*orig_shape)

def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


@torch.no_grad()
def TraDo_generate(
        model,
        prompt,
        mask_id,
        gen_length=128,
        block_length=8,
        denoising_steps=8,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        remasking_strategy='low_confidence_dynamic',
        confidence_threshold=0.85,
        stopping_criteria_idx=None
    ):

    model.eval()
    input_ids = prompt['input_ids']
    prompt_length = input_ids.shape[1]
    past_key_values = DynamicCache()

    num_blocks = (prompt_length + gen_length +
                  block_length - 1) // block_length
    total_length = num_blocks * block_length

    block_mask = torch.tril(torch.ones(
        num_blocks, num_blocks, device=model.device))
    block_diffusion_attention_mask = block_mask.repeat_interleave(block_length, dim=0)\
                                               .repeat_interleave(block_length, dim=1).unsqueeze(0)
    position_ids = torch.arange(total_length, device=model.device).unsqueeze(0)

    x = torch.full((1, total_length), mask_id,
                   dtype=torch.long, device=model.device)
    x[:, :prompt_length] = input_ids
    prefill_blocks = prompt_length // block_length
    prefill_length = prefill_blocks * block_length

    # Prefill stage
    if prefill_length > 0:
        cur_x = x[:, :prefill_length]
        cur_attn_mask = block_diffusion_attention_mask[:,
                                                       :prefill_length, :prefill_length]
        if cur_attn_mask.dim() == 3:
            cur_attn_mask = cur_attn_mask[:, None, :, :]
        cur_position_ids = position_ids[:, :prefill_length]
        model(cur_x,
              attention_mask=cur_attn_mask,
              position_ids=cur_position_ids,
              past_key_values=past_key_values,
              use_cache=True,
              store_kv=True)

    num_transfer_tokens = get_num_transfer_tokens(
        block_length, denoising_steps)

    # Decode stage
    for num_block in range(prefill_blocks, num_blocks):
        cur_x = x[:, num_block*block_length:(num_block+1)*block_length].clone()
        cur_attn_mask = block_diffusion_attention_mask[
            :, num_block*block_length:(num_block+1)*block_length, :(num_block+1)*block_length
        ]
        if cur_attn_mask.dim() == 3:
            cur_attn_mask = cur_attn_mask[:, None, :, :]
        cur_position_ids = position_ids[:, num_block *
                                        block_length:(num_block+1)*block_length]
        for step in range(denoising_steps + 1):
            mask_index = (cur_x == mask_id)
            if mask_index.sum() == 0:
                # Store kv cache
                model(cur_x,
                      attention_mask=cur_attn_mask,
                      position_ids=cur_position_ids,
                      past_key_values=past_key_values,
                      use_cache=True,
                      store_kv=True)
                break

            # Denosing
            logits = model(cur_x,
                           attention_mask=cur_attn_mask,
                           position_ids=cur_position_ids,
                           past_key_values=past_key_values,
                           use_cache=True,
                           store_kv=False).logits

            # Sampling
            x0, x0_p = sample_with_temperature_topk_topp(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p
            )

            # Sampling strategy
            if remasking_strategy == 'sequential':
                transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                for j in range(cur_x.shape[0]):
                    if mask_index[j].any():
                        first_mask_index = mask_index[j].nonzero(as_tuple=True)[
                            0].min().item()
                        transfer_index[j, first_mask_index:first_mask_index +
                                       num_transfer_tokens[step]] = True
                    else:
                        raise ValueError(
                            "No mask tokens found in the current block.")

            elif remasking_strategy == 'low_confidence_static':
                confidence = torch.where(mask_index, x0_p, -torch.inf)
                transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                for j in range(confidence.shape[0]):
                    _, idx = torch.topk(
                        confidence[j], num_transfer_tokens[step])
                    transfer_index[j, idx] = True

            elif remasking_strategy == 'low_confidence_dynamic':
                confidence = torch.where(mask_index, x0_p, -torch.inf)
                transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                for j in range(confidence.shape[0]):
                    high_conf_mask = confidence[j] > confidence_threshold
                    num_high_confidence = high_conf_mask.sum()
                    if num_high_confidence >= num_transfer_tokens[step]:
                        transfer_index[j] = high_conf_mask
                    else:
                        _, idx = torch.topk(
                            confidence[j], num_transfer_tokens[step])
                        transfer_index[j, idx] = True
            else:
                raise ValueError(
                    f"Unknown remasking strategy: {remasking_strategy}")

            cur_x[transfer_index] = x0[transfer_index]

        x[:, num_block*block_length:(num_block+1)*block_length] = cur_x
        if stopping_criteria_idx is not None and any(stop_idx in x[:, prompt_length:] for stop_idx in stopping_criteria_idx):
            break

    return x


@torch.no_grad()
def TraDo_fill_mask(
        model,
        prompt,
        mask_id,
        denoising_steps=8,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        remasking_strategy='low_confidence_dynamic',
        confidence_threshold=0.85,
        stopping_criteria_idx=None
    ):

    model.eval()
    input_ids = prompt['input_ids']
    total_length = input_ids.shape[1]
    past_key_values = DynamicCache()

    x = input_ids.clone()
    # All positions participate; sequence length fixed.
    mask_index_full = (x == mask_id)
    num_transfer_tokens = get_num_transfer_tokens(mask_index_full, denoising_steps)

    for step in range(denoising_steps + 1):
        mask_index = (x == mask_id)
        if mask_index.sum() == 0:
            break

        logits = model(x,
                       past_key_values=past_key_values,
                       use_cache=True,
                       store_kv=False).logits

        x0, x0_p = sample_with_temperature_topk_topp(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )

        if remasking_strategy == 'sequential':
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(x.shape[0]):
                if mask_index[j].any():
                    first_mask_index = mask_index[j].nonzero(as_tuple=True)[0].min().item()
                    tokens_to_transfer = num_transfer_tokens[j, step]
                    last = min(first_mask_index + tokens_to_transfer, total_length)
                    transfer_index[j, first_mask_index:last] = True
                else:
                    raise ValueError("No mask tokens found in the sequence.")

        elif remasking_strategy == 'low_confidence_static':
            confidence = torch.where(mask_index, x0_p, -torch.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(confidence.shape[0]):
                tokens_to_transfer = num_transfer_tokens[j, step]
                _, idx = torch.topk(confidence[j], tokens_to_transfer)
                transfer_index[j, idx] = True

        elif remasking_strategy == 'low_confidence_dynamic':
            confidence = torch.where(mask_index, x0_p, -torch.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(confidence.shape[0]):
                high_conf_mask = confidence[j] > confidence_threshold
                num_high_confidence = high_conf_mask.sum()
                tokens_to_transfer = num_transfer_tokens[j, step]
                if num_high_confidence >= tokens_to_transfer:
                    transfer_index[j] = high_conf_mask
                else:
                    _, idx = torch.topk(confidence[j], tokens_to_transfer)
                    transfer_index[j, idx] = True
        else:
            raise ValueError(
                f"Unknown remasking strategy: {remasking_strategy}")

        x[transfer_index] = x0[transfer_index]

        if stopping_criteria_idx is not None and any(stop_idx in x for stop_idx in stopping_criteria_idx):
            break

    return x


@ torch.inference_mode()
def LLaDA_generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, return_losses=False, debug=False, debug_path='./debug'):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
        return_losses: If True, also return per-block/per-step losses. Loss at each step is
            the mean negative log-probability (NLL) of the tokens transferred at that step;
            if a step transfers no token, the corresponding loss entry will be None.
    '''
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    # Optional container for per-block/per-step losses
    all_block_losses = [] if return_losses else None

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        if return_losses:
            block_losses = []
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            # Compute probabilities once per step
            p = F.softmax(logits, dim=-1)

            if remasking == 'low_confidence':
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            # Compute mean NLL for this step if requested
            if return_losses:
                # Use probabilities from logits and the currently chosen token x0
                chosen_prob = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
                selected = chosen_prob[transfer_index]
                if selected.numel() == 0:
                    block_losses.append(None)
                else:
                    eps = 1e-12
                    step_loss = -torch.log(selected.clamp_min(eps)).sum()
                    step_loss = step_loss / selected.numel() * gen_length  # Normalize by total token count in block
                    block_losses.append(float(step_loss.item()))
            x[transfer_index] = x0[transfer_index]
            if debug:
                torch.save(x, os.path.join(debug_path, f'block{num_block}_step{i}.pt'))

        if return_losses:
            all_block_losses.append(block_losses)

    if return_losses:
        return x, all_block_losses
    return x


@torch.inference_mode()
def LLaDA_fill_mask(model, prompt, steps=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336):
    '''
    Fill existing mask tokens using the same denoising schedule as `LLaDA_generate`,
    but without generating additional positions. Sequence length is kept fixed and
    only positions equal to `mask_id` are updated.
    '''
    # x has the same length as prompt; no extension.
    x = prompt.clone().to(model.device)

    prompt_index = (x != mask_id)

    # No block logic: use full sequence mask for scheduling.
    block_mask_index = (x == mask_id)
    num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

    for i in range(steps):
        mask_index = (x == mask_id)
        if mask_index.sum() == 0:
            break

        if cfg_scale > 0.:
            un_x = x.clone()
            un_x[prompt_index] = mask_id
            x_ = torch.cat([x, un_x], dim=0)
            logits = model(x_).logits
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        else:
            logits = model(x).logits

        logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
        x0 = torch.argmax(logits_with_noise, dim=-1)

        p = F.softmax(logits, dim=-1)

        if remasking == 'low_confidence':
            x0_p = torch.squeeze(
                torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
        elif remasking == 'random':
            x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
        else:
            raise NotImplementedError(remasking)

        x0 = torch.where(mask_index, x0, x)
        confidence = torch.where(mask_index, x0_p, -np.inf)

        transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
        for j in range(confidence.shape[0]):
            _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
            transfer_index[j, select_index] = True

        x[transfer_index] = x0[transfer_index]

    return x

def generate_util(
        model,
        input_ids,
        mask_id,
        steps,
        gen_length,
        block_length,
        temperature,
        top_p,
        top_k,
        remasking,
):
    if model.__class__.__name__ == 'SDARForCausalLM':
        return TraDo_generate(
            model=model,
            prompt={'input_ids': input_ids},
            mask_id=mask_id,
            gen_length=gen_length,
            block_length=block_length,
            denoising_steps=steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            remasking_strategy=remasking,
        )
    elif model.__class__.__name__ == 'LLaDAModelLM':
        return LLaDA_generate(
            model=model,
            prompt=input_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
            mask_id=mask_id,
        )
    elif model.__class__.__name__ == 'DreamModel':
        return model.diffusion_generate(
            input_ids,
            max_new_tokens=gen_length,
            steps=steps,
            temperature=temperature,
            top_p=top_p,
            alg=remasking,
            alg_temp=temperature,
        )
    elif model.__class__.__name__ == 'LLaDA2MoeModelLM':
        return model.generate(
            inputs=input_ids,
            eos_early_stop=False,
            gen_length=gen_length,
            block_length=block_length,
            steps=steps,
            temperature=temperature,
        )
    else:
        raise NotImplementedError(f"Model class {model.__class__.__name__} not supported in generate_util.")

def fill_mask_util(
        model,
        input_ids,
        mask_id,
        steps,
        temperature,
        top_p,
        top_k,
        remasking,
        confidence_threshold=0.85,
):
    model.eval()
    total_length = input_ids.shape[1]

    x = input_ids.clone()
    # All positions participate; sequence length fixed.
    mask_index_full = (x == mask_id)
    num_transfer_tokens = get_num_transfer_tokens(mask_index_full, steps)

    for step in range(steps + 1):
        mask_index = (x == mask_id)
        if mask_index.sum() == 0:
            break

        logits = model(x).logits

        x0, x0_p = sample_with_temperature_topk_topp(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )

        if remasking == 'sequential':
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(x.shape[0]):
                if mask_index[j].any():
                    first_mask_index = mask_index[j].nonzero(as_tuple=True)[0].min().item()
                    tokens_to_transfer = num_transfer_tokens[j, step]
                    last = min(first_mask_index + tokens_to_transfer, total_length)
                    transfer_index[j, first_mask_index:last] = True
                else:
                    raise ValueError("No mask tokens found in the sequence.")

        elif remasking == 'low_confidence_static':
            confidence = torch.where(mask_index, x0_p, -torch.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(confidence.shape[0]):
                tokens_to_transfer = num_transfer_tokens[j, step]
                _, idx = torch.topk(confidence[j], tokens_to_transfer)
                transfer_index[j, idx] = True

        elif remasking == 'low_confidence_dynamic':
            confidence = torch.where(mask_index, x0_p, -torch.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(confidence.shape[0]):
                high_conf_mask = confidence[j] > confidence_threshold
                num_high_confidence = high_conf_mask.sum()
                tokens_to_transfer = num_transfer_tokens[j, step]
                if num_high_confidence >= tokens_to_transfer:
                    transfer_index[j] = high_conf_mask
                else:
                    _, idx = torch.topk(confidence[j], tokens_to_transfer)
                    transfer_index[j, idx] = True
        else:
            raise ValueError(
                f"Unknown remasking strategy: {remasking}")

        x[transfer_index] = x0[transfer_index]
    return x