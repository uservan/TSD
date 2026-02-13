import torch
import numpy as np
import torch.nn.functional as F
import os
from transformers import AutoTokenizer, AutoModel
from model.modeling_llada import LLaDAModelLM

from torch.cuda import nvtx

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


# def get_num_transfer_tokens(mask_index, steps):
#     '''
#     In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
#     Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
#     the expected number of tokens transitioned at each step should be consistent.

#     This function is designed to precompute the number of tokens that need to be transitioned at each step.
#     '''
#     mask_num = mask_index.sum(dim=1, keepdim=True)

#     base = mask_num // steps
#     remainder = mask_num % steps

#     num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

#     for i in range(mask_num.size(0)):
#         num_transfer_tokens[i, :remainder[i]] += 1

#     return num_transfer_tokens

def get_num_transfer_tokens(block_mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """
    block_mask_index: (B, L) bool – which positions are masked in the current block
    returns: (B, steps) int – how many tokens to transfer at each step per batch item
    """
    device = block_mask_index.device
    dtype = torch.long

    total = block_mask_index.sum(dim=1)                  # (B,)
    base  = torch.div(total, steps, rounding_mode='floor')  # (B,)
    rem   = total - base * steps                         # (B,)

    # Start with base for all steps
    num_transfer_tokens = base.unsqueeze(1).expand(-1, steps).to(dtype)  # (B, steps)

    # Add +1 to the first `rem[b]` steps for each batch b — without tensor slicing
    cols = torch.arange(steps, device=device).unsqueeze(0)               # (1, steps)
    add_mask = cols < rem.unsqueeze(1)                                   # (B, steps)
    num_transfer_tokens = num_transfer_tokens + add_mask.to(dtype)       # (B, steps)

    return num_transfer_tokens



@ torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             remasking='low_confidence', mask_id=126336, threshold=None, factor=None):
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
    '''
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0
    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, prompt.shape[1] + (num_block + 1) * block_length:] = 0
            if factor is None:
                x0, transfer_index = get_transfer_index(logits, temperature, remasking, mask_index, x, num_transfer_tokens[:, i] if threshold is None else None, threshold)
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)
            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break
    return x, nfe



@ torch.no_grad()
def generate_with_prefix_cache(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             remasking='low_confidence', mask_id=126336, threshold=None, factor=None):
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
    '''
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0
            
    for num_block in range(num_blocks):
        current_block_start = prompt.shape[1] + num_block * block_length
        current_block_end = current_block_start + block_length

        block_mask_index = (x[:, current_block_start:current_block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        output = model(x, use_cache=True)
        past_key_values = output.past_key_values

        mask_index = (x == mask_id)
        mask_index[:, current_block_end:] = 0
        if factor is None:
            x0, transfer_index = get_transfer_index(output.logits, temperature, remasking, mask_index, x, num_transfer_tokens[:, 0] if threshold is None else None, threshold)
        else:
            x0, transfer_index = get_transfer_index_dynamic(output.logits, temperature, remasking, mask_index, x, None, factor)
        x[transfer_index] = x0[transfer_index]

        new_past_key_values = []
        for i in range(len(past_key_values)):
            new_past_key_values.append(())
            for j in range(len(past_key_values[i])):
                new_past_key_values[i] += (past_key_values[i][j][:, :, :current_block_start],)
        
        past_key_values = new_past_key_values
        nfe += 1
        
        i = 1
        while True:
            if (x[:, current_block_start:current_block_end] == mask_id).sum() == 0:
                break
            nfe += 1
            mask_index = (x[:, current_block_start:] == mask_id)
            mask_index[:, block_length:] = 0

            logits = model(x[:, current_block_start:], past_key_values=past_key_values, use_cache=True).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if factor is None:
                x0, transfer_index = get_transfer_index(logits, temperature, remasking, mask_index, 
                                                x[:, current_block_start:], num_transfer_tokens[:, i] if threshold is None else None, threshold)
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, 
                                                x[:, current_block_start:], None, factor)
            x[:, current_block_start:][transfer_index] = x0[transfer_index]
            
            i += 1


    return x, nfe

@torch.no_grad()
def generate_with_dual_cache(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking="low_confidence", mask_id=126336, threshold=None, factor=None
):
    B = prompt.shape[0]
    Lp = int(prompt.shape[1])  # Python int, not Tensor
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    # x: (B, Lp + gen_length)
    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :Lp] = prompt

    nfe = 0

    for nb in range(num_blocks):
        s = Lp + nb * block_length
        e = s + block_length

        # Masks/indices for the current block
        block_mask_index = (x[:, s:e] == mask_id)  # (B, block_length)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)  # (B, steps_per_block)

        # 1) Warm KV-cache on the full prefix once per block
        out_full = model(x, use_cache=True)
        past_key_values = out_full.past_key_values
        nfe += 1

        # Build a replace_position tensor indicating the block range (static slice)
        replace_position = torch.zeros_like(x, dtype=torch.bool)
        replace_position[:, s:e] = True  # boolean mask (not a dynamic slice bound)

        # Step 0: do an initial transfer on the full logits
        global_mask_index = (x == mask_id)
        # Do not touch beyond current block in this phase
        global_mask_index[:, e:] = False

        if factor is None:
            quota0 = None if threshold is not None else num_transfer_tokens[:, 0]  # (B,)
            x0, transfer_index = get_transfer_index(
                out_full.logits, temperature, remasking, global_mask_index, x, quota0, threshold
            )
        else:
            x0, transfer_index = get_transfer_index_dynamic(
                out_full.logits, temperature, remasking, global_mask_index, x, None, factor
            )

        # In-place update via torch.where (no tensor-slice assignment with mask)
        x = torch.where(transfer_index, x0, x)

        # 2) Semi-autoregressive refinement, fixed number of steps (graph-friendly)
        #    Each iteration runs on the current block with KV-cache and replace_position
        for i in range(1, steps_per_block):
            # Evaluate logits only for current block with cache
            if (x[:, s:e] == mask_id).sum() == 0:
                break
            logits_blk = model(
                x[:, s:e], past_key_values=past_key_values, use_cache=True, replace_position=replace_position
            ).logits  # shape expected by get_transfer_index*

            # Mask and quota for this step (all tensor ops)
            mask_blk = (x[:, s:e] == mask_id)  # (B, block_length)

            if factor is None:
                quota_i = None if threshold is not None else num_transfer_tokens[:, i]  # (B,)
                x0_blk, transfer_idx_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], quota_i, threshold
                )
            else:
                x0_blk, transfer_idx_blk = get_transfer_index_dynamic(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], None, factor
                )

            # Merge back into x[:, s:e] using torch.where (no masked slice assignment)
            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_idx_blk, x0_blk, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)  # static concatenation

            nfe += 1

    return x, nfe



def get_transfer_index(
    logits: torch.Tensor,
    temperature: float,
    remasking: str,
    mask_index: torch.Tensor,   # (B, L) bool
    x: torch.Tensor,            # (B, L) long
    num_transfer_tokens,        # (B,) or (B,1) long tensor, or None when threshold is used
    threshold: float = None,
    confidence_bonus: torch.Tensor = None,  # (B, L) optional bonus to add to confidence
    bonus_mode: str = 'additive',  # 'additive', 'multiplicative', or 'hybrid'
):
    """
    Returns:
        x0: (B, L) long — proposed tokens
        transfer_index: (B, L) bool — which positions to update this step
    """
    # 1) Sample proposal x0
    # Gumbel-noise for exploration; if temperature==0, add_gumbel_noise should no-op
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)  # (B, L), long

    # 2) Confidence for chosen tokens (or random)
    if remasking == "low_confidence":
        # Use higher precision for softmax stability
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)  # (B, L), float64
    elif remasking == "random":
        x0_p = torch.rand(x0.shape, device=x0.device, dtype=torch.float64)  # (B, L)
    else:
        raise NotImplementedError(remasking)

    # Only modify masked spots; keep others as original x and set their confidence to -inf
    x0 = torch.where(mask_index, x0, x)

    neg_inf = torch.tensor(torch.finfo(x0_p.dtype).min, device=x0_p.device, dtype=x0_p.dtype)
    confidence = torch.where(mask_index, x0_p, neg_inf)  # (B, L)

    # Apply confidence bonus if provided (for consistency bonus method)
    if confidence_bonus is not None:
        bonus = confidence_bonus.to(confidence.dtype)
        if bonus_mode == 'additive':
            # Additive: c' = c + bonus (baseline)
            confidence = torch.where(mask_index, confidence + bonus, confidence)
        elif bonus_mode == 'inverse':
            # Inverse-confidence weighting: 低confidence的token获得更大的bonus提升
            # 理论依据：低confidence但高consistency的token可能是模型"犹豫"但实际正确的
            # weight = 1 + (1 - c) = 2 - c, 当c=0.5时weight=1.5, 当c=0.9时weight=1.1
            weight = 2.0 - torch.clamp(confidence, min=0, max=1)
            scaled_bonus = bonus * weight
            confidence = torch.where(mask_index, confidence + scaled_bonus, confidence)
        elif bonus_mode == 'gap':
            # Gap-aware bonus: 越接近threshold的token获得更大的bonus
            # 理论依据：刚好在threshold边缘的token最需要帮助
            # 假设threshold=0.9, gap = 0.9 - c
            gap = 0.9 - torch.clamp(confidence, min=0, max=0.9)  # gap ∈ [0, 0.9]
            # gap_factor: gap小(接近threshold)时factor大，gap大(远离threshold)时factor小
            # 当gap=0时factor=2, 当gap=0.4时factor=1
            gap_factor = 2.0 - torch.clamp(gap * 2.5, max=1.0)
            scaled_bonus = bonus * gap_factor
            confidence = torch.where(mask_index, confidence + scaled_bonus, confidence)
        elif bonus_mode == 'margin':
            # Margin-aware bonus: 根据离threshold的"边际"调整bonus
            # 理论依据：接近threshold边缘的token最受益于小的push
            # 对于confidence在[0.7, 0.95]范围内的token，给予渐变的放大
            threshold_val = 0.9
            # 计算到threshold的距离，越近factor越大
            dist_to_thresh = torch.abs(confidence - threshold_val)
            # 在threshold附近(dist<0.15)时，factor从2渐变到1
            margin_factor = torch.where(
                dist_to_thresh < 0.15,
                2.0 - dist_to_thresh / 0.15,  # 距离0时factor=2，距离0.15时factor=1
                torch.ones_like(dist_to_thresh)
            )
            scaled_bonus = bonus * margin_factor
            confidence = torch.where(mask_index, confidence + scaled_bonus, confidence)
        elif bonus_mode == 'threshold_boost':
            # Threshold boost: 对于接近但未超过threshold的token，给额外boost
            # 理论依据：帮助"差一点"就能超过threshold的token
            threshold_val = 0.9
            near_threshold = (confidence > threshold_val - 0.15) & (confidence < threshold_val)
            extra_boost = torch.where(near_threshold, bonus * 0.5, torch.zeros_like(bonus))
            confidence = torch.where(mask_index, confidence + bonus + extra_boost, confidence)
        else:
            raise ValueError(f"Unknown bonus_mode: {bonus_mode}")

    # 3) Pick positions to transfer (vectorized)
    if threshold is not None:
        # Transfer all masked positions whose confidence >= threshold
        # (No top-k; purely threshold-based)
        transfer_index = mask_index & (confidence >= threshold)

        # at least one token is transferred "always unmask max c^i"
        max_conf_indices = torch.argmax(confidence, dim=1, keepdim=True) # (B, 1)
        force_mask = torch.zeros_like(transfer_index).scatter_(1, max_conf_indices, True)

        # (Above Threshold) OR (Is Max Confidence)
        transfer_index = transfer_index | force_mask

        # Safety: do not unmask something that was not masked (consider fully unmasked rows)
        transfer_index = transfer_index & mask_index

        return x0, transfer_index

    # Else: per-row top-k with varying k (num_transfer_tokens), fully batched
    if num_transfer_tokens is None:
        raise ValueError("num_transfer_tokens must be a tensor when threshold is None.")

    # Ensure shape (B,) long
    if num_transfer_tokens.dim() == 2 and num_transfer_tokens.size(1) == 1:
        num_transfer_tokens = num_transfer_tokens.squeeze(1)
    num_transfer_tokens = num_transfer_tokens.to(dtype=torch.long, device=confidence.device)
    num_transfer_tokens = torch.clamp(num_transfer_tokens, min=0)

    # Sort confidences descending (masked positions are valid; others are -inf)
    # idx: (B, L) gives positions in original sequence sorted by confidence
    values, idx = torch.sort(confidence, dim=1, descending=True)

    B, L = confidence.shape
    # Build a mask that is True for the first k[b] columns in each row (sorted order)
    cols = torch.arange(L, device=confidence.device).unsqueeze(0).expand(B, L)   # (B, L)
    k_expanded = num_transfer_tokens.unsqueeze(1).expand(B, L)                   # (B, L)
    select_sorted = cols < k_expanded                                            # (B, L) bool

    # Scatter the sorted True/False back to original column order
    # Use integer scatter then cast to bool (scatter_ on bool can be finicky across versions)
    transfer_int = torch.zeros(B, L, device=confidence.device, dtype=torch.int8) # (B, L)
    transfer_int = transfer_int.scatter(1, idx, select_sorted.to(torch.int8))
    transfer_index = transfer_int.bool() & mask_index  # ensure we never select unmasked

    return x0, transfer_index

def get_embedding_layer(model):
    """
    Get the embedding layer from the model, handling various wrapper cases.

    Handles:
    - Direct LLaDAModelLM: model.model.transformer.wte
    - Accelerate wrapped: model.module.model.transformer.wte
    - Other wrappers with get_input_embeddings method
    """
    # Try using get_input_embeddings method first (most reliable)
    if hasattr(model, 'get_input_embeddings'):
        embed = model.get_input_embeddings()
        if embed is not None:
            return embed

    # Handle accelerate/DDP wrapped models
    if hasattr(model, 'module'):
        return get_embedding_layer(model.module)

    # Direct access patterns for LLaDAModelLM
    if hasattr(model, 'model') and hasattr(model.model, 'transformer') and hasattr(model.model.transformer, 'wte'):
        return model.model.transformer.wte

    if hasattr(model, 'transformer') and hasattr(model.transformer, 'wte'):
        return model.transformer.wte

    raise ValueError("Cannot find embedding layer in model")


def add_dirichlet_noise(probs, dirichlet_alpha=1.0):
    """
    Add Dirichlet noise to probability distribution.

    IMPORTANT: This should be applied to ALREADY-FILTERED top-k probabilities,
    not to the full vocabulary. Applying to full vocab destroys the model's
    learned distribution.

    Args:
        probs: (B, L, K) top-k probability distribution (after filtering)
        dirichlet_alpha: concentration parameter multiplier (default 1.0)
                        Higher alpha = less noise (closer to original dist)
                        Lower alpha = more noise (more uniform)

    Returns:
        noisy_probs: probability distribution with Dirichlet noise
    """
    # Use probs as concentration parameters scaled by alpha
    # Dirichlet can be sampled via normalized Gamma samples
    conc = probs * dirichlet_alpha + 1e-10  # add small epsilon to avoid zero concentration
    gamma_dist = torch.distributions.Gamma(conc, torch.ones_like(conc))
    gamma_samples = gamma_dist.sample()
    noisy_probs = gamma_samples / gamma_samples.sum(dim=-1, keepdim=True)
    return noisy_probs


def add_gumbel_softmax_noise(probs, gumbel_temperature=1.0):
    """
    Add Gumbel-Softmax noise to probability distribution.

    Args:
        probs: (B, L, K) probability distribution
        gumbel_temperature: temperature for Gumbel-Softmax (default 1.0)

    Returns:
        noisy_probs: probability distribution with Gumbel noise
        sorted_indices: indices to reorder the original tokens
    """
    # Convert to log space
    logits = torch.log(probs.clamp(min=1e-10))

    # Sample Gumbel noise: -log(-log(U)) where U ~ Uniform(0,1)
    gumbels = -torch.empty_like(logits).exponential_().log()  # ~Gumbel(0,1)

    # Add noise and apply temperature
    gumbels = (logits + gumbels) / gumbel_temperature  # ~Gumbel(logits, tau)

    # Apply softmax to get new probabilities
    noisy_probs = F.softmax(gumbels, dim=-1)

    # Sort by new probabilities (descending) to reorder tokens
    sorted_probs, sorted_indices = torch.sort(noisy_probs, dim=-1, descending=True)

    return sorted_probs, sorted_indices


def get_weighted_embedding(model, logits, topk=5, temperature=1.0,
                           add_noise_dirichlet=False, dirichlet_alpha=1.0,
                           add_noise_gumbel=False, gumbel_temperature=1.0):
    """
    Compute weighted soft embeddings from top-k probabilities.

    Args:
        model: LLaDA model with embedding layer at model.transformer.wte
        logits: (B, L, V) logits from model
        topk: number of top tokens to use for weighted embedding
        temperature: temperature for softmax (default 1.0)
        add_noise_dirichlet: whether to add Dirichlet noise (default False)
        dirichlet_alpha: Dirichlet concentration parameter (default 1.0)
        add_noise_gumbel: whether to add Gumbel-Softmax noise (default False)
        gumbel_temperature: Gumbel-Softmax temperature (default 1.0)

    Returns:
        soft_embeds: (B, L, D) weighted embeddings
        topk_probs: (B, L, K) top-k probabilities
        topk_indices: (B, L, K) top-k token indices
    """
    # Get embedding layer
    embed_layer = get_embedding_layer(model)

    # Get probabilities
    probs = F.softmax(logits / temperature, dim=-1)  # (B, L, V)

    # Get top-k probabilities and indices FIRST (before any noise)
    topk_probs, topk_indices = torch.topk(probs, k=topk, dim=-1)  # (B, L, K)

    # Normalize top-k probs to sum to 1
    topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # (B, L, K)

    # Apply Dirichlet noise AFTER top-k selection (on filtered probs only)
    # This matches Soft-Thinking's approach: noise is applied to already-filtered distribution
    if add_noise_dirichlet:
        topk_probs = add_dirichlet_noise(topk_probs, dirichlet_alpha)

    # Apply Gumbel-Softmax noise after top-k selection
    if add_noise_gumbel:
        sorted_probs, sorted_indices = add_gumbel_softmax_noise(topk_probs, gumbel_temperature)
        # Reorder topk_indices according to new probability ranking
        topk_indices = torch.gather(topk_indices, dim=-1, index=sorted_indices)
        topk_probs = sorted_probs

    # Get embeddings for top-k tokens: (B, L, K, D)
    topk_embeddings = embed_layer(topk_indices)

    # Weighted sum: (B, L, D)
    # Convert topk_probs to same dtype as embeddings to avoid dtype mismatch
    soft_embeds = torch.sum(
        topk_probs.unsqueeze(-1).to(topk_embeddings.dtype) * topk_embeddings,
        dim=-2
    )

    return soft_embeds, topk_probs, topk_indices


@torch.no_grad()
def generate_consistency_bonus_v1(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08
):
    """
    [备份] Parallel generation with Self Consistency Bonus only.

    在 baseline generate 基础上添加一致性加分：
    - 跟踪每个 MASK 位置的连续一致预测次数
    - 连续一致 >= min_matches 次时，给置信度加分
    - 加分后的置信度用于 transfer 决策

    Args:
        bonus_weight: 每次连续一致的加分 (default 0.02)
        min_matches: 至少连续一致多少次才开始加分 (default 2)
        max_bonus: 最大加分封顶 (default 0.08)
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    # Consistency Bonus 状态
    B = prompt.shape[0]
    Lp = prompt.shape[1]
    device = model.device
    prev_predictions = None
    consecutive_count = torch.zeros((B, Lp + gen_length), dtype=torch.long, device=device)

    for num_block in range(num_blocks):
        block_mask_index = (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, Lp + (num_block + 1) * block_length:] = 0

            # 获取当前预测
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            # 更新连续一致次数
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index
                consecutive_count = torch.where(
                    is_consistent,
                    consecutive_count + 1,
                    torch.zeros_like(consecutive_count)
                )

            prev_predictions = current_predictions.clone()

            # 计算 bonus
            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0)
            confidence_bonus = torch.clamp(effective_count.float() * bonus_weight, max=max_bonus)

            if factor is None:
                x0, transfer_index = get_transfer_index(
                    logits, temperature, remasking, mask_index, x,
                    num_transfer_tokens[:, i] if threshold is None else None,
                    threshold,
                    confidence_bonus=confidence_bonus
                )
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)

            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break

    return x, nfe


@torch.no_grad()
def generate_consistency_bonus(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04
):
    """
    Parallel generation with Self + Spatial Consistency Bonus.

    Self Consistency: 跟踪每个 MASK 位置的连续一致预测次数
    Spatial Consistency: 邻居的一致性也贡献 bonus（仅当自己 count >= 1 时生效）

    Args:
        bonus_weight: Self bonus 每次连续一致的加分 (default 0.02)
        min_matches: 至少连续一致多少次才开始加分 (default 2)
        max_bonus: Self bonus 最大加分封顶 (default 0.08)
        spatial_weight: Spatial bonus 权重 (default 0.01)
        kernel_size: 邻居窗口大小，奇数 (default 5，左右各2个邻居)
        max_spatial_bonus: Spatial bonus 最大封顶 (default 0.04)
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    # Consistency Bonus 状态
    B = prompt.shape[0]
    Lp = prompt.shape[1]
    L = Lp + gen_length
    device = model.device
    prev_predictions = None
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)

    # Spatial: 创建邻居卷积核（排除自己）
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0  # 排除自己
    num_neighbors = kernel_size - 1  # 邻居数量

    for num_block in range(num_blocks):
        block_mask_index = (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, Lp + (num_block + 1) * block_length:] = 0

            # 获取当前预测
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            # 更新连续一致次数
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index
                consecutive_count = torch.where(
                    is_consistent,
                    consecutive_count + 1,
                    torch.zeros_like(consecutive_count)
                )

            prev_predictions = current_predictions.clone()

            # 计算 Self Consistency Bonus
            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0)
            self_bonus = torch.clamp(effective_count.float() * bonus_weight, max=max_bonus)

            # 计算 Spatial Consistency Bonus
            # 使用 1D 卷积计算邻居的平均 consecutive_count
            count_float = consecutive_count.float().unsqueeze(1)  # (B, 1, L)
            neighbor_sum = F.conv1d(count_float, kernel, padding=kernel_size // 2).squeeze(1)  # (B, L)
            neighbor_avg = neighbor_sum / num_neighbors  # (B, L)

            # Spatial effective count
            spatial_effective = torch.clamp(neighbor_avg - min_matches + 1, min=0)
            spatial_bonus = torch.clamp(spatial_effective * spatial_weight, max=max_spatial_bonus)

            # 方案 B: 只有自己 count >= 1 时才给 spatial bonus
            has_self_consistency = (consecutive_count >= 1).float()
            spatial_bonus = spatial_bonus * has_self_consistency

            # 总 bonus = self + spatial
            confidence_bonus = self_bonus + spatial_bonus

            if factor is None:
                x0, transfer_index = get_transfer_index(
                    logits, temperature, remasking, mask_index, x,
                    num_transfer_tokens[:, i] if threshold is None else None,
                    threshold,
                    confidence_bonus=confidence_bonus
                )
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)

            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break

    return x, nfe


def compute_nonlinear_bonus(effective_count, bonus_weight, max_bonus, bonus_type='linear'):
    """
    Compute bonus using different functional forms.

    All functions are designed to have the same initial slope (gamma = bonus_weight)
    at x=0 for fair comparison.

    Args:
        effective_count: (k - k0)^+ where k is consecutive count, k0 is min_matches-1
        bonus_weight: scaling factor (gamma in theory)
        max_bonus: maximum bonus cap (beta_max in theory)
        bonus_type: 'linear', 'sqrt', 'log', 'tanh', 'exp', 'jump'

    Returns:
        bonus tensor with same shape as effective_count

    Theoretical properties:
        - linear: beta = gamma * x  (baseline, assumes independent observations)
        - sqrt:   beta = gamma * 2 * (sqrt(1+x) - 1)  (sublinear, correlated observations)
        - log:    beta = gamma * c * log(1 + x/c)  (sublinear, slower growth)
        - tanh:   beta = max * tanh(gamma * x / max)  (saturating, smooth)
        - exp:    beta = max * (1 - exp(-gamma * x / max))  (saturating, fast)
        - jump:   beta = 1.25*gamma + 0.75*gamma*(x-1)  (jump start, first consistency rewarded more)

    All have initial slope = gamma at x=0 (except jump which has higher initial value).
    """
    x = effective_count.float()

    if bonus_type == 'linear':
        # Linear: beta = gamma * x
        # Derivative at x=0: gamma
        bonus = x * bonus_weight

    elif bonus_type == 'sqrt':
        # Sublinear (sqrt): beta = gamma * 2 * (sqrt(1 + x) - 1)
        # Derivative: gamma * 2 * (1 / (2 * sqrt(1+x))) = gamma / sqrt(1+x)
        # At x=0: derivative = gamma  ✓
        # At x→∞: derivative → 0 (sublinear)
        bonus = 2 * (torch.sqrt(1 + x) - 1) * bonus_weight

    elif bonus_type == 'log':
        # Sublinear (log): beta = gamma * c * log(1 + x/c), where c is a scaling factor
        # We use c=2 to make log grow faster (otherwise too slow)
        # Derivative: gamma * c * (1/c) / (1 + x/c) = gamma / (1 + x/c)
        # At x=0: derivative = gamma  ✓
        c = 2.0
        bonus = c * torch.log(1 + x / c) * bonus_weight

    elif bonus_type == 'tanh':
        # Saturating (tanh): beta = max_bonus * tanh(gamma * x / max_bonus)
        # Derivative: gamma * (1 - tanh^2(...))
        # At x=0: derivative = gamma  ✓
        # At x→∞: beta → max_bonus (saturates)
        bonus = max_bonus * torch.tanh(x * bonus_weight / max_bonus)

    elif bonus_type == 'exp':
        # Saturating (exp): beta = max_bonus * (1 - exp(-gamma * x / max_bonus))
        # Derivative: gamma * exp(-gamma * x / max_bonus)
        # At x=0: derivative = gamma  ✓
        # At x→∞: beta → max_bonus (saturates)
        bonus = max_bonus * (1 - torch.exp(-x * bonus_weight / max_bonus))

    elif bonus_type == 'jump':
        # Jump Start: 首次一致给大 bonus，后续递减增长
        # 理论依据：首次一致是最有价值的信号（从不稳定→稳定的转变）
        # 后续一致提供递减的边际信息
        #
        # beta(x) = jump + (x - 1) * increment, for x >= 1
        #         = 0, for x = 0
        #
        # 参数设计：
        #   jump = 1.25 * gamma (首次比线性多25%)
        #   increment = 0.75 * gamma (后续比线性慢)
        #
        # 数值示例 (gamma=0.02):
        #   x=1: 0.025
        #   x=2: 0.040
        #   x=3: 0.055
        #   x=4: 0.070
        jump = bonus_weight * 1.25  # 首次一致的 bonus
        increment = bonus_weight * 0.75  # 后续每次增加
        bonus = torch.where(
            x >= 1,
            jump + (x - 1) * increment,
            torch.zeros_like(x)
        )

    else:
        raise ValueError(f"Unknown bonus_type: {bonus_type}")

    # Cap at max_bonus
    bonus = torch.clamp(bonus, max=max_bonus)

    return bonus


@torch.no_grad()
def generate_consistency_bonus_v2(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04,
    bonus_type='linear', bonus_mode='additive'
):
    """
    Parallel generation with Self + Spatial Consistency Bonus (v2).

    Supports multiple bonus functional forms and application modes.

    Args:
        bonus_type: Functional form of the bonus
            - 'linear': beta = gamma * k  (baseline)
            - 'sqrt': beta = gamma * sqrt(k)  (sublinear, accounts for observation correlation)
            - 'log': beta = gamma * log(k+1)  (sublinear)
            - 'tanh': beta = max * tanh(gamma * k / max)  (saturating)
            - 'exp': beta = max * (1 - exp(-gamma * k / max))  (saturating)
            - 'jump': beta = 1.25*gamma + 0.75*gamma*(k-1)  (jump start)

        bonus_mode: How to apply the bonus to confidence
            - 'additive': c' = c + bonus  (current default)
            - 'multiplicative': c' = c * (1 + bonus)  (scales with original confidence)
            - 'hybrid': c' = c * (1 + 0.5*bonus) + 0.5*bonus  (combination)
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    # Consistency Bonus state
    B = prompt.shape[0]
    Lp = prompt.shape[1]
    L = Lp + gen_length
    device = model.device
    prev_predictions = None
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)

    # Spatial: create neighbor convolution kernel (excluding self)
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0  # exclude self
    num_neighbors = kernel_size - 1

    for num_block in range(num_blocks):
        block_mask_index = (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, Lp + (num_block + 1) * block_length:] = 0

            # Get current predictions
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            # Update consecutive count
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index
                consecutive_count = torch.where(
                    is_consistent,
                    consecutive_count + 1,
                    torch.zeros_like(consecutive_count)
                )

            prev_predictions = current_predictions.clone()

            # Compute Self Consistency Bonus (using nonlinear function)
            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0)
            self_bonus = compute_nonlinear_bonus(
                effective_count, bonus_weight, max_bonus, bonus_type
            )

            # Compute Spatial Consistency Bonus
            count_float = consecutive_count.float().unsqueeze(1)  # (B, 1, L)
            neighbor_sum = F.conv1d(count_float, kernel, padding=kernel_size // 2).squeeze(1)  # (B, L)
            neighbor_avg = neighbor_sum / num_neighbors  # (B, L)

            # Spatial effective count
            spatial_effective = torch.clamp(neighbor_avg - min_matches + 1, min=0)
            spatial_bonus = compute_nonlinear_bonus(
                spatial_effective, spatial_weight, max_spatial_bonus, bonus_type
            )

            # Only give spatial bonus when self count >= 1
            has_self_consistency = (consecutive_count >= 1).float()
            spatial_bonus = spatial_bonus * has_self_consistency

            # Total bonus = self + spatial
            confidence_bonus = self_bonus + spatial_bonus

            if factor is None:
                x0, transfer_index = get_transfer_index(
                    logits, temperature, remasking, mask_index, x,
                    num_transfer_tokens[:, i] if threshold is None else None,
                    threshold,
                    confidence_bonus=confidence_bonus,
                    bonus_mode=bonus_mode
                )
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)

            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break

    return x, nfe


@torch.no_grad()
def generate_bayesian_bonus(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04,
    evidence_base=0.5, evidence_alpha=1.0, bonus_mode='additive'
):
    """
    Bayesian Evidence Accumulation for Consistency Bonus.

    Key difference from count-based:
    - Instead of count += 1, we accumulate evidence += base + alpha * (confidence - base)
    - High confidence consistency contributes more evidence
    - Low confidence consistency still contributes, but less

    Args:
        evidence_base: Base evidence per consistent step (default 0.5)
            - When alpha=0, this degrades to count-based (evidence_base acts like 1)
        evidence_alpha: Weight for confidence contribution (default 1.0)
            - evidence += base + alpha * (confidence - base)
            - Higher alpha = more weight on confidence strength

    Theoretical grounding:
        In Bayesian terms, each consistent observation provides evidence.
        The strength of evidence depends on the observation's reliability (confidence).
        累积evidence相当于后验概率的更新。
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    # Bayesian Evidence state
    B = prompt.shape[0]
    Lp = prompt.shape[1]
    L = Lp + gen_length
    device = model.device
    prev_predictions = None

    # Key change: track evidence (float) instead of count (int)
    cumulative_evidence = torch.zeros((B, L), dtype=torch.float32, device=device)
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)  # still track for spatial

    # Spatial: create neighbor convolution kernel (excluding self)
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0  # exclude self
    num_neighbors = kernel_size - 1

    for num_block in range(num_blocks):
        block_mask_index = (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, Lp + (num_block + 1) * block_length:] = 0

            # Get current predictions and their confidence
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            # Compute confidence for current predictions
            p = F.softmax(logits.to(torch.float32), dim=-1)
            current_confidence = torch.gather(p, dim=-1, index=current_predictions.unsqueeze(-1)).squeeze(-1)

            # Update evidence and count
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index

                # Bayesian evidence accumulation: evidence += base + alpha * (confidence - base)
                # This gives more weight to high-confidence consistent predictions
                evidence_contribution = evidence_base + evidence_alpha * (current_confidence - evidence_base)
                evidence_contribution = torch.clamp(evidence_contribution, min=0.1, max=2.0)  # safety clamp

                cumulative_evidence = torch.where(
                    is_consistent,
                    cumulative_evidence + evidence_contribution,
                    torch.zeros_like(cumulative_evidence)
                )

                # Also track binary count for spatial bonus
                consecutive_count = torch.where(
                    is_consistent,
                    consecutive_count + 1,
                    torch.zeros_like(consecutive_count)
                )

            prev_predictions = current_predictions.clone()

            # Compute Self Bonus using Bayesian evidence (not count!)
            # Only give bonus when count >= min_matches (same semantics as count-based)
            # Then use evidence (not count) to compute bonus magnitude
            meets_min_matches = (consecutive_count >= min_matches).float()
            # Scale evidence to be comparable with count-based bonus
            # When evidence_base=0.5, alpha=1.0: avg evidence per step ≈ 0.7 (assuming avg confidence 0.7)
            # To match count-based: effective = evidence - (min_matches - 1) * avg_contribution
            effective_evidence = torch.clamp(cumulative_evidence - (min_matches - 1) * evidence_base, min=0)
            self_bonus = effective_evidence * bonus_weight * meets_min_matches
            self_bonus = torch.clamp(self_bonus, max=max_bonus)

            # Compute Spatial Consistency Bonus (still use count-based for spatial)
            count_float = consecutive_count.float().unsqueeze(1)  # (B, 1, L)
            neighbor_sum = F.conv1d(count_float, kernel, padding=kernel_size // 2).squeeze(1)  # (B, L)
            neighbor_avg = neighbor_sum / num_neighbors  # (B, L)

            spatial_effective = torch.clamp(neighbor_avg - min_matches + 1, min=0)
            spatial_bonus = spatial_effective * spatial_weight
            spatial_bonus = torch.clamp(spatial_bonus, max=max_spatial_bonus)

            # Only give spatial bonus when self has consistency
            has_self_consistency = (consecutive_count >= 1).float()
            spatial_bonus = spatial_bonus * has_self_consistency

            # Total bonus = self (Bayesian) + spatial
            confidence_bonus = self_bonus + spatial_bonus

            if factor is None:
                x0, transfer_index = get_transfer_index(
                    logits, temperature, remasking, mask_index, x,
                    num_transfer_tokens[:, i] if threshold is None else None,
                    threshold,
                    confidence_bonus=confidence_bonus,
                    bonus_mode=bonus_mode
                )
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)

            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break

    return x, nfe


@torch.no_grad()
def generate_entropy_bonus(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04,
    entropy_weight=0.1, bonus_mode='additive'
):
    """
    Entropy Reduction Bonus: combines count-based consistency with entropy reduction.

    Key insight: Consistency is valuable because it REDUCES UNCERTAINTY.
    We measure this directly via entropy reduction.

    bonus = γ × count + β × cumulative_entropy_reduction

    Theoretical grounding (Information Theory):
        - Entropy H = -∑ p_i log(p_i) measures uncertainty
        - When H decreases, the model becomes more certain
        - Entropy reduction = information gain about the correct token
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    B = prompt.shape[0]
    Lp = prompt.shape[1]
    L = Lp + gen_length
    device = model.device

    prev_predictions = None
    prev_entropy = None
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)
    cumulative_entropy_reduction = torch.zeros((B, L), dtype=torch.float32, device=device)

    # Spatial kernel
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0
    num_neighbors = kernel_size - 1

    for num_block in range(num_blocks):
        block_mask_index = (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, Lp + (num_block + 1) * block_length:] = 0

            # Compute softmax probabilities
            p = F.softmax(logits.to(torch.float32), dim=-1)

            # Compute entropy: H = -∑ p_i log(p_i)
            # Use log base 2 for interpretability (bits)
            log_p = torch.log2(p + 1e-10)
            current_entropy = -torch.sum(p * log_p, dim=-1)  # (B, L)

            # Get current predictions
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            # Update consecutive count and entropy reduction
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index

                # Update consecutive count
                consecutive_count = torch.where(
                    is_consistent,
                    consecutive_count + 1,
                    torch.zeros_like(consecutive_count)
                )

                # Compute entropy reduction (positive = entropy decreased = more certain)
                entropy_reduction = prev_entropy - current_entropy  # (B, L)
                entropy_reduction = torch.clamp(entropy_reduction, min=0)  # Only count reductions

                # Accumulate entropy reduction only when consistent
                cumulative_entropy_reduction = torch.where(
                    is_consistent,
                    cumulative_entropy_reduction + entropy_reduction,
                    torch.zeros_like(cumulative_entropy_reduction)  # Reset if inconsistent
                )

            prev_predictions = current_predictions.clone()
            prev_entropy = current_entropy.clone()

            # Compute Self Bonus: count-based + entropy-based
            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0).float()
            count_bonus = effective_count * bonus_weight

            # Entropy bonus: reward positions where entropy decreased
            entropy_bonus = cumulative_entropy_reduction * entropy_weight

            # Combined self bonus
            self_bonus = count_bonus + entropy_bonus
            self_bonus = torch.clamp(self_bonus, max=max_bonus)

            # Compute Spatial Consistency Bonus
            count_float = consecutive_count.float().unsqueeze(1)
            neighbor_sum = F.conv1d(count_float, kernel, padding=kernel_size // 2).squeeze(1)
            neighbor_avg = neighbor_sum / num_neighbors

            spatial_effective = torch.clamp(neighbor_avg - min_matches + 1, min=0)
            spatial_bonus = spatial_effective * spatial_weight
            spatial_bonus = torch.clamp(spatial_bonus, max=max_spatial_bonus)

            has_self_consistency = (consecutive_count >= 1).float()
            spatial_bonus = spatial_bonus * has_self_consistency

            # Total bonus
            confidence_bonus = self_bonus + spatial_bonus

            if factor is None:
                x0, transfer_index = get_transfer_index(
                    logits, temperature, remasking, mask_index, x,
                    num_transfer_tokens[:, i] if threshold is None else None,
                    threshold,
                    confidence_bonus=confidence_bonus,
                    bonus_mode=bonus_mode
                )
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)

            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break

    return x, nfe


@torch.no_grad()
def generate_trend_bonus(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04,
    trend_weight=0.5, bonus_mode='additive'
):
    """
    Confidence Trend Bonus: modulates bonus based on confidence trajectory.

    Key insight:
    - Consistency + rising confidence = strong signal (model becoming more certain)
    - Consistency + falling confidence = weaker signal (model might be stuck in wrong prediction)

    bonus = γ × count × (1 + α × trend)
    where trend = (current_conf - prev_conf)

    Theoretical grounding:
        - First derivative of confidence indicates learning/convergence rate
        - Positive trend = model is converging to this prediction
        - Negative trend = model is uncertain, may flip
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    B = prompt.shape[0]
    Lp = prompt.shape[1]
    L = Lp + gen_length
    device = model.device

    prev_predictions = None
    prev_confidence = None
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)
    cumulative_trend = torch.zeros((B, L), dtype=torch.float32, device=device)

    # Spatial kernel
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0
    num_neighbors = kernel_size - 1

    for num_block in range(num_blocks):
        block_mask_index = (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            logits = model(x).logits
            mask_index[:, Lp + (num_block + 1) * block_length:] = 0

            # Get current predictions and confidence
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            p = F.softmax(logits.to(torch.float32), dim=-1)
            current_confidence = torch.gather(p, dim=-1, index=current_predictions.unsqueeze(-1)).squeeze(-1)

            # Update consecutive count and trend
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index

                # Update consecutive count
                consecutive_count = torch.where(
                    is_consistent,
                    consecutive_count + 1,
                    torch.zeros_like(consecutive_count)
                )

                # Compute confidence trend (positive = confidence increasing)
                trend = current_confidence - prev_confidence  # (B, L)

                # Accumulate trend only when consistent
                cumulative_trend = torch.where(
                    is_consistent,
                    cumulative_trend + trend,
                    torch.zeros_like(cumulative_trend)
                )

            prev_predictions = current_predictions.clone()
            prev_confidence = current_confidence.clone()

            # Compute Self Bonus with trend modulation
            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0).float()

            # Trend factor: 1 + α × avg_trend
            # avg_trend = cumulative_trend / count (避免除零)
            avg_trend = torch.where(
                consecutive_count > 0,
                cumulative_trend / consecutive_count.float(),
                torch.zeros_like(cumulative_trend)
            )
            # Clamp trend factor to [0.5, 1.5] to avoid extreme values
            trend_factor = torch.clamp(1 + trend_weight * avg_trend * 10, min=0.5, max=1.5)

            # Modulated bonus
            self_bonus = effective_count * bonus_weight * trend_factor
            self_bonus = torch.clamp(self_bonus, max=max_bonus)

            # Compute Spatial Consistency Bonus
            count_float = consecutive_count.float().unsqueeze(1)
            neighbor_sum = F.conv1d(count_float, kernel, padding=kernel_size // 2).squeeze(1)
            neighbor_avg = neighbor_sum / num_neighbors

            spatial_effective = torch.clamp(neighbor_avg - min_matches + 1, min=0)
            spatial_bonus = spatial_effective * spatial_weight
            spatial_bonus = torch.clamp(spatial_bonus, max=max_spatial_bonus)

            has_self_consistency = (consecutive_count >= 1).float()
            spatial_bonus = spatial_bonus * has_self_consistency

            # Total bonus
            confidence_bonus = self_bonus + spatial_bonus

            if factor is None:
                x0, transfer_index = get_transfer_index(
                    logits, temperature, remasking, mask_index, x,
                    num_transfer_tokens[:, i] if threshold is None else None,
                    threshold,
                    confidence_bonus=confidence_bonus,
                    bonus_mode=bonus_mode
                )
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)

            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, Lp + num_block * block_length: Lp + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break

    return x, nfe


def generate_trend_bonus_with_cache(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04,
    trend_weight=0.5, bonus_mode='additive'
):
    """
    Confidence Trend Bonus with Prefix Cache support.

    Same as generate_trend_bonus but uses KV cache to speed up inference.
    The trend bonus logic is unchanged - only the forward pass is optimized.

    Key: First step of each block passes FULL sequence to get proper context,
    then truncates cache and uses only suffix for subsequent steps.
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0

    B = prompt.shape[0]
    Lp = prompt.shape[1]
    L = Lp + gen_length
    device = model.device

    # Only track current block's state to save memory
    prev_pred_block = torch.zeros((B, block_length), dtype=torch.long, device=device)
    prev_conf_block = torch.zeros((B, block_length), dtype=torch.float32, device=device)
    consecutive_count_block = torch.zeros((B, block_length), dtype=torch.long, device=device)
    cumulative_trend_block = torch.zeros((B, block_length), dtype=torch.float32, device=device)

    # Spatial kernel
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0
    num_neighbors = kernel_size - 1

    for num_block in range(num_blocks):
        current_block_start = Lp + num_block * block_length
        current_block_end = current_block_start + block_length

        # Reset block-level tracking for new block
        prev_pred_block.zero_()
        prev_conf_block.zero_()
        consecutive_count_block.zero_()
        cumulative_trend_block.zero_()

        block_mask_index = (x[:, current_block_start:current_block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        # ===== First step: Pass FULL sequence to get proper context =====
        with torch.no_grad():
            output = model(x, use_cache=True)
            past_key_values = output.past_key_values
            logits_full = output.logits  # (B, L, vocab)
            del output
        nfe += 1

        # Truncate cache to before current block
        new_past_key_values = []
        for layer_idx in range(len(past_key_values)):
            new_past_key_values.append(())
            for kv_idx in range(len(past_key_values[layer_idx])):
                new_past_key_values[layer_idx] += (past_key_values[layer_idx][kv_idx][:, :, :current_block_start],)
        past_key_values = new_past_key_values

        # Build mask_index for full sequence (but only unmask up to current block)
        mask_index_full = (x == mask_id)
        mask_index_full[:, current_block_end:] = 0
        block_mask = mask_index_full[:, current_block_start:current_block_end]

        # Extract block logits from full logits
        logits_block = logits_full[:, current_block_start:current_block_end, :]

        # Process first step
        logits_with_noise_block = add_gumbel_noise(logits_block, temperature=temperature)
        current_pred_block = torch.argmax(logits_with_noise_block, dim=-1)

        p_block = F.softmax(logits_block.to(torch.float32), dim=-1)
        current_conf_block = torch.gather(p_block, dim=-1, index=current_pred_block.unsqueeze(-1)).squeeze(-1)

        # Update prev for next iteration (first step, no consistency check)
        prev_pred_block = current_pred_block.clone()
        prev_conf_block = current_conf_block.clone()

        # First step: no bonus accumulated yet
        confidence_bonus_block = torch.zeros_like(current_conf_block)

        # Get transfer index for first step
        if factor is None:
            x0_block, transfer_index_block = get_transfer_index(
                logits_block, temperature, remasking, block_mask,
                x[:, current_block_start:current_block_end],
                num_transfer_tokens[:, 0] if threshold is None else None,
                threshold,
                confidence_bonus=confidence_bonus_block,
                bonus_mode=bonus_mode
            )
        else:
            x0_block, transfer_index_block = get_transfer_index_dynamic(
                logits_block, temperature, remasking, block_mask,
                x[:, current_block_start:current_block_end], None, factor
            )

        x[:, current_block_start:current_block_end][transfer_index_block] = x0_block[transfer_index_block]

        # Free full logits memory
        del logits_full, logits_block, p_block
        torch.cuda.empty_cache()

        # Check if block is done after first step
        if (x[:, current_block_start:current_block_end] == mask_id).sum() == 0:
            del past_key_values
            torch.cuda.empty_cache()
            continue

        # ===== Subsequent steps: Use cached prefix, only pass suffix =====
        i = 1
        while True:
            # Mask index for current block only (using suffix positions)
            block_mask = (x[:, current_block_start:current_block_end] == mask_id)

            # Forward pass: pass all positions from current_block_start onwards
            with torch.no_grad():
                output = model(x[:, current_block_start:], past_key_values=past_key_values, use_cache=True)
                logits_suffix = output.logits  # (B, L - current_block_start, vocab)
                del output
            nfe += 1

            # Extract only current block from suffix logits
            logits_block = logits_suffix[:, :block_length, :]

            # Process current block
            logits_with_noise_block = add_gumbel_noise(logits_block, temperature=temperature)
            current_pred_block = torch.argmax(logits_with_noise_block, dim=-1)

            p_block = F.softmax(logits_block.to(torch.float32), dim=-1)
            current_conf_block = torch.gather(p_block, dim=-1, index=current_pred_block.unsqueeze(-1)).squeeze(-1)

            # Update consistency tracking
            is_consistent = (current_pred_block == prev_pred_block) & block_mask

            consecutive_count_block = torch.where(
                is_consistent,
                consecutive_count_block + 1,
                torch.zeros_like(consecutive_count_block)
            )

            trend = current_conf_block - prev_conf_block
            cumulative_trend_block = torch.where(
                is_consistent,
                cumulative_trend_block + trend,
                torch.zeros_like(cumulative_trend_block)
            )

            # Update prev for next iteration
            prev_pred_block = current_pred_block.clone()
            prev_conf_block = current_conf_block.clone()

            # Compute Self Bonus with trend modulation
            effective_count = torch.clamp(consecutive_count_block - min_matches + 1, min=0).float()
            avg_trend = torch.where(
                consecutive_count_block > 0,
                cumulative_trend_block / consecutive_count_block.float(),
                torch.zeros_like(cumulative_trend_block)
            )
            trend_factor = torch.clamp(1 + trend_weight * avg_trend * 10, min=0.5, max=1.5)

            self_bonus = effective_count * bonus_weight * trend_factor
            self_bonus = torch.clamp(self_bonus, max=max_bonus)

            # Compute Spatial Consistency Bonus (within block)
            count_float = consecutive_count_block.float().unsqueeze(1)
            neighbor_sum = F.conv1d(count_float, kernel, padding=kernel_size // 2).squeeze(1)
            neighbor_avg = neighbor_sum / num_neighbors
            spatial_effective = torch.clamp(neighbor_avg - min_matches + 1, min=0)
            spatial_bonus = torch.clamp(spatial_effective * spatial_weight, max=max_spatial_bonus)
            spatial_bonus = spatial_bonus * (consecutive_count_block >= 1).float()

            confidence_bonus = self_bonus + spatial_bonus

            # Get transfer index
            if factor is None:
                x0_block, transfer_index_block = get_transfer_index(
                    logits_block, temperature, remasking, block_mask,
                    x[:, current_block_start:current_block_end],
                    num_transfer_tokens[:, i] if threshold is None else None,
                    threshold,
                    confidence_bonus=confidence_bonus,
                    bonus_mode=bonus_mode
                )
            else:
                x0_block, transfer_index_block = get_transfer_index_dynamic(
                    logits_block, temperature, remasking, block_mask,
                    x[:, current_block_start:current_block_end], None, factor
                )

            x[:, current_block_start:current_block_end][transfer_index_block] = x0_block[transfer_index_block]

            del logits_suffix, logits_block, p_block
            torch.cuda.empty_cache()

            i += 1
            if (x[:, current_block_start:current_block_end] == mask_id).sum() == 0:
                break

        # Clean up cache for this block
        del past_key_values
        torch.cuda.empty_cache()

    return x, nfe


@torch.no_grad()
def generate_trend_bonus_with_dual_cache(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking='low_confidence', mask_id=126336, threshold=None, factor=None,
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04,
    trend_weight=0.5, bonus_mode='additive'
):
    """
    Confidence Trend Bonus with Dual Cache support.

    Combines trend bonus tracking with dual cache optimization.
    Uses replace_position for efficient cache utilization.
    """
    B = prompt.shape[0]
    Lp = int(prompt.shape[1])
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    # x: (B, Lp + gen_length)
    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :Lp] = prompt

    nfe = 0
    device = model.device

    # Block-level tracking for trend bonus
    prev_pred_block = torch.zeros((B, block_length), dtype=torch.long, device=device)
    prev_conf_block = torch.zeros((B, block_length), dtype=torch.float32, device=device)
    consecutive_count_block = torch.zeros((B, block_length), dtype=torch.long, device=device)
    cumulative_trend_block = torch.zeros((B, block_length), dtype=torch.float32, device=device)

    # Spatial kernel
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0
    num_neighbors = kernel_size - 1

    for nb in range(num_blocks):
        s = Lp + nb * block_length
        e = s + block_length

        # Reset block-level tracking for new block
        prev_pred_block.zero_()
        prev_conf_block.zero_()
        consecutive_count_block.zero_()
        cumulative_trend_block.zero_()

        # Masks/indices for the current block
        block_mask_index = (x[:, s:e] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        # 1) Warm KV-cache on the full prefix once per block
        out_full = model(x, use_cache=True)
        past_key_values = out_full.past_key_values
        nfe += 1

        # Build a replace_position tensor indicating the block range
        replace_position = torch.zeros_like(x, dtype=torch.bool)
        replace_position[:, s:e] = True

        # Step 0: do an initial transfer on the FULL logits (important!)
        global_mask_index = (x == mask_id)
        global_mask_index[:, e:] = False

        # Extract block logits for confidence tracking
        logits_block = out_full.logits[:, s:e, :]

        # Process first step - compute predictions and confidence for block
        logits_with_noise_block = add_gumbel_noise(logits_block, temperature=temperature)
        current_pred_block = torch.argmax(logits_with_noise_block, dim=-1)

        p_block = F.softmax(logits_block.to(torch.float32), dim=-1)
        current_conf_block = torch.gather(p_block, dim=-1, index=current_pred_block.unsqueeze(-1)).squeeze(-1)

        # Update prev for next iteration (first step, no consistency check)
        prev_pred_block = current_pred_block.clone()
        prev_conf_block = current_conf_block.clone()

        # First step: use FULL logits for transfer (like original dual_cache)
        # No bonus accumulated yet
        if factor is None:
            quota0 = None if threshold is not None else num_transfer_tokens[:, 0]
            x0, transfer_index = get_transfer_index(
                out_full.logits, temperature, remasking, global_mask_index,
                x, quota0, threshold
            )
        else:
            x0, transfer_index = get_transfer_index_dynamic(
                out_full.logits, temperature, remasking, global_mask_index,
                x, None, factor
            )

        # Update x using torch.where on FULL sequence (like original)
        x = torch.where(transfer_index, x0, x)

        del out_full, logits_block, p_block
        torch.cuda.empty_cache()

        # Check if block is done after first step
        if (x[:, s:e] == mask_id).sum() == 0:
            continue

        # 2) Semi-autoregressive refinement with trend bonus
        for i in range(1, steps_per_block):
            if (x[:, s:e] == mask_id).sum() == 0:
                break

            # Evaluate logits only for current block with cache and replace_position
            output = model(
                x[:, s:e], past_key_values=past_key_values, use_cache=True, replace_position=replace_position
            )
            logits_block = output.logits
            nfe += 1

            block_mask = (x[:, s:e] == mask_id)

            # Process current block
            logits_with_noise_block = add_gumbel_noise(logits_block, temperature=temperature)
            current_pred_block = torch.argmax(logits_with_noise_block, dim=-1)

            p_block = F.softmax(logits_block.to(torch.float32), dim=-1)
            current_conf_block = torch.gather(p_block, dim=-1, index=current_pred_block.unsqueeze(-1)).squeeze(-1)

            # Update consistency tracking
            is_consistent = (current_pred_block == prev_pred_block) & block_mask

            consecutive_count_block = torch.where(
                is_consistent,
                consecutive_count_block + 1,
                torch.zeros_like(consecutive_count_block)
            )

            trend = current_conf_block - prev_conf_block
            cumulative_trend_block = torch.where(
                is_consistent,
                cumulative_trend_block + trend,
                torch.zeros_like(cumulative_trend_block)
            )

            # Update prev for next iteration
            prev_pred_block = current_pred_block.clone()
            prev_conf_block = current_conf_block.clone()

            # Compute Self Bonus with trend modulation
            effective_count = torch.clamp(consecutive_count_block - min_matches + 1, min=0).float()
            avg_trend = torch.where(
                consecutive_count_block > 0,
                cumulative_trend_block / consecutive_count_block.float(),
                torch.zeros_like(cumulative_trend_block)
            )
            trend_factor = torch.clamp(1 + trend_weight * avg_trend * 10, min=0.5, max=1.5)

            self_bonus = effective_count * bonus_weight * trend_factor
            self_bonus = torch.clamp(self_bonus, max=max_bonus)

            # Compute Spatial Consistency Bonus (within block)
            count_float = consecutive_count_block.float().unsqueeze(1)
            neighbor_sum = F.conv1d(count_float, kernel, padding=kernel_size // 2).squeeze(1)
            neighbor_avg = neighbor_sum / num_neighbors
            spatial_effective = torch.clamp(neighbor_avg - min_matches + 1, min=0)
            spatial_bonus = torch.clamp(spatial_effective * spatial_weight, max=max_spatial_bonus)
            spatial_bonus = spatial_bonus * (consecutive_count_block >= 1).float()

            confidence_bonus = self_bonus + spatial_bonus

            # Get transfer index
            if factor is None:
                quota_i = None if threshold is not None else num_transfer_tokens[:, i]
                x0_block, transfer_index_block = get_transfer_index(
                    logits_block, temperature, remasking, block_mask,
                    x[:, s:e], quota_i, threshold,
                    confidence_bonus=confidence_bonus,
                    bonus_mode=bonus_mode
                )
            else:
                x0_block, transfer_index_block = get_transfer_index_dynamic(
                    logits_block, temperature, remasking, block_mask,
                    x[:, s:e], None, factor
                )

            # Merge back into x using torch.where
            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_index_block, x0_block, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)

            del output, logits_block, p_block
            torch.cuda.empty_cache()

    return x, nfe


def get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, num_transfer_tokens, factor=1):
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1) # b, l
    if remasking == 'low_confidence':
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.squeeze(
            torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
    elif remasking == 'random':
        x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
    else:
        raise NotImplementedError(remasking)
    
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    
    for j in range(confidence.shape[0]):
        num_tokens = int(num_transfer_tokens[j].item())
        if num_tokens == 0:
            continue
        
        ns=list(range(1,num_transfer_tokens[j]+1))
        es=[factor/(n+1) for n in ns]
        threshs=[1-e for e in es]

        # at least one token is transferred
        threshs[0]=-1
        sorted_confidence=torch.sort(confidence[j][mask_index[j]],dim=-1,descending=True)[0]
        assert len(sorted_confidence)==len(threshs)
        for top_i in range(len(threshs)):
            if sorted_confidence[top_i]<threshs[top_i]:
                break

        if top_i == 0 or top_i == len(threshs)-1:
            top_i+=1

        _, select_index = torch.topk(confidence[j], k=top_i)
        transfer_index[j, select_index] = True

    return x0, transfer_index

def main():
    device = 'cuda'

    # model = LLaDAModelLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    # tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)

    model = LLaDAModelLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)
    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    m = [{"role": "user", "content": prompt}, ]
    prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)

    input_ids = tokenizer(prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    with torch.inference_mode():
        nvtx.range_push("INFER")

        out = generate_with_dual_cache(model, input_ids, steps=128, gen_length=128, block_length=32, temperature=0., remasking='low_confidence')
    
        torch.cuda.synchronize()
        nvtx.range_pop()
    print(tokenizer.batch_decode(out[0][:, input_ids.shape[1]:], skip_special_tokens=True)[0])

if __name__ == '__main__':
    main()
