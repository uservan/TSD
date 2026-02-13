"""
Experiment: Confidence Heatmap Visualization
Using original generate_trend_bonus implementation
Supports multi-GPU parallel processing
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from tqdm import tqdm
import os
import json
from datetime import datetime
import torch.multiprocessing as mp
from functools import partial

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12


def add_gumbel_noise(logits, temperature=0.):
    """Add Gumbel noise for sampling"""
    if temperature == 0:
        return logits
    return logits + temperature * torch.distributions.Gumbel(0, 1).sample(logits.shape).to(logits.device)


@torch.no_grad()
def decode_fixed_step(model, prompt, gen_length=256, block_length=64, temperature=0., mask_id=126336):
    """
    Baseline 1: Fixed-step single token decoding with block structure.
    Each step decodes exactly 1 token (the one with highest confidence) within current block.
    Uses block_length for fair comparison with ours method.
    Returns confidence_map[step, position] for heatmap visualization.
    """
    B, Lp = prompt.shape
    L = Lp + gen_length
    device = model.device

    # Initialize all generation positions as masked
    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    # For heatmap: record confidence at each step
    confidence_history = []
    step_count = 0
    max_steps = gen_length * 2  # safety limit

    num_blocks = gen_length // block_length

    for num_block in range(num_blocks):
        block_start = Lp + num_block * block_length
        block_end = Lp + (num_block + 1) * block_length

        while step_count < max_steps:
            # Check if block is done
            block_mask = (x[:, block_start:block_end] == mask_id)
            if block_mask.sum() == 0:
                break

            mask_index = (x == mask_id)
            mask_index[:, block_end:] = 0  # Only consider current block

            # Forward pass
            logits = model(x).logits

            # Get predictions and confidence
            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            p = F.softmax(logits.float(), dim=-1)
            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)

            # Record confidence: decoded positions = 1.0, masked positions = actual confidence
            full_mask = (x == mask_id)
            conf_snapshot = np.ones(gen_length)
            mask_positions = full_mask[0, Lp:Lp+gen_length].cpu().numpy()
            conf_snapshot[mask_positions] = x0_p[0, Lp:Lp+gen_length][full_mask[0, Lp:Lp+gen_length]].cpu().numpy()
            confidence_history.append(conf_snapshot)

            # Decode only 1 token: the one with highest confidence among masked in current block
            x0_p_masked = torch.where(mask_index, x0_p, torch.full_like(x0_p, -float('inf')))
            max_idx = x0_p_masked.argmax()
            x.view(-1)[max_idx] = x0.view(-1)[max_idx]
            step_count += 1

    # Build confidence map - fill unused steps with 1.0 (fully decoded)
    actual_steps = len(confidence_history)
    confidence_map = np.ones((gen_length, gen_length))
    for i in range(min(actual_steps, gen_length)):
        confidence_map[i, :] = confidence_history[i]

    return {
        'confidence_map': confidence_map,
        'final_tokens': x[0, Lp:Lp+gen_length].cpu().numpy(),
        'num_steps_used': actual_steps,
    }


@torch.no_grad()
def decode_threshold_parallel(model, prompt, gen_length=256, block_length=64, temperature=0., mask_id=126336, threshold=0.9):
    """
    Baseline 2: Threshold-based parallel decoding (no bonus).
    Each step decodes ALL tokens with confidence >= threshold in parallel.
    If no token above threshold, decode the one with highest confidence.
    Uses block_length for fair comparison with ours method.
    Returns confidence_map[step, position] for heatmap visualization.
    """
    B, Lp = prompt.shape
    L = Lp + gen_length
    device = model.device

    # Initialize all generation positions as masked
    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    # For heatmap: record confidence at each step
    confidence_history = []
    step_count = 0
    max_steps = gen_length * 2  # safety limit

    num_blocks = gen_length // block_length

    for num_block in range(num_blocks):
        block_start = Lp + num_block * block_length
        block_end = Lp + (num_block + 1) * block_length

        while step_count < max_steps:
            # Check if block is done
            block_mask = (x[:, block_start:block_end] == mask_id)
            if block_mask.sum() == 0:
                break

            mask_index = (x == mask_id)
            mask_index[:, block_end:] = 0  # Only consider current block

            # Forward pass
            logits = model(x).logits

            # Get predictions and confidence
            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            p = F.softmax(logits.float(), dim=-1)
            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)

            # Record confidence: decoded positions = 1.0, masked positions = actual confidence
            full_mask = (x == mask_id)
            conf_snapshot = np.ones(gen_length)
            mask_positions = full_mask[0, Lp:Lp+gen_length].cpu().numpy()
            conf_snapshot[mask_positions] = x0_p[0, Lp:Lp+gen_length][full_mask[0, Lp:Lp+gen_length]].cpu().numpy()
            confidence_history.append(conf_snapshot)

            # Threshold-based parallel decoding: decode ALL tokens >= threshold in current block
            x0_p_masked = torch.where(mask_index, x0_p, torch.full_like(x0_p, -float('inf')))
            transfer_index = (x0_p_masked >= threshold)

            # If no token above threshold, decode the one with highest confidence
            if transfer_index.sum() == 0:
                max_idx = x0_p_masked.argmax()
                transfer_index.view(-1)[max_idx] = True

            # Decode selected tokens
            x[transfer_index] = x0[transfer_index]
            step_count += 1

    # Build confidence map - fill unused steps with 1.0 (fully decoded)
    actual_steps = len(confidence_history)
    confidence_map = np.ones((gen_length, gen_length))

    for i in range(min(actual_steps, gen_length)):
        confidence_map[i, :] = confidence_history[i]

    # Note: rows [actual_steps:gen_length] are 1.0 (decoding finished, all tokens decoded)

    return {
        'confidence_map': confidence_map,
        'final_tokens': x[0, Lp:Lp+gen_length].cpu().numpy(),
        'num_steps_used': actual_steps,
    }


@torch.no_grad()
def decode_with_tracking(
    model, prompt, gen_length=256, block_length=256,
    temperature=0., mask_id=126336, threshold=0.9,
    # Bonus params (matching original)
    bonus_weight=0.02, min_matches=2, max_bonus=0.08,
    spatial_weight=0.01, kernel_size=5, max_spatial_bonus=0.04,
    trend_weight=0.5, bonus_mode='additive'
):
    """
    Decode using original generate_trend_bonus logic with confidence tracking.
    Returns confidence_map[step, position] for heatmap visualization.
    """
    B, Lp = prompt.shape
    L = Lp + gen_length
    device = model.device

    # Initialize
    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    # Tracking
    prev_predictions = None
    prev_confidence = None
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)
    cumulative_trend = torch.zeros((B, L), dtype=torch.float32, device=device)

    # Spatial kernel
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0  # exclude self
    num_neighbors = kernel_size - 1

    # For heatmap: record confidence at each step
    # We'll track actual decoding steps (may be fewer than gen_length)
    confidence_history = []
    step_count = 0
    max_steps = gen_length * 2  # safety limit

    num_blocks = gen_length // block_length
    steps_per_block = gen_length // num_blocks

    for num_block in range(num_blocks):
        block_start = Lp + num_block * block_length
        block_end = Lp + (num_block + 1) * block_length

        while step_count < max_steps:
            # Check if block is done
            block_mask = (x[:, block_start:block_end] == mask_id)
            if block_mask.sum() == 0:
                break

            mask_index = (x == mask_id)
            mask_index[:, block_end:] = 0  # Only consider current block

            # Forward pass
            logits = model(x).logits

            # Get predictions and confidence
            logits_with_noise = add_gumbel_noise(logits, temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            p = F.softmax(logits.float(), dim=-1)
            current_confidence = torch.gather(p, dim=-1, index=current_predictions.unsqueeze(-1)).squeeze(-1)

            # Record confidence: decoded positions = 1.0, masked positions = actual confidence
            # Note: mask_index here only considers current block, need full mask for recording
            full_mask = (x == mask_id)
            conf_snapshot = np.ones(gen_length)
            mask_positions = full_mask[0, Lp:Lp+gen_length].cpu().numpy()
            conf_snapshot[mask_positions] = current_confidence[0, Lp:Lp+gen_length][full_mask[0, Lp:Lp+gen_length]].cpu().numpy()
            confidence_history.append(conf_snapshot)

            # Update consecutive count and trend
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index

                # Consecutive count: +1 if consistent, reset to 0 if not
                consecutive_count = torch.where(
                    is_consistent,
                    consecutive_count + 1,
                    torch.zeros_like(consecutive_count)
                )

                # Confidence trend
                trend = current_confidence - prev_confidence
                cumulative_trend = torch.where(
                    is_consistent,
                    cumulative_trend + trend,
                    torch.zeros_like(cumulative_trend)
                )

            prev_predictions = current_predictions.clone()
            prev_confidence = current_confidence.clone()

            # Compute Self Bonus with trend modulation
            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0).float()

            # Trend factor
            avg_trend = torch.where(
                consecutive_count > 0,
                cumulative_trend / consecutive_count.float(),
                torch.zeros_like(cumulative_trend)
            )
            trend_factor = torch.clamp(1 + trend_weight * avg_trend * 10, min=0.5, max=1.5)

            # Self bonus
            self_bonus = effective_count * bonus_weight * trend_factor
            self_bonus = torch.clamp(self_bonus, max=max_bonus)

            # Spatial bonus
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

            # Compute transfer indices (threshold-based)
            x0 = current_predictions
            x0_p = current_confidence.clone()

            # Apply bonus
            if bonus_mode == 'additive':
                x0_p = x0_p + confidence_bonus
            else:  # multiplicative
                x0_p = x0_p * (1 + confidence_bonus)

            # Select tokens to decode
            x0_p = torch.where(mask_index, x0_p, torch.full_like(x0_p, -float('inf')))
            transfer_index = (x0_p >= threshold)

            # At least decode 1 token if none above threshold
            if transfer_index.sum() == 0:
                max_idx = x0_p.argmax()
                transfer_index.view(-1)[max_idx] = True

            x[transfer_index] = x0[transfer_index]
            step_count += 1

    # Build confidence map - fill unused steps with 1.0 (fully decoded)
    actual_steps = len(confidence_history)
    confidence_map = np.ones((gen_length, gen_length))

    for i in range(min(actual_steps, gen_length)):
        confidence_map[i, :] = confidence_history[i]

    # Note: rows [actual_steps:gen_length] are 1.0 (decoding finished, all tokens decoded)

    final_tokens = x[0, Lp:Lp+gen_length].cpu().numpy()

    return {
        'confidence_map': confidence_map,
        'final_tokens': final_tokens,
        'num_steps_used': actual_steps,
    }


def plot_confidence_heatmap(confidence_map, save_path, title="Confidence Heatmap", num_samples=1):
    """Plot confidence heatmap for all positions"""
    fig, ax = plt.subplots(figsize=(14, 10))

    colors = ['#1a1a2e', '#16213e', '#0f3460', '#1e5f74', '#28a745', '#ffc107', '#ffeb3b']
    cmap = LinearSegmentedColormap.from_list('confidence', colors, N=256)

    im = ax.imshow(confidence_map, aspect='auto', cmap=cmap,
                   vmin=0.2, vmax=1.0, origin='upper')

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('Top-1 Confidence', fontsize=14)

    ax.set_xlabel('Token Position', fontsize=14)
    ax.set_ylabel('Decoding Step', fontsize=14)
    ax.set_title(f'{title} (N={num_samples})', fontsize=16, fontweight='bold')

    # Ticks - interval=10, larger font
    step_ticks = np.arange(0, confidence_map.shape[0] + 1, 10)
    pos_ticks = np.arange(0, confidence_map.shape[1] + 1, 10)
    ax.set_xticks(pos_ticks)
    ax.set_yticks(step_ticks)
    ax.set_xticklabels(pos_ticks, fontsize=15)
    ax.set_yticklabels(step_ticks, fontsize=15)
    ax.tick_params(axis='both', which='major', length=4, pad=2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def worker_process(gpu_id, sample_indices, dataset, gen_length, params, return_dict, method='ours', dataset_name='humaneval'):
    """Worker function for multi-GPU processing"""
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    # Load model on this GPU
    model_path = "GSAI-ML/LLaDA-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16)
    model = model.to(device).eval()

    conf_maps = []
    results = []

    for sample_idx in tqdm(sample_indices, desc=f"GPU {gpu_id}", position=gpu_id):
        if dataset_name == 'gsm8k':
            prompt_text = f"Solve the following math problem step by step:\n\n{dataset[sample_idx]['question']}\n\nAnswer:"
        else:
            prompt_text = f"Complete the following Python function:\n\n{dataset[sample_idx]['prompt']}"
        prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

        if method == 'fixed_step':
            result = decode_fixed_step(
                model, prompt,
                gen_length=gen_length,
                block_length=64,
            )
        elif method == 'threshold':
            result = decode_threshold_parallel(
                model, prompt,
                gen_length=gen_length,
                block_length=64,
                threshold=0.9,
            )
        else:  # ours
            result = decode_with_tracking(
                model, prompt,
                gen_length=gen_length,
                block_length=64,
                **params
            )

        conf_maps.append(result['confidence_map'])
        results.append({
            'sample_idx': sample_idx,
            'num_steps_used': result['num_steps_used'],
        })

    return_dict[gpu_id] = {
        'conf_maps': conf_maps,
        'results': results
    }


def run_experiment(num_samples=50, gen_length=256, save_dir="exp_results", gpus=None, method='ours', dataset_name='humaneval'):
    """Run the confidence heatmap experiment with multi-GPU support

    Args:
        method: 'ours' for Temporal-Spatial-Trend
                'fixed_step' for fixed-step single token decoding
                'threshold' for threshold-based parallel decoding
        dataset_name: 'humaneval' or 'gsm8k'
    """

    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Determine GPUs to use
    if gpus is None:
        gpus = [0]
    num_gpus = len(gpus)

    method_names = {
        'ours': "Temporal-Spatial-Trend (Ours)",
        'fixed_step': "Fixed-Step Single Token (Baseline)",
        'threshold': "Threshold-Based Parallel (Baseline)"
    }
    method_name = method_names.get(method, method)

    dataset_display = "GSM8K" if dataset_name == 'gsm8k' else "HumanEval"

    print("="*70)
    print(f"Confidence Heatmap Experiment - {method_name}")
    print(f"Dataset: {dataset_display}, gen_length={gen_length}, samples={num_samples}")
    print(f"Using {num_gpus} GPUs: {gpus}")
    print("="*70)

    # Load dataset
    if dataset_name == 'gsm8k':
        print("Loading GSM8K dataset...")
        dataset = load_dataset("openai/gsm8k", "main", split="test")
    else:
        print("Loading HumanEval dataset...")
        dataset = load_dataset("openai/openai_humaneval", split="test")
    num_samples = min(num_samples, len(dataset))

    # Original params
    params = {
        'threshold': 0.9,
        'bonus_weight': 0.02,
        'min_matches': 2,
        'max_bonus': 0.08,
        'spatial_weight': 0.01,
        'kernel_size': 5,
        'max_spatial_bonus': 0.04,
        'trend_weight': 0.5,
        'bonus_mode': 'additive'
    }

    print(f"\nParams: {params}")

    # Split samples across GPUs
    sample_indices = list(range(num_samples))
    chunks = [[] for _ in range(num_gpus)]
    for i, idx in enumerate(sample_indices):
        chunks[i % num_gpus].append(idx)

    print(f"\nSample distribution: {[len(c) for c in chunks]}")

    if num_gpus == 1:
        # Single GPU mode
        print(f"\nRunning on single GPU {gpus[0]}...")
        torch.cuda.set_device(gpus[0])
        device = f"cuda:{gpus[0]}"

        model_path = "GSAI-ML/LLaDA-8B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_path, trust_remote_code=True,
                                          torch_dtype=torch.bfloat16)
        model = model.to(device).eval()

        all_conf_maps = []
        all_results = []

        for sample_idx in tqdm(range(num_samples), desc="Decoding"):
            if dataset_name == 'gsm8k':
                prompt_text = f"Solve the following math problem step by step:\n\n{dataset[sample_idx]['question']}\n\nAnswer:"
            else:
                prompt_text = f"Complete the following Python function:\n\n{dataset[sample_idx]['prompt']}"
            prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

            if method == 'fixed_step':
                result = decode_fixed_step(
                    model, prompt,
                    gen_length=gen_length,
                    block_length=64,
                )
            elif method == 'threshold':
                result = decode_threshold_parallel(
                    model, prompt,
                    gen_length=gen_length,
                    block_length=64,
                    threshold=0.9,
                )
            else:  # ours
                result = decode_with_tracking(
                    model, prompt,
                    gen_length=gen_length,
                    block_length=64,
                    **params
                )

            all_conf_maps.append(result['confidence_map'])
            all_results.append({
                'sample_idx': sample_idx,
                'num_steps_used': result['num_steps_used'],
            })
    else:
        # Multi-GPU mode
        print(f"\nRunning on {num_gpus} GPUs in parallel...")
        mp.set_start_method('spawn', force=True)
        manager = mp.Manager()
        return_dict = manager.dict()

        processes = []
        for i, gpu_id in enumerate(gpus):
            p = mp.Process(
                target=worker_process,
                args=(gpu_id, chunks[i], dataset, gen_length, params, return_dict, method, dataset_name)
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        # Gather results
        all_conf_maps = []
        all_results = []
        for gpu_id in gpus:
            all_conf_maps.extend(return_dict[gpu_id]['conf_maps'])
            all_results.extend(return_dict[gpu_id]['results'])

        # Sort by sample_idx to maintain order
        combined = list(zip(all_conf_maps, all_results))
        combined.sort(key=lambda x: x[1]['sample_idx'])
        all_conf_maps = [x[0] for x in combined]
        all_results = [x[1] for x in combined]

    # Average confidence map
    mean_conf_map = np.mean(all_conf_maps, axis=0)

    # Save data
    data_path = os.path.join(save_dir, f"confidence_data_{method}_{dataset_name}_{timestamp}.npz")
    np.savez(data_path,
             mean_conf_map=mean_conf_map,
             all_conf_maps=np.array(all_conf_maps),
             num_samples=num_samples,
             gen_length=gen_length)
    print(f"\nSaved data: {data_path}")

    # Save metadata
    meta_path = os.path.join(save_dir, f"metadata_{method}_{dataset_name}_{timestamp}.json")
    with open(meta_path, 'w') as f:
        json.dump({
            'num_samples': num_samples,
            'gen_length': gen_length,
            'method': method_name,
            'dataset': dataset_display,
            'params': params if method == 'ours' else ({'threshold': 0.9} if method == 'threshold' else {'steps': gen_length}),
            'results': all_results,
            'gpus_used': gpus
        }, f, indent=2)
    print(f"Saved metadata: {meta_path}")

    # Plot heatmap
    plot_path = os.path.join(save_dir, f"heatmap_{method}_{dataset_name}_{timestamp}.pdf")
    plot_confidence_heatmap(
        mean_conf_map,
        plot_path,
        title=f"{method_name} ({dataset_display})",
        num_samples=num_samples
    )

    # Statistics
    print("\n" + "="*70)
    print("Experiment Statistics")
    print("="*70)
    avg_steps = np.mean([r['num_steps_used'] for r in all_results])
    print(f"Average steps used: {avg_steps:.1f} / {gen_length}")
    print(f"Speedup ratio: {gen_length / avg_steps:.2f}x")

    print(f"\nConfidence Map Statistics:")
    print(f"  Mean confidence: {np.mean(mean_conf_map):.4f}")
    print(f"  Min confidence: {np.min(mean_conf_map):.4f}")
    print(f"  Max confidence: {np.max(mean_conf_map):.4f}")

    early_conf = np.mean(mean_conf_map[:gen_length//4, :])
    late_conf = np.mean(mean_conf_map[3*gen_length//4:, :])
    print(f"  Early steps (0-{gen_length//4}) mean: {early_conf:.4f}")
    print(f"  Late steps ({3*gen_length//4}-{gen_length}) mean: {late_conf:.4f}")

    print("\n" + "="*70)
    print("Experiment completed!")
    print(f"Results saved in: {save_dir}/")
    print("="*70)

    return mean_conf_map, all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Confidence Heatmap Experiment")
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--gen_length", type=int, default=256)
    parser.add_argument("--save_dir", type=str, default="exp_results")
    parser.add_argument("--gpus", type=str, default="0",
                        help="Comma-separated GPU IDs, e.g., '0,2,3'")
    parser.add_argument("--method", type=str, default="ours",
                        choices=["ours", "fixed_step", "threshold"],
                        help="Method: 'ours' (Temporal-Spatial-Trend), 'fixed_step' (single token per step), 'threshold' (parallel threshold=0.9)")
    parser.add_argument("--dataset", type=str, default="humaneval",
                        choices=["humaneval", "gsm8k"],
                        help="Dataset: 'humaneval' or 'gsm8k'")

    args = parser.parse_args()

    # Parse GPU IDs
    gpus = [int(g.strip()) for g in args.gpus.split(",")]

    run_experiment(
        num_samples=args.num_samples,
        gen_length=args.gen_length,
        save_dir=args.save_dir,
        gpus=gpus,
        method=args.method,
        dataset_name=args.dataset
    )
