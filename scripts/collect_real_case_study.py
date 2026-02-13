"""
Collect real case study data from GSM8K for motivation figure.
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import re
import json

# Set up matplotlib
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11


def add_gumbel_noise(logits, temperature):
    """Add Gumbel noise for sampling."""
    if temperature == 0:
        return logits
    return logits + temperature * torch.randn_like(logits)


@torch.no_grad()
def generate_with_trajectory(
    model, tokenizer, prompt_text, steps=8, gen_length=128, block_length=32,
    temperature=0., mask_id=126336, threshold=0.9,
    bonus_weight=0.02, min_matches=2, spatial_weight=0.01, kernel_size=5, trend_weight=0.5
):
    """
    Generate with trajectory logging for case study.
    Returns generated text and trajectory data.
    """
    # Tokenize prompt
    prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(model.device)

    B = prompt.shape[0]
    Lp = prompt.shape[1]
    L = Lp + gen_length
    device = model.device

    # Initialize
    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks

    # Tracking variables
    prev_predictions = None
    prev_confidence = None
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)
    cumulative_trend = torch.zeros((B, L), dtype=torch.float32, device=device)

    # Trajectory storage
    trajectory = {
        'confidence': [],
        'predictions': [],
        'consecutive_count': [],
        'trend': [],
        'spatial_score': [],
        'is_masked': [],
    }

    # Spatial kernel
    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0
    num_neighbors = kernel_size - 1

    global_step = 0

    for num_block in range(num_blocks):
        block_start = Lp + num_block * block_length
        block_end = Lp + (num_block + 1) * block_length

        for step in range(steps_per_block * 3):  # Allow more iterations
            mask_index = (x == mask_id)

            # Check if block is done
            if mask_index[:, block_start:block_end].sum() == 0:
                break

            logits = model(x).logits
            mask_index[:, block_end:] = 0

            # Get predictions and confidence
            logits_with_noise = add_gumbel_noise(logits, temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            p = F.softmax(logits.float(), dim=-1)
            current_confidence = torch.gather(p, dim=-1, index=current_predictions.unsqueeze(-1)).squeeze(-1)

            # Update consistency tracking
            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index
                consecutive_count = torch.where(is_consistent, consecutive_count + 1, torch.zeros_like(consecutive_count))
                trend = current_confidence - prev_confidence
                cumulative_trend = torch.where(is_consistent, cumulative_trend + trend, torch.zeros_like(cumulative_trend))

            # Compute spatial score
            conf_for_spatial = current_confidence.unsqueeze(1)
            neighbor_sum = F.conv1d(conf_for_spatial, kernel, padding=kernel_size // 2).squeeze(1)
            spatial_score = neighbor_sum / num_neighbors

            # Log trajectory (only for generation region)
            trajectory['confidence'].append(current_confidence[:, Lp:].cpu().numpy().copy())
            trajectory['predictions'].append(current_predictions[:, Lp:].cpu().numpy().copy())
            trajectory['consecutive_count'].append(consecutive_count[:, Lp:].cpu().numpy().copy())
            trajectory['spatial_score'].append(spatial_score[:, Lp:].cpu().numpy().copy())
            trajectory['is_masked'].append(mask_index[:, Lp:].cpu().numpy().copy())

            if prev_confidence is not None:
                trajectory['trend'].append((current_confidence - prev_confidence)[:, Lp:].cpu().numpy().copy())
            else:
                trajectory['trend'].append(np.zeros_like(current_confidence[:, Lp:].cpu().numpy()))

            prev_predictions = current_predictions.clone()
            prev_confidence = current_confidence.clone()

            # Compute bonus
            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0).float()
            avg_trend = torch.where(consecutive_count > 0, cumulative_trend / consecutive_count.float(), torch.zeros_like(cumulative_trend))
            trend_factor = torch.clamp(1 + trend_weight * avg_trend * 10, min=0.5, max=1.5)
            self_bonus = torch.clamp(effective_count * bonus_weight * trend_factor, max=0.08)

            spatial_effective = torch.clamp(spatial_score - min_matches + 1, min=0)
            spatial_bonus = torch.clamp(spatial_effective * spatial_weight, max=0.04)
            has_self = (consecutive_count >= 1).float()
            spatial_bonus = spatial_bonus * has_self

            confidence_bonus = self_bonus + spatial_bonus

            # Apply bonus to logits
            bonus_logits = logits.clone()
            for b in range(B):
                for pos in range(L):
                    if mask_index[b, pos]:
                        pred_token = current_predictions[b, pos]
                        bonus_logits[b, pos, pred_token] += confidence_bonus[b, pos]

            # Get transfer decisions
            p_bonus = F.softmax(bonus_logits.float(), dim=-1)
            conf_bonus = p_bonus.max(dim=-1).values

            # Transfer high confidence tokens
            transfer_mask = (conf_bonus > threshold) & mask_index
            x[transfer_mask] = current_predictions[transfer_mask]

            # If no transfers, force transfer lowest masked
            if transfer_mask[:, block_start:block_end].sum() == 0 and mask_index[:, block_start:block_end].sum() > 0:
                for b in range(B):
                    block_mask = mask_index[b, block_start:block_end]
                    if block_mask.sum() > 0:
                        block_conf = conf_bonus[b, block_start:block_end]
                        block_conf[~block_mask] = -1
                        best_idx = block_conf.argmax()
                        x[b, block_start + best_idx] = current_predictions[b, block_start + best_idx]

            global_step += 1

    # Decode
    generated_text = tokenizer.decode(x[0, Lp:], skip_special_tokens=True)

    return generated_text, trajectory, x[0].cpu()


def plot_real_temporal_case(trajectory, tokenizer, final_tokens, prompt_length,
                            pos_start, pos_end, save_path='real_temporal_case.pdf'):
    """Plot temporal consistency case study with real data."""

    num_steps = len(trajectory['confidence'])
    positions = range(pos_start, pos_end)
    num_pos = pos_end - pos_start

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={'height_ratios': [1.2, 1]})

    # (a) Confidence trajectory
    ax1 = axes[0]
    steps = np.arange(num_steps)

    colors = plt.cm.tab10(np.linspace(0, 1, num_pos))

    for idx, pos in enumerate(positions):
        conf_traj = [trajectory['confidence'][t][0, pos] for t in range(num_steps)]

        # Get final token for label
        final_token_id = final_tokens[prompt_length + pos].item()
        token_str = tokenizer.decode([final_token_id]).strip()
        if len(token_str) > 8:
            token_str = token_str[:8] + ".."

        ax1.plot(steps, conf_traj, 'o-', color=colors[idx], linewidth=1.5,
                markersize=4, label=f'Pos {pos}: "{token_str}"')

    ax1.set_xlabel('Denoising Step')
    ax1.set_ylabel('Prediction Confidence')
    ax1.set_title('(a) Confidence Trajectory Across Denoising Steps')
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.set_xlim(-0.5, num_steps - 0.5)
    ax1.set_ylim(0, 1.05)
    ax1.axhline(y=0.9, color='red', linestyle='--', alpha=0.5, label='Threshold')

    # (b) Consecutive count heatmap
    ax2 = axes[1]

    counts = np.array([trajectory['consecutive_count'][t][0, pos_start:pos_end]
                       for t in range(num_steps)]).T

    im = ax2.imshow(counts, aspect='auto', cmap='YlOrRd', vmin=0, vmax=max(8, counts.max()))

    ax2.set_xlabel('Denoising Step')
    ax2.set_ylabel('Token Position')
    ax2.set_title('(b) Consecutive Consistency Count')

    cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_label('Count')

    ax2.set_yticks(range(num_pos))
    ax2.set_yticklabels([str(p) for p in positions])

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_real_spatial_case(trajectory, tokenizer, final_tokens, prompt_length,
                           step_idx, pos_start, pos_end, save_path='real_spatial_case.pdf'):
    """Plot spatial consistency case study with real data."""

    fig, axes = plt.subplots(2, 1, figsize=(12, 5))

    positions = np.arange(pos_start, pos_end)
    num_pos = pos_end - pos_start

    conf = trajectory['confidence'][step_idx][0, pos_start:pos_end]
    spatial = trajectory['spatial_score'][step_idx][0, pos_start:pos_end]

    # Determine colors based on self + spatial
    colors = []
    for i in range(num_pos):
        if conf[i] > 0.8 and spatial[i] > 0.6:
            colors.append('#27ae60')  # Green: reliable
        elif conf[i] > 0.8 and spatial[i] < 0.4:
            colors.append('#e74c3c')  # Red: isolated
        else:
            colors.append('#3498db')  # Blue: normal

    # (a) Self confidence
    ax1 = axes[0]
    bars1 = ax1.bar(positions, conf, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax1.axhline(y=0.9, color='red', linestyle='--', alpha=0.5, label='Threshold τ=0.9')
    ax1.set_ylabel('Confidence')
    ax1.set_title(f'(a) Token Confidence at Step {step_idx}')
    ax1.set_xlim(pos_start - 0.5, pos_end - 0.5)
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add token labels
    for i, pos in enumerate(positions):
        token_id = final_tokens[prompt_length + pos].item()
        token_str = tokenizer.decode([token_id]).strip()
        if len(token_str) > 5:
            token_str = token_str[:5]
        ax1.annotate(token_str, xy=(pos, conf[i] + 0.02), fontsize=7,
                    ha='center', rotation=45)

    # (b) Spatial score
    ax2 = axes[1]
    bars2 = ax2.bar(positions, spatial, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    ax2.axhline(y=0.6, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Token Position')
    ax2.set_ylabel('Spatial Score')
    ax2.set_title('(b) Spatial Consistency Score (Neighbor Average Confidence)')
    ax2.set_xlim(pos_start - 0.5, pos_end - 0.5)
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Legend
    green_patch = mpatches.Patch(color='#27ae60', alpha=0.8, label='High conf + High spatial (reliable)')
    red_patch = mpatches.Patch(color='#e74c3c', alpha=0.8, label='High conf + Low spatial (isolated)')
    blue_patch = mpatches.Patch(color='#3498db', alpha=0.8, label='Low confidence')
    fig.legend(handles=[green_patch, red_patch, blue_patch],
               loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=9)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_combined_real_motivation(trajectory, tokenizer, final_tokens, prompt_length,
                                  save_path='real_motivation_figure.pdf'):
    """Create combined motivation figure with real data."""

    num_steps = len(trajectory['confidence'])
    gen_length = trajectory['confidence'][0].shape[1]

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Find interesting positions
    # Look for positions with different patterns
    final_counts = trajectory['consecutive_count'][-1][0]
    final_conf = trajectory['confidence'][-1][0]

    # High consistency positions
    high_consist_pos = np.where(final_counts >= 4)[0][:3]
    # Low consistency positions
    low_consist_pos = np.where((final_counts <= 2) & (final_conf > 0.5))[0][:3]

    if len(high_consist_pos) < 2:
        high_consist_pos = np.argsort(final_counts)[-3:]
    if len(low_consist_pos) < 2:
        low_consist_pos = np.argsort(final_counts)[:3]

    # ===== (a) Confidence Trajectory =====
    ax1 = fig.add_subplot(gs[0, 0])
    steps = np.arange(num_steps)

    for pos in high_consist_pos:
        conf_traj = [trajectory['confidence'][t][0, pos] for t in range(num_steps)]
        token_id = final_tokens[prompt_length + pos].item()
        token_str = tokenizer.decode([token_id]).strip()[:6]
        ax1.plot(steps, conf_traj, 'o-', color='#27ae60', linewidth=2, markersize=5,
                label=f'Pos {pos} (high consist)')

    for pos in low_consist_pos:
        conf_traj = [trajectory['confidence'][t][0, pos] for t in range(num_steps)]
        token_id = final_tokens[prompt_length + pos].item()
        token_str = tokenizer.decode([token_id]).strip()[:6]
        ax1.plot(steps, conf_traj, 's--', color='#e74c3c', linewidth=2, markersize=5,
                label=f'Pos {pos} (low consist)')

    ax1.set_xlabel('Denoising Step')
    ax1.set_ylabel('Confidence')
    ax1.set_title('(a) Confidence Trajectory')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.set_xlim(-0.3, num_steps - 0.7)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.fill_between(steps, 0.9, 1.0, alpha=0.1, color='green')

    # ===== (b) Consecutive Count =====
    ax2 = fig.add_subplot(gs[0, 1])

    high_counts = np.array([[trajectory['consecutive_count'][t][0, pos] for t in range(num_steps)]
                            for pos in high_consist_pos]).mean(axis=0)
    low_counts = np.array([[trajectory['consecutive_count'][t][0, pos] for t in range(num_steps)]
                           for pos in low_consist_pos]).mean(axis=0)

    width = 0.35
    ax2.bar(steps - width/2, high_counts, width, color='#27ae60', alpha=0.8, label='High consistency tokens')
    ax2.bar(steps + width/2, low_counts, width, color='#e74c3c', alpha=0.8, label='Low consistency tokens')

    ax2.set_xlabel('Denoising Step')
    ax2.set_ylabel('Avg Consecutive Count')
    ax2.set_title('(b) Temporal Consistency Count')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # ===== (c) Spatial: Confidence Distribution =====
    ax3 = fig.add_subplot(gs[1, 0])

    # Use middle step
    mid_step = num_steps // 2
    pos_range = min(20, gen_length)
    positions = np.arange(pos_range)

    conf = trajectory['confidence'][mid_step][0, :pos_range]
    spatial = trajectory['spatial_score'][mid_step][0, :pos_range]

    colors = []
    for i in range(pos_range):
        if conf[i] > 0.7 and spatial[i] > 0.6:
            colors.append('#27ae60')
        elif conf[i] > 0.7 and spatial[i] < 0.4:
            colors.append('#e74c3c')
        else:
            colors.append('#3498db')

    ax3.bar(positions, conf, color=colors, alpha=0.8, edgecolor='black', linewidth=0.3)
    ax3.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Token Position')
    ax3.set_ylabel('Confidence')
    ax3.set_title(f'(c) Confidence Distribution (Step {mid_step})')
    ax3.set_xlim(-0.5, pos_range - 0.5)
    ax3.set_ylim(0, 1.05)
    ax3.grid(True, linestyle='--', alpha=0.3, axis='y')

    # ===== (d) Spatial Score =====
    ax4 = fig.add_subplot(gs[1, 1])

    ax4.bar(positions, spatial, color=colors, alpha=0.7, edgecolor='black', linewidth=0.3)
    ax4.axhline(y=0.6, color='gray', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Token Position')
    ax4.set_ylabel('Spatial Score')
    ax4.set_title('(d) Spatial Consistency Score')
    ax4.set_xlim(-0.5, pos_range - 0.5)
    ax4.set_ylim(0, 1.05)
    ax4.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Legend
    green_patch = mpatches.Patch(color='#27ae60', alpha=0.8, label='High conf + High spatial')
    red_patch = mpatches.Patch(color='#e74c3c', alpha=0.8, label='High conf + Low spatial')
    blue_patch = mpatches.Patch(color='#3498db', alpha=0.8, label='Low confidence')
    fig.legend(handles=[green_patch, red_patch, blue_patch],
               loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=10)

    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def main():
    print("Loading model and tokenizer...")
    model_path = "GSAI-ML/LLaDA-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = model.to("cuda").eval()

    print("Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main", split="test")

    # Select a sample
    sample_idx = 0
    question = dataset[sample_idx]['question']
    answer = dataset[sample_idx]['answer']

    # Create prompt (few-shot style)
    prompt = f"""Question: {question}
Answer: Let's solve this step by step.
"""

    print(f"\nPrompt:\n{prompt}")
    print(f"\nGold answer:\n{answer}")

    print("\nGenerating with trajectory logging...")
    generated_text, trajectory, final_tokens = generate_with_trajectory(
        model, tokenizer, prompt,
        steps=8, gen_length=128, block_length=32,
        threshold=0.9
    )

    print(f"\nGenerated text:\n{generated_text}")

    prompt_length = len(tokenizer(prompt).input_ids)

    # Plot figures
    print("\nGenerating visualizations...")

    # Temporal case study (first 10 positions)
    plot_real_temporal_case(trajectory, tokenizer, final_tokens, prompt_length,
                           pos_start=0, pos_end=10,
                           save_path='real_temporal_case.pdf')

    # Spatial case study (at middle step)
    mid_step = len(trajectory['confidence']) // 2
    plot_real_spatial_case(trajectory, tokenizer, final_tokens, prompt_length,
                          step_idx=mid_step, pos_start=0, pos_end=20,
                          save_path='real_spatial_case.pdf')

    # Combined motivation figure
    plot_combined_real_motivation(trajectory, tokenizer, final_tokens, prompt_length,
                                 save_path='real_motivation_figure.pdf')

    print("\nDone! Generated figures:")
    print("  - real_temporal_case.pdf")
    print("  - real_spatial_case.pdf")
    print("  - real_motivation_figure.pdf")


if __name__ == "__main__":
    main()
