"""
Generate two separate motivation figures:
1. Temporal Consistency Motivation
2. Spatial Consistency Motivation
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

# Set up matplotlib for publication quality
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.titlesize'] = 14


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    return logits + temperature * torch.randn_like(logits)


@torch.no_grad()
def generate_with_trajectory(model, tokenizer, prompt_text, steps=8, gen_length=128,
                             block_length=32, temperature=0., mask_id=126336, threshold=0.9,
                             bonus_weight=0.02, min_matches=2, spatial_weight=0.01,
                             kernel_size=5, trend_weight=0.5):
    """Generate with trajectory logging."""
    prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(model.device)
    B, Lp = prompt.shape
    L = Lp + gen_length
    device = model.device

    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks

    prev_predictions = None
    prev_confidence = None
    consecutive_count = torch.zeros((B, L), dtype=torch.long, device=device)
    cumulative_trend = torch.zeros((B, L), dtype=torch.float32, device=device)

    trajectory = {
        'confidence': [], 'predictions': [], 'consecutive_count': [],
        'trend': [], 'spatial_score': [], 'is_masked': [],
    }

    kernel = torch.ones(1, 1, kernel_size, device=device, dtype=torch.float32)
    kernel[0, 0, kernel_size // 2] = 0
    num_neighbors = kernel_size - 1

    for num_block in range(num_blocks):
        block_start = Lp + num_block * block_length
        block_end = Lp + (num_block + 1) * block_length

        for step in range(steps_per_block * 3):
            mask_index = (x == mask_id)
            if mask_index[:, block_start:block_end].sum() == 0:
                break

            logits = model(x).logits
            mask_index[:, block_end:] = 0

            logits_with_noise = add_gumbel_noise(logits, temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            p = F.softmax(logits.float(), dim=-1)
            current_confidence = torch.gather(p, dim=-1, index=current_predictions.unsqueeze(-1)).squeeze(-1)

            if prev_predictions is not None:
                is_consistent = (current_predictions == prev_predictions) & mask_index
                consecutive_count = torch.where(is_consistent, consecutive_count + 1, torch.zeros_like(consecutive_count))
                trend = current_confidence - prev_confidence
                cumulative_trend = torch.where(is_consistent, cumulative_trend + trend, torch.zeros_like(cumulative_trend))

            conf_for_spatial = current_confidence.unsqueeze(1)
            neighbor_sum = F.conv1d(conf_for_spatial, kernel, padding=kernel_size // 2).squeeze(1)
            spatial_score = neighbor_sum / num_neighbors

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

            effective_count = torch.clamp(consecutive_count - min_matches + 1, min=0).float()
            avg_trend = torch.where(consecutive_count > 0, cumulative_trend / consecutive_count.float(), torch.zeros_like(cumulative_trend))
            trend_factor = torch.clamp(1 + trend_weight * avg_trend * 10, min=0.5, max=1.5)
            self_bonus = torch.clamp(effective_count * bonus_weight * trend_factor, max=0.08)

            spatial_effective = torch.clamp(spatial_score - min_matches + 1, min=0)
            spatial_bonus = torch.clamp(spatial_effective * spatial_weight, max=0.04)
            spatial_bonus = spatial_bonus * (consecutive_count >= 1).float()

            confidence_bonus = self_bonus + spatial_bonus

            bonus_logits = logits.clone()
            for b in range(B):
                for pos in range(L):
                    if mask_index[b, pos]:
                        pred_token = current_predictions[b, pos]
                        bonus_logits[b, pos, pred_token] += confidence_bonus[b, pos]

            p_bonus = F.softmax(bonus_logits.float(), dim=-1)
            conf_bonus = p_bonus.max(dim=-1).values

            transfer_mask = (conf_bonus > threshold) & mask_index
            x[transfer_mask] = current_predictions[transfer_mask]

            if transfer_mask[:, block_start:block_end].sum() == 0 and mask_index[:, block_start:block_end].sum() > 0:
                for b in range(B):
                    block_mask = mask_index[b, block_start:block_end]
                    if block_mask.sum() > 0:
                        block_conf = conf_bonus[b, block_start:block_end]
                        block_conf[~block_mask] = -1
                        best_idx = block_conf.argmax()
                        x[b, block_start + best_idx] = current_predictions[b, block_start + best_idx]

    generated_text = tokenizer.decode(x[0, Lp:], skip_special_tokens=True)
    return generated_text, trajectory, x[0].cpu()


def plot_temporal_motivation(trajectory, tokenizer, final_tokens, prompt_length,
                             save_path='fig_temporal_motivation.pdf'):
    """
    Figure 1: Temporal Consistency Motivation
    Shows confidence trajectory and consecutive count for high vs low consistency tokens.
    """
    num_steps = len(trajectory['confidence'])
    gen_length = trajectory['confidence'][0].shape[1]

    # Find high/low consistency positions
    final_counts = trajectory['consecutive_count'][-1][0]
    high_consist_pos = np.argsort(final_counts)[-4:]  # Top 4
    low_consist_pos = np.argsort(final_counts)[:4]    # Bottom 4

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    steps = np.arange(num_steps)

    # ===== (a) Confidence Trajectory =====
    ax1 = axes[0]

    # Plot high consistency tokens (green)
    for i, pos in enumerate(high_consist_pos):
        conf_traj = [trajectory['confidence'][t][0, pos] for t in range(num_steps)]
        token_id = final_tokens[prompt_length + pos].item()
        token_str = tokenizer.decode([token_id]).strip()[:8]
        linestyle = ['-', '--', '-.', ':'][i % 4]
        ax1.plot(steps, conf_traj, linestyle, color='#27ae60', linewidth=2.5,
                marker='o', markersize=5, label=f'High consist. (pos {pos})')

    # Plot low consistency tokens (red)
    for i, pos in enumerate(low_consist_pos):
        conf_traj = [trajectory['confidence'][t][0, pos] for t in range(num_steps)]
        token_id = final_tokens[prompt_length + pos].item()
        token_str = tokenizer.decode([token_id]).strip()[:8]
        linestyle = ['-', '--', '-.', ':'][i % 4]
        ax1.plot(steps, conf_traj, linestyle, color='#e74c3c', linewidth=2.5,
                marker='s', markersize=5, label=f'Low consist. (pos {pos})')

    ax1.fill_between(steps, 0.85, 1.0, alpha=0.15, color='green')
    ax1.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Denoising Step', fontsize=13)
    ax1.set_ylabel('Prediction Confidence', fontsize=13)
    ax1.set_title('(a) Confidence Trajectory', fontsize=14)
    ax1.set_xlim(-0.3, num_steps - 0.7)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle='--', alpha=0.3)

    # Custom legend
    green_line = plt.Line2D([0], [0], color='#27ae60', linewidth=2.5, marker='o', label='High consistency tokens')
    red_line = plt.Line2D([0], [0], color='#e74c3c', linewidth=2.5, marker='s', label='Low consistency tokens')
    ax1.legend(handles=[green_line, red_line], loc='lower right', fontsize=11)

    # Add annotation
    ax1.annotate('Stable & Increasing\n(Reliable)', xy=(num_steps-2, 0.92), fontsize=10,
                color='#27ae60', ha='center', fontweight='bold')
    ax1.annotate('Oscillating\n(Unreliable)', xy=(num_steps-2, 0.35), fontsize=10,
                color='#e74c3c', ha='center', fontweight='bold')

    # ===== (b) Consecutive Count Comparison =====
    ax2 = axes[1]

    high_counts = np.array([[trajectory['consecutive_count'][t][0, pos] for t in range(num_steps)]
                            for pos in high_consist_pos]).mean(axis=0)
    low_counts = np.array([[trajectory['consecutive_count'][t][0, pos] for t in range(num_steps)]
                           for pos in low_consist_pos]).mean(axis=0)

    width = 0.35
    bars1 = ax2.bar(steps - width/2, high_counts, width, color='#27ae60', alpha=0.85,
                    label='High consistency tokens', edgecolor='black', linewidth=0.5)
    bars2 = ax2.bar(steps + width/2, low_counts, width, color='#e74c3c', alpha=0.85,
                    label='Low consistency tokens', edgecolor='black', linewidth=0.5)

    ax2.set_xlabel('Denoising Step', fontsize=13)
    ax2.set_ylabel('Average Consecutive Count', fontsize=13)
    ax2.set_title('(b) Temporal Consistency Count', fontsize=14)
    ax2.legend(loc='upper left', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')
    ax2.set_xlim(-0.5, num_steps - 0.5)

    # Add annotation
    ax2.annotate('Accumulating', xy=(num_steps-1.5, high_counts[-1]-0.5), fontsize=10,
                color='#27ae60', ha='center', fontweight='bold')
    ax2.annotate('Resetting', xy=(num_steps-1.5, low_counts[-1]+0.5), fontsize=10,
                color='#e74c3c', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_spatial_motivation(trajectory, tokenizer, final_tokens, prompt_length,
                            save_path='fig_spatial_motivation.pdf'):
    """
    Figure 2: Spatial Consistency Motivation
    Shows confidence distribution and spatial scores across positions.
    """
    num_steps = len(trajectory['confidence'])
    gen_length = trajectory['confidence'][0].shape[1]

    # Use a middle step for visualization
    step_idx = num_steps // 2
    pos_range = min(25, gen_length)
    positions = np.arange(pos_range)

    conf = trajectory['confidence'][step_idx][0, :pos_range]
    spatial = trajectory['spatial_score'][step_idx][0, :pos_range]

    # Determine colors
    colors_conf = []
    colors_spatial = []
    for i in range(pos_range):
        if conf[i] > 0.75 and spatial[i] > 0.55:
            colors_conf.append('#27ae60')  # Green: reliable
            colors_spatial.append('#27ae60')
        elif conf[i] > 0.75 and spatial[i] < 0.4:
            colors_conf.append('#e74c3c')  # Red: isolated
            colors_spatial.append('#e74c3c')
        else:
            colors_conf.append('#3498db')  # Blue: normal
            colors_spatial.append('#3498db')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # ===== (a) Confidence Distribution =====
    ax1 = axes[0]
    bars1 = ax1.bar(positions, conf, color=colors_conf, alpha=0.85,
                    edgecolor='black', linewidth=0.5)
    ax1.axhline(y=0.9, color='gray', linestyle='--', alpha=0.6, label='Threshold τ')

    ax1.set_xlabel('Token Position', fontsize=13)
    ax1.set_ylabel('Prediction Confidence', fontsize=13)
    ax1.set_title(f'(a) Confidence Distribution (Step {step_idx})', fontsize=14)
    ax1.set_xlim(-0.5, pos_range - 0.5)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Find and annotate clusters
    high_conf_mask = conf > 0.75
    high_spatial_mask = spatial > 0.55
    reliable_mask = high_conf_mask & high_spatial_mask
    isolated_mask = high_conf_mask & (spatial < 0.4)

    # Annotate reliable cluster
    reliable_pos = np.where(reliable_mask)[0]
    if len(reliable_pos) > 1:
        cluster_center = reliable_pos[len(reliable_pos)//2]
        ax1.annotate('Coherent\nCluster', xy=(cluster_center, conf[cluster_center] + 0.03),
                    fontsize=10, ha='center', color='#27ae60', fontweight='bold')

    # Annotate isolated
    isolated_pos = np.where(isolated_mask)[0]
    if len(isolated_pos) > 0:
        iso_pos = isolated_pos[0]
        ax1.annotate('Isolated', xy=(iso_pos, conf[iso_pos] + 0.03),
                    fontsize=10, ha='center', color='#e74c3c', fontweight='bold')

    # ===== (b) Spatial Consistency Score =====
    ax2 = axes[1]
    bars2 = ax2.bar(positions, spatial, color=colors_spatial, alpha=0.75,
                    edgecolor='black', linewidth=0.5)
    ax2.axhline(y=0.55, color='gray', linestyle='--', alpha=0.6, label='Spatial threshold')

    ax2.set_xlabel('Token Position', fontsize=13)
    ax2.set_ylabel('Spatial Score (Neighbor Avg)', fontsize=13)
    ax2.set_title('(b) Spatial Consistency Score', fontsize=14)
    ax2.set_xlim(-0.5, pos_range - 0.5)
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add markers for high-confidence tokens
    for i in range(pos_range):
        if conf[i] > 0.75:
            marker = 'O' if spatial[i] > 0.55 else 'X'
            color = '#27ae60' if spatial[i] > 0.55 else '#e74c3c'
            ax2.annotate(marker, xy=(i, spatial[i] + 0.03), fontsize=11,
                        ha='center', color=color, fontweight='bold')

    # Add legend
    green_patch = mpatches.Patch(color='#27ae60', alpha=0.85, label='High conf + High spatial (Reliable)')
    red_patch = mpatches.Patch(color='#e74c3c', alpha=0.85, label='High conf + Low spatial (Isolated)')
    blue_patch = mpatches.Patch(color='#3498db', alpha=0.85, label='Low confidence')
    fig.legend(handles=[green_patch, red_patch, blue_patch],
               loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=11)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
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

    # Select sample
    sample_idx = 0
    question = dataset[sample_idx]['question']
    answer = dataset[sample_idx]['answer']

    prompt = f"""Question: {question}
Answer: Let's solve this step by step.
"""

    print(f"\nQuestion: {question}")
    print(f"Gold: {answer.split('####')[-1].strip()}")

    print("\nGenerating with trajectory logging...")
    generated_text, trajectory, final_tokens = generate_with_trajectory(
        model, tokenizer, prompt,
        steps=8, gen_length=128, block_length=32, threshold=0.9
    )

    print(f"\nGenerated: {generated_text[:200]}...")

    prompt_length = len(tokenizer(prompt).input_ids)

    print("\nGenerating motivation figures...")

    # Figure 1: Temporal Motivation
    plot_temporal_motivation(trajectory, tokenizer, final_tokens, prompt_length,
                            save_path='fig_temporal_motivation.pdf')

    # Figure 2: Spatial Motivation
    plot_spatial_motivation(trajectory, tokenizer, final_tokens, prompt_length,
                           save_path='fig_spatial_motivation.pdf')

    print("\n" + "="*50)
    print("Done! Generated two motivation figures:")
    print("  1. fig_temporal_motivation.pdf")
    print("  2. fig_spatial_motivation.pdf")
    print("="*50)


if __name__ == "__main__":
    main()
