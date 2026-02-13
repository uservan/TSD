"""
Analyze wasted steps in threshold-based decoding.
- Left: Distribution of steps between first correct prediction and final decoding
- Right: Percentage of tokens with wasted steps (predicted correctly but below threshold)
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from collections import defaultdict
from tqdm import tqdm

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    return logits + temperature * torch.randn_like(logits)


@torch.no_grad()
def analyze_single_sample(model, tokenizer, prompt_text, gen_length=256, block_length=32,
                          temperature=0., mask_id=126336, threshold=0.9):
    """
    Analyze a single sample and collect:
    - For each position: first step when correct token was predicted
    - For each position: step when token was finally decoded (confidence > threshold)
    - Wasted steps = final_step - first_correct_step
    """
    prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(model.device)
    B, Lp = prompt.shape
    L = Lp + gen_length
    device = model.device

    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    num_blocks = gen_length // block_length
    steps_per_block = gen_length // block_length  # Use same as baseline

    # Tracking for analysis
    first_prediction = {}  # position -> (step, token_id)
    first_correct_step = {}  # position -> step (when final token was first predicted)
    final_decode_step = {}  # position -> step (when token was decoded)

    # Track all predictions at each step
    prediction_history = []  # list of (step, predictions, confidence, mask)

    global_step = 0

    for num_block in range(num_blocks):
        block_start = Lp + num_block * block_length
        block_end = Lp + (num_block + 1) * block_length

        for local_step in range(steps_per_block * 5):  # Allow more iterations
            mask_index = (x == mask_id)

            if mask_index[:, block_start:block_end].sum() == 0:
                break

            logits = model(x).logits
            mask_index[:, block_end:] = 0

            logits_with_noise = add_gumbel_noise(logits, temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            p = F.softmax(logits.float(), dim=-1)
            current_confidence = p.max(dim=-1).values

            # Store history
            prediction_history.append({
                'step': global_step,
                'predictions': current_predictions[0, Lp:].cpu().numpy().copy(),
                'confidence': current_confidence[0, Lp:].cpu().numpy().copy(),
                'is_masked': mask_index[0, Lp:].cpu().numpy().copy(),
            })

            # Decode tokens above threshold
            transfer_mask = (current_confidence > threshold) & mask_index

            # Record decode step for transferred tokens
            for pos in range(Lp, L):
                if transfer_mask[0, pos] and (pos - Lp) not in final_decode_step:
                    final_decode_step[pos - Lp] = global_step

            x[transfer_mask] = current_predictions[transfer_mask]

            # Force decode if no transfers in this block
            if transfer_mask[:, block_start:block_end].sum() == 0 and mask_index[:, block_start:block_end].sum() > 0:
                block_mask = mask_index[0, block_start:block_end]
                if block_mask.sum() > 0:
                    block_conf = current_confidence[0, block_start:block_end].clone()
                    block_conf[~block_mask] = -1
                    best_idx = block_conf.argmax()
                    abs_pos = block_start + best_idx
                    x[0, abs_pos] = current_predictions[0, abs_pos]

                    if (abs_pos - Lp) not in final_decode_step:
                        final_decode_step[abs_pos - Lp] = global_step

            global_step += 1

    # Get final tokens
    final_tokens = x[0, Lp:].cpu().numpy()

    # Now analyze: for each position, find when the final token was first predicted
    for pos in range(gen_length):
        final_token = final_tokens[pos]

        for hist in prediction_history:
            if hist['is_masked'][pos]:  # Only count when position was still masked
                if hist['predictions'][pos] == final_token:
                    first_correct_step[pos] = hist['step']
                    break

        # If never found in history, set to final decode step
        if pos not in first_correct_step:
            first_correct_step[pos] = final_decode_step.get(pos, global_step - 1)

    # Calculate wasted steps
    wasted_steps = {}
    for pos in range(gen_length):
        if pos in final_decode_step and pos in first_correct_step:
            wasted = final_decode_step[pos] - first_correct_step[pos]
            wasted_steps[pos] = max(0, wasted)
        else:
            wasted_steps[pos] = 0

    return {
        'wasted_steps': wasted_steps,
        'first_correct_step': first_correct_step,
        'final_decode_step': final_decode_step,
        'prediction_history': prediction_history,
        'final_tokens': final_tokens,
        'gen_length': gen_length,
        'total_steps': global_step,
    }


def collect_statistics(model, tokenizer, dataset, num_samples=10, gen_length=256):
    """Collect statistics from multiple samples."""
    all_wasted = []
    all_results = []

    for i in tqdm(range(num_samples), desc="Collecting samples"):
        question = dataset[i]['question']
        prompt = f"Question: {question}\nAnswer: Let's solve this step by step.\n"

        result = analyze_single_sample(model, tokenizer, prompt, gen_length=gen_length)
        all_results.append(result)

        for pos, wasted in result['wasted_steps'].items():
            all_wasted.append(wasted)

    return all_wasted, all_results


def plot_wasted_steps_analysis(all_wasted, save_path='fig_wasted_steps_analysis.pdf'):
    """
    Plot the wasted steps analysis figure.
    Left: Distribution of wasted steps (histogram)
    Right: Percentage breakdown by wasted step count
    """
    all_wasted = np.array(all_wasted)
    total_tokens = len(all_wasted)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ===== Left: Histogram of wasted steps =====
    ax1 = axes[0]

    # Count distribution
    max_wasted = min(int(all_wasted.max()), 15)
    bins = np.arange(0, max_wasted + 2) - 0.5

    counts, bin_edges, patches = ax1.hist(all_wasted, bins=bins, color='#3498db',
                                          alpha=0.8, edgecolor='black', linewidth=0.8)

    # Color code: 0 = green (no waste), >0 = gradient red
    for i, (count, patch) in enumerate(zip(counts, patches)):
        if i == 0:
            patch.set_facecolor('#27ae60')  # Green for 0 wasted
        else:
            # Red gradient based on waste
            intensity = min(1.0, 0.4 + i * 0.1)
            patch.set_facecolor(plt.cm.Reds(intensity))

    ax1.set_xlabel('Wasted Steps', fontsize=13)
    ax1.set_ylabel('Number of Tokens', fontsize=13)
    ax1.set_title('(a) Distribution of Wasted Steps per Token', fontsize=14)
    ax1.set_xlim(-0.5, max_wasted + 0.5)
    ax1.set_xticks(range(0, max_wasted + 1))
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add percentage labels on bars
    for i, (count, patch) in enumerate(zip(counts, patches)):
        if count > 0:
            pct = count / total_tokens * 100
            ax1.annotate(f'{pct:.1f}%', xy=(i, count + total_tokens * 0.01),
                        ha='center', fontsize=9)

    # ===== Right: Percentage breakdown =====
    ax2 = axes[1]

    # Calculate percentages
    zero_waste = (all_wasted == 0).sum()
    waste_1 = (all_wasted == 1).sum()
    waste_2 = (all_wasted == 2).sum()
    waste_3 = (all_wasted == 3).sum()
    waste_4 = (all_wasted == 4).sum()
    waste_5_plus = (all_wasted >= 5).sum()

    categories = ['0 steps\n(Efficient)', '1 step', '2 steps', '3 steps', '4 steps', '≥5 steps']
    values = [zero_waste, waste_1, waste_2, waste_3, waste_4, waste_5_plus]
    percentages = [v / total_tokens * 100 for v in values]

    colors = ['#27ae60', '#f39c12', '#e67e22', '#e74c3c', '#c0392b', '#8e44ad']

    bars = ax2.bar(categories, percentages, color=colors, alpha=0.85,
                   edgecolor='black', linewidth=0.8)

    ax2.set_xlabel('Wasted Steps Category', fontsize=13)
    ax2.set_ylabel('Percentage of Tokens (%)', fontsize=13)
    ax2.set_title('(b) Token Distribution by Wasted Steps', fontsize=14)
    ax2.set_ylim(0, max(percentages) * 1.15)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add value labels
    for bar, pct, val in zip(bars, percentages, values):
        ax2.annotate(f'{pct:.1f}%\n({val})',
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height() + 1),
                    ha='center', fontsize=10, fontweight='bold')

    # Calculate total wasted
    total_wasted_steps = all_wasted.sum()
    tokens_with_waste = (all_wasted > 0).sum()
    avg_waste = all_wasted[all_wasted > 0].mean() if tokens_with_waste > 0 else 0

    # Add summary text
    summary_text = (f"Total tokens: {total_tokens}\n"
                   f"Tokens with waste: {tokens_with_waste} ({tokens_with_waste/total_tokens*100:.1f}%)\n"
                   f"Total wasted steps: {total_wasted_steps}\n"
                   f"Avg waste (if >0): {avg_waste:.2f} steps")

    ax2.text(0.98, 0.98, summary_text, transform=ax2.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()

    # Print detailed statistics
    print("\n" + "="*50)
    print("DETAILED STATISTICS")
    print("="*50)
    print(f"Total tokens analyzed: {total_tokens}")
    print(f"Tokens with 0 wasted steps (efficient): {zero_waste} ({zero_waste/total_tokens*100:.1f}%)")
    print(f"Tokens with ≥1 wasted step: {tokens_with_waste} ({tokens_with_waste/total_tokens*100:.1f}%)")
    print(f"Total wasted steps: {total_wasted_steps}")
    print(f"Average wasted steps per token: {total_wasted_steps/total_tokens:.2f}")
    print(f"Average wasted (among wasted tokens): {avg_waste:.2f}")
    print("="*50)


def main():
    print("Loading model and tokenizer...")
    model_path = "GSAI-ML/LLaDA-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = model.to("cuda").eval()

    print("Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main", split="test")

    print("\nCollecting statistics from multiple samples...")
    print("Using gen_length=256, threshold=0.9")

    all_wasted, all_results = collect_statistics(
        model, tokenizer, dataset,
        num_samples=5,  # Use 5 samples for reasonable statistics
        gen_length=256
    )

    print(f"\nTotal tokens collected: {len(all_wasted)}")

    plot_wasted_steps_analysis(all_wasted, save_path='fig_wasted_steps_analysis.pdf')

    print("\nDone!")


if __name__ == "__main__":
    main()
