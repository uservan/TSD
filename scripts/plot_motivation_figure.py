"""
Generate motivation figure for GSM8K Sample #4 with gen_length=256.
Left: Stacked bar showing inconsistent vs consistent-but-not-decoded stages per token
Right: Percentage statistics with detailed step categories
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    return logits + temperature * torch.randn_like(logits)


@torch.no_grad()
def analyze_sample_detailed(model, tokenizer, prompt_text, gen_length=256, block_length=32,
                            steps=None, temperature=0., mask_id=126336):
    """
    Analyze each token's prediction history in detail.
    Track: inconsistent steps, consistent-but-waiting steps, decode step.
    """
    if steps is None:
        steps = gen_length

    prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(model.device)
    B, Lp = prompt.shape
    L = Lp + gen_length
    device = model.device

    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks

    # Track prediction history for each position
    prediction_history = {pos: [] for pos in range(gen_length)}
    decode_step = {}

    global_step = 0

    for num_block in range(num_blocks):
        block_start = Lp + num_block * block_length
        block_end = Lp + (num_block + 1) * block_length

        for local_step in range(steps_per_block):
            mask_index = (x == mask_id)

            if mask_index[:, block_start:block_end].sum() == 0:
                break

            logits = model(x).logits
            mask_index[:, block_end:] = False

            logits_with_noise = add_gumbel_noise(logits, temperature)
            current_predictions = torch.argmax(logits_with_noise, dim=-1)

            # Record prediction for each masked position
            for pos in range(gen_length):
                abs_pos = Lp + pos
                if mask_index[0, abs_pos]:
                    prediction_history[pos].append({
                        'step': global_step,
                        'prediction': current_predictions[0, abs_pos].item()
                    })

            # Decode one token per step (highest confidence in block)
            block_mask = mask_index[0, block_start:block_end]
            if block_mask.sum() > 0:
                p = F.softmax(logits.float(), dim=-1)
                current_confidence = p.max(dim=-1).values

                block_conf = current_confidence[0, block_start:block_end].clone()
                block_conf[~block_mask] = -float('inf')
                best_idx = block_conf.argmax()
                abs_pos = block_start + best_idx.item()
                rel_pos = abs_pos - Lp

                x[0, abs_pos] = current_predictions[0, abs_pos]
                decode_step[rel_pos] = global_step

            global_step += 1

    final_tokens = x[0, Lp:].cpu().numpy()

    # Analyze each token: find first consistent prediction
    token_analysis = []

    for pos in range(gen_length):
        final_token = final_tokens[pos]
        history = prediction_history[pos]
        decoded_at = decode_step.get(pos, global_step - 1)

        # Find first step where prediction matches final token
        first_correct_step = None
        for h in history:
            if h['prediction'] == final_token:
                first_correct_step = h['step']
                break

        if first_correct_step is None:
            first_correct_step = decoded_at

        # Calculate stages
        # Inconsistent stage: from first prediction to first correct prediction
        first_step = history[0]['step'] if history else 0
        inconsistent_steps = max(0, first_correct_step - first_step)

        # Consistent but waiting stage: from first correct to decode
        waiting_steps = max(0, decoded_at - first_correct_step)

        token_analysis.append({
            'pos': pos,
            'first_step': first_step,
            'first_correct_step': first_correct_step,
            'decode_step': decoded_at,
            'inconsistent_steps': inconsistent_steps,
            'waiting_steps': waiting_steps,
            'total_steps': decoded_at - first_step + 1
        })

    return token_analysis, final_tokens, global_step


def plot_motivation_figure(token_analysis, save_path='fig_motivation_gsm8k.pdf'):
    """Generate the two-panel motivation figure."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    positions = [t['pos'] for t in token_analysis]
    inconsistent = [t['inconsistent_steps'] for t in token_analysis]
    waiting = [t['waiting_steps'] for t in token_analysis]

    # ===== Left: Stacked bar chart per token position =====
    ax1 = axes[0]

    # Sample every N tokens to avoid overcrowding (show ~64 bars)
    sample_rate = max(1, len(positions) // 64)
    sampled_idx = list(range(0, len(positions), sample_rate))

    sampled_pos = [positions[i] for i in sampled_idx]
    sampled_inconsistent = [inconsistent[i] for i in sampled_idx]
    sampled_waiting = [waiting[i] for i in sampled_idx]

    x = np.arange(len(sampled_pos))
    width = 0.8

    # Stacked bar: inconsistent (bottom) + waiting (top)
    bars1 = ax1.bar(x, sampled_inconsistent, width, label='Prediction Changing',
                    color='#3498db', alpha=0.85, edgecolor='white', linewidth=0.3)
    bars2 = ax1.bar(x, sampled_waiting, width, bottom=sampled_inconsistent,
                    label='Correct but Waiting', color='#e74c3c', alpha=0.85,
                    edgecolor='white', linewidth=0.3)

    ax1.set_xlabel('Token Position', fontsize=13)
    ax1.set_ylabel('Number of Steps', fontsize=13)
    ax1.set_title('(a) Decoding Steps Breakdown per Token', fontsize=14)

    # Set x-ticks to show actual positions
    tick_step = max(1, len(sampled_pos) // 8)
    ax1.set_xticks(x[::tick_step])
    ax1.set_xticklabels([str(sampled_pos[i]) for i in range(0, len(sampled_pos), tick_step)])

    ax1.legend(loc='upper right', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add average line
    avg_total = np.mean([i + w for i, w in zip(sampled_inconsistent, sampled_waiting)])
    ax1.axhline(y=avg_total, color='#2c3e50', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.text(len(x) * 0.02, avg_total + 0.5, f'Avg: {avg_total:.1f}', fontsize=10, color='#2c3e50')

    # ===== Right: Percentage breakdown by waiting steps =====
    ax2 = axes[1]

    all_waiting = np.array(waiting)
    total_tokens = len(all_waiting)

    # More detailed categories
    categories = []
    values = []
    colors = []

    # 0 steps (efficient)
    cat_0 = (all_waiting == 0).sum()
    categories.append('0')
    values.append(cat_0)
    colors.append('#27ae60')

    # 1-2 steps
    cat_1_2 = ((all_waiting >= 1) & (all_waiting <= 2)).sum()
    categories.append('1-2')
    values.append(cat_1_2)
    colors.append('#f1c40f')

    # 3-5 steps
    cat_3_5 = ((all_waiting >= 3) & (all_waiting <= 5)).sum()
    categories.append('3-5')
    values.append(cat_3_5)
    colors.append('#f39c12')

    # 6-10 steps
    cat_6_10 = ((all_waiting >= 6) & (all_waiting <= 10)).sum()
    categories.append('6-10')
    values.append(cat_6_10)
    colors.append('#e67e22')

    # 11-15 steps
    cat_11_15 = ((all_waiting >= 11) & (all_waiting <= 15)).sum()
    categories.append('11-15')
    values.append(cat_11_15)
    colors.append('#e74c3c')

    # 16-20 steps
    cat_16_20 = ((all_waiting >= 16) & (all_waiting <= 20)).sum()
    categories.append('16-20')
    values.append(cat_16_20)
    colors.append('#c0392b')

    # 21-25 steps
    cat_21_25 = ((all_waiting >= 21) & (all_waiting <= 25)).sum()
    categories.append('21-25')
    values.append(cat_21_25)
    colors.append('#9b59b6')

    # >25 steps
    cat_26_plus = (all_waiting > 25).sum()
    categories.append('>25')
    values.append(cat_26_plus)
    colors.append('#8e44ad')

    percentages = [v / total_tokens * 100 for v in values]

    bars = ax2.bar(categories, percentages, color=colors, alpha=0.85,
                   edgecolor='black', linewidth=0.8)

    ax2.set_xlabel('Wasted Steps (Correct but Waiting)', fontsize=13)
    ax2.set_ylabel('Percentage of Tokens (%)', fontsize=13)
    ax2.set_title('(b) Distribution of Wasted Steps', fontsize=14)
    ax2.set_ylim(0, max(percentages) * 1.2)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add percentage labels
    for bar, pct, val in zip(bars, percentages, values):
        if pct > 0:
            ax2.annotate(f'{pct:.1f}%',
                        xy=(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5),
                        ha='center', fontsize=10, fontweight='bold')

    # Summary statistics
    tokens_with_waste = (all_waiting > 0).sum()
    total_wasted = all_waiting.sum()
    avg_waste = all_waiting[all_waiting > 0].mean() if tokens_with_waste > 0 else 0

    summary_text = (f"Tokens with waste: {tokens_with_waste}/{total_tokens} "
                   f"({tokens_with_waste/total_tokens*100:.1f}%)\n"
                   f"Total wasted steps: {total_wasted}\n"
                   f"Avg wasted steps: {avg_waste:.1f}")

    ax2.text(0.98, 0.98, summary_text, transform=ax2.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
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

    # Load GSM8K Sample #4
    print("\nLoading GSM8K Sample #4...")
    dataset = load_dataset("gsm8k", "main", split="test")
    sample_idx = 4
    question = dataset[sample_idx]['question']
    prompt = f"Question: {question}\nAnswer: Let's solve this step by step.\n"

    print(f"Question: {question[:100]}...")

    # Analyze with gen_length=256, steps=256
    print("\nAnalyzing sample with fixed-step baseline...")
    print("gen_length=256, steps=256, block_length=32")

    token_analysis, final_tokens, total_steps = analyze_sample_detailed(
        model, tokenizer, prompt,
        gen_length=256, steps=256, block_length=32
    )

    # Print statistics
    waiting_steps = [t['waiting_steps'] for t in token_analysis]
    inconsistent_steps = [t['inconsistent_steps'] for t in token_analysis]

    print(f"\n=== Analysis Results ===")
    print(f"Total tokens: 256")
    print(f"Total steps: {total_steps}")
    print(f"Tokens with waiting (waste): {sum(1 for w in waiting_steps if w > 0)}")
    print(f"Waste percentage: {sum(1 for w in waiting_steps if w > 0) / 256 * 100:.1f}%")
    print(f"Total wasted steps: {sum(waiting_steps)}")
    print(f"Avg waiting steps: {np.mean(waiting_steps):.2f}")
    print(f"Avg inconsistent steps: {np.mean(inconsistent_steps):.2f}")

    # Generate figure
    print("\nGenerating motivation figure...")
    plot_motivation_figure(token_analysis, save_path='fig_motivation_gsm8k_sample4.pdf')

    print("\nDone!")


if __name__ == "__main__":
    main()
