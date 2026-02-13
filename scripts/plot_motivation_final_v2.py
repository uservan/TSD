"""
Final motivation figure for Sequential Greedy Decoding.
"""
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from tqdm import tqdm

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11


@torch.no_grad()
def analyze_greedy(model, tokenizer, prompt_text, gen_length=256, mask_id=126336):
    prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to(model.device)
    B, Lp = prompt.shape
    L = Lp + gen_length
    device = model.device

    x = torch.full((B, L), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt.clone()

    decode_step = {}
    predictions_at_step = {}

    for step in tqdm(range(gen_length), desc="Greedy", leave=False):
        mask_index = (x == mask_id)
        if mask_index[:, Lp:].sum() == 0:
            break

        logits = model(x).logits
        current_predictions = torch.argmax(logits, dim=-1)
        p = F.softmax(logits.float(), dim=-1)
        current_confidence = p.max(dim=-1).values

        predictions_at_step[step] = {}
        for pos in range(gen_length):
            abs_pos = Lp + pos
            if mask_index[0, abs_pos]:
                predictions_at_step[step][pos] = current_predictions[0, abs_pos].item()

        gen_mask = mask_index[0, Lp:L]
        gen_conf = current_confidence[0, Lp:L].clone()
        gen_conf[~gen_mask] = -float('inf')
        best_pos = gen_conf.argmax().item()

        x[0, Lp + best_pos] = current_predictions[0, Lp + best_pos]
        decode_step[best_pos] = step

    final_tokens = x[0, Lp:].cpu().numpy()

    token_analysis = []
    for pos in range(gen_length):
        final_token = final_tokens[pos]
        decoded_at = decode_step.get(pos, gen_length - 1)

        found_first_correct = None
        for step in range(decoded_at + 1):
            if step in predictions_at_step and pos in predictions_at_step[step]:
                if predictions_at_step[step][pos] == final_token:
                    found_first_correct = step
                    break

        if found_first_correct is None:
            found_first_correct = decoded_at

        inconsistent = max(0, found_first_correct)
        waiting = max(0, decoded_at - found_first_correct)

        token_analysis.append({
            'pos': pos,
            'decode_step': decoded_at,
            'first_correct_step': found_first_correct,
            'inconsistent_steps': inconsistent,
            'waiting_steps': waiting,
        })

    return token_analysis


def plot_motivation_final(token_analysis, save_path='fig_motivation.pdf', dataset_name='GSM8K'):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    positions = [t['pos'] for t in token_analysis]
    inconsistent = [t['inconsistent_steps'] for t in token_analysis]
    waiting = [t['waiting_steps'] for t in token_analysis]

    # ===== Left: Stacked bar per token position =====
    ax1 = axes[0]

    sample_rate = 4
    sampled_idx = list(range(0, len(positions), sample_rate))

    sampled_pos = [positions[i] for i in sampled_idx]
    sampled_inconsistent = [inconsistent[i] for i in sampled_idx]
    sampled_waiting = [waiting[i] for i in sampled_idx]

    x = np.arange(len(sampled_pos))
    width = 0.8

    bars1 = ax1.bar(x, sampled_inconsistent, width, label='Prediction Changing',
                    color='#3498db', alpha=0.85, edgecolor='white', linewidth=0.3)
    bars2 = ax1.bar(x, sampled_waiting, width, bottom=sampled_inconsistent,
                    label='Correct but Waiting', color='#e74c3c', alpha=0.85,
                    edgecolor='white', linewidth=0.3)

    ax1.set_xlabel('Token Position', fontsize=13)
    ax1.set_ylabel('Number of Steps', fontsize=13)
    ax1.set_title(f'(a) Decoding Steps Breakdown per Token ({dataset_name})', fontsize=14)

    # X-axis ticks
    tick_positions = list(range(0, len(sampled_pos), 8))
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([str(sampled_pos[i]) for i in tick_positions])

    ax1.legend(loc='upper right', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

    # ===== Right: Distribution of wasted steps =====
    ax2 = axes[1]

    all_waiting = np.array(waiting)
    total_tokens = len(all_waiting)

    categories = ['0', '1-10', '11-30', '31-60', '61-100', '101-150', '151-200', '>200']
    bounds = [(0, 0), (1, 10), (11, 30), (31, 60), (61, 100), (101, 150), (151, 200), (201, 10000)]
    colors_bar = ['#27ae60', '#f1c40f', '#f39c12', '#e67e22', '#e74c3c', '#c0392b', '#9b59b6', '#8e44ad']

    values = []
    for low, high in bounds:
        if low == high:
            count = (all_waiting == low).sum()
        else:
            count = ((all_waiting >= low) & (all_waiting <= high)).sum()
        values.append(count)

    percentages = [v / total_tokens * 100 for v in values]

    bars = ax2.bar(categories, percentages, color=colors_bar, alpha=0.85,
                   edgecolor='black', linewidth=0.8)

    ax2.set_xlabel('Wasted Steps (Correct but Waiting)', fontsize=13)
    ax2.set_ylabel('Percentage of Tokens (%)', fontsize=13)
    ax2.set_title(f'(b) Distribution of Wasted Steps ({dataset_name})', fontsize=14)
    ax2.set_ylim(0, max(percentages) * 1.25 if max(percentages) > 0 else 10)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    for bar, pct, val in zip(bars, percentages, values):
        if pct > 0.5:
            ax2.annotate(f'{pct:.1f}%',
                        xy=(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5),
                        ha='center', fontsize=10, fontweight='bold')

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
    print("Loading model...")
    model_path = "GSAI-ML/LLaDA-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = model.to("cuda").eval()

    # ===== GSM8K =====
    print("\n=== GSM8K ===")
    dataset = load_dataset("gsm8k", "main", split="test")
    question = dataset[0]['question']
    prompt = f"Question: {question}\nAnswer: Let's solve this step by step.\n"

    token_analysis = analyze_greedy(model, tokenizer, prompt, gen_length=256)

    waiting = [t['waiting_steps'] for t in token_analysis]
    print(f"Waste percentage: {sum(1 for w in waiting if w > 0) / 256 * 100:.1f}%")
    print(f"Avg waiting: {np.mean([w for w in waiting if w > 0]):.1f}")

    plot_motivation_final(token_analysis, save_path='fig_motivation_gsm8k_final.pdf', dataset_name='GSM8K')

    # ===== HumanEval =====
    print("\n=== HumanEval ===")
    dataset_he = load_dataset("openai/openai_humaneval", split="test")
    prompt = f"Complete the following Python function:\n\n{dataset_he[0]['prompt']}"

    token_analysis = analyze_greedy(model, tokenizer, prompt, gen_length=256)

    waiting = [t['waiting_steps'] for t in token_analysis]
    print(f"Waste percentage: {sum(1 for w in waiting if w > 0) / 256 * 100:.1f}%")
    print(f"Avg waiting: {np.mean([w for w in waiting if w > 0]):.1f}")

    plot_motivation_final(token_analysis, save_path='fig_motivation_humaneval_final.pdf', dataset_name='HumanEval')

    print("\nDone!")


if __name__ == "__main__":
    main()
