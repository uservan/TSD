# TSC-dLLM: Temporal-Spatial Consistency for Accelerating Diffusion Language Models

This repository contains the code for **TSC-dLLM**, a training-free method that improves the parallel decoding quality of diffusion-based large language models (dLLMs) through temporal-spatial consistency signals.

## Installation

```bash
pip install -r requirements.txt
```

## Evaluation

### HumanEval

```bash
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

task=humaneval
length=256
block_length=32
steps=$((length / block_length))

# TSC-dLLM (Temporal + Spatial + Trend)
accelerate launch llada/eval_llada.py --tasks ${task} \
--confirm_run_unsafe_code --model llada_dist \
--model_args model_path='GSAI-ML/LLaDA-8B-Instruct',gen_length=${length},steps=${steps},block_length=${block_length},threshold=0.9,trend_bonus=True,spatial_bonus=True,bonus_weight=0.02,spatial_weight=0.01,kernel_size=5,trend_weight=0.5,show_speed=True \
--output_path evals_results/tsc_dllm/humaneval-${length} --log_samples --batch_size 1

# Post-processing for HumanEval
python llada/postprocess_code.py {the samples_xxx.jsonl file under output_path}
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `trend_bonus` | Enable confidence trend modulation | `True` |
| `bonus_weight` | Base bonus weight (gamma) | `0.02` |
| `min_matches` | Minimum consecutive matches to activate bonus | `2` |
| `max_bonus` | Maximum self-consistency bonus | `0.08` |
| `spatial_weight` | Spatial consistency weight | `0.01` |
| `kernel_size` | Spatial convolution kernel size | `5` |
| `max_spatial_bonus` | Maximum spatial bonus | `0.04` |
| `trend_weight` | Trend modulation weight (alpha) | `0.5` |
| `threshold` | Confidence threshold for parallel decoding | `0.9` |

See [llada/eval.md](llada/eval.md) for the full evaluation guide with all methods and configurations.

## Project Structure

```
TSC-dLLM/
├── llada/
│   ├── model/                  # LLaDA model (dependency)
│   ├── generate.py             # Core: generation functions with TSC bonus
│   ├── eval_llada.py           # Evaluation harness
│   ├── eval.md                 # Detailed evaluation guide
│   ├── eval_gsm8k.sh           # GSM8K evaluation script
│   ├── eval_humaneval.sh       # HumanEval evaluation script
│   ├── postprocess_code.py     # Code post-processing utility
│   └── sanitize.py             # Code sanitization utility
├── scripts/                    # Visualization and analysis scripts
├── requirements.txt
├── LICENSE
└── README.md
```

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
