# Where Should an RL Update Live in a 4-Bit Language Model?

Reinforcement learning with verifiable rewards is usually run on a 16-bit model, while the model is often served as a 4-bit
checkpoint. This project studies how the two can be combined for 4-bit GPTQ checkpoints, on eight model-task pairs from four
families (Qwen2.5, Llama 3.2, OLMo 2 and Gemma 3, 1B to 7B):

- An RL update moves a typical weight by about 1 % of the 4-bit grid spacing, so rounding it onto the checkpoint's grid erases its gain.
- Quantizing after RL costs about as much accuracy as quantizing the untrained model.
- RL on the checkpoint's per-group scales with the integer codes frozen (scale-space RL) reaches slightly higher held-out
  accuracy than RL on a 16-bit LoRA followed by GPTQ (RL-then-GPTQ) in all eight pairs. The difference is below the cost of
  quantizing and grows with it.

## Layout

| Path | Contents |
|---|---|
| `quant/` | GPTQ and AWQ export (`quantize.py`), the 4-bit linear layer with trainable group scales (`quant_linear.py`) |
| `rl/`, `sft/` | GRPO trainer (`train_grpo.py`), SFT trainer and its data (`train_sft.py`, `make_rft_data.py`) |
| `eval/` | vLLM evaluation and scoring |
| `analysis/` | Conversions between checkpoints (merge, round, re-quantize) and the update-size and serving measurements |
| `configs/<experiment>/` | One YAML file per training run |
| `scripts/` | The experiments, step by step (see below) |
| `results/` | The result files behind every number in the report (accuracies with per-problem counts, pilots, update sizes, logs) |
| `report/` | `make_tables.py` and `make_figures.py`, which turn the result files into the report's tables and figures (see `report/README.md`) |
| `data/` | Scripts that build the data sets, and the ids of the training prompts each experiment used |

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock
export PY=.venv/bin/python
```

Training and evaluation need a GPU. Models up to 3B were run on one 24 GB card, the two 7B models on an A100.

## Result files

Result files are named by what was evaluated. In `results/heldout/<experiment>/`:

| File | Model |
|---|---|
| `int4_start`, `start16` | the INT4 start and the 16-bit start |
| `scale_s*` | scale-space RL checkpoints (Gemma: `scale_lr5e-4_s*` at the rate the pilots selected, `scale_lr1.5e-4_s*` at the second rate) |
| `rlgptq_s*`, `rl16_s*` | RL-then-GPTQ checkpoints, and the same merged 16-bit LoRA models before GPTQ |
| `int4lora_{adapter,rounded,regptq,m16,g16}_s*` | the INT4 LoRA kept beside the INT4 model, merged into the 4-bit checkpoint and rounded, merged and GPTQ re-run, merged into the 16-bit model, and that model after GPTQ |
| `sft_scale_s*`, `sft_gptq_s*`, `sft16_s*` | the SFT control: scales, 16-bit LoRA after GPTQ, 16-bit LoRA before GPTQ |

Every row is held-out accuracy at T = 0.6, top-p 0.95 with 8 samples per problem: 600 MATH test problems for Qwen2.5 and the 1,319
GSM8K test problems for the others.

## Running the experiments

Run from the repository root. Each step is skipped when its output exists, and training resumes from its last checkpoint.
Trained models go to `runs/`, quantized starts to `models/`.

| Script | What it does | In the report |
|---|---|---|
| `scripts/00_prepare_data.sh` | data sets, the training prompts of Qwen2.5-1.5B, the shared calibration set | Section 5.1 |
| `scripts/run_experiment.sh <name>` | INT4 start, training prompts, learning-rate pilots, three seeds of scale-space RL and of the 16-bit LoRA, merge and GPTQ, held-out evaluation | Tables 3, 5, 8, 9, Figures 3b, 4 |
| `scripts/gemma_second_rate.sh` | scale-space RL on Gemma 3 1B at the second learning rate | Appendix E, Table 10, Figure 5 |
| `scripts/int4_lora.sh <name>` | the INT4 LoRA and the five ways of writing it into a checkpoint | Figure 2b, Table 7 |
| `scripts/sft_control.sh <name>` | the SFT control, and the three-pass check at Qwen2.5-1.5B | Table 2, Appendix A |
| `scripts/other_quantizers.sh <name>` | asymmetric GPTQ (Qwen2.5-1.5B, Llama 3.2 1B) and AWQ (Qwen2.5-1.5B) | Figure 3a, Tables 8, 9, Appendix D |
| `scripts/ai2_rlvr_check.sh` | AI2's full-parameter RLVR update of OLMo 2 1B and our LoRA update, written into 4 bits in three ways | Table 4 |
| `scripts/measurements.sh` | update-size histogram, update size by training length, serving cost | Figure 2a, Tables 1, 6 |
| `scripts/collect_results.sh` | copies pilot outcomes and update statistics from `runs/` to `results/` | Tables 3, 5 |

`<name>` is one of `qwen15b qwen3b qwen7b llama1b llama3b olmo1b olmo7b gemma1b` (settings in `scripts/experiments.sh`).
A 250-step GRPO run of Gemma 3 1B (2,048-token completions) takes about 11 hours on an RTX 4090.

The scripts in `scripts/` are the commands that produced the results, regrouped by experiment and renamed to one layout.
They have not been re-run from start to finish in this form. The original runs also restarted crashed jobs automatically, which is left out here.
The trainer and `quant_linear.py` contain a few options the report does not use.

### Models and data

- Qwen2.5-Instruct 1.5B, 3B, 7B and Gemma 3 1B-IT are loaded by their Hugging Face names. Gemma and Llama are gated models.
- Llama 3.2 1B and 3B Instruct: `scripts/make_llama_dirs.py` makes the working copies (one BOS token, a fixed date in the template).
- OLMo 2 1B and 7B: the checkpoints after direct preference optimization, downloaded to `models/olmo1b_dpo` and `models/olmo7b_dpo`.
- `data/prep.py` and `data/make_confirm.py` build the GSM8K and MATH files from their public sources. Problem text is not stored here.
  `data/prompt_ids/` lists the ids of the training prompts each experiment used, since the prompt filter depends on sampled completions.
- All eight INT4 starts use symmetric 4-bit GPTQ with group size 128 (GPTQModel), calibrated on the same 256 correct solutions to MATH
  training problems sampled from the 16-bit Qwen2.5-1.5B-Instruct model.

Not in this release: the script that measures how often the untrained Llama 3.2 1B boxes its answers (`results/format/`) and the 60-step
MATH pilot of OLMo 2 1B (`results/math_screen/`). Their result files are included.

## License

Apache License 2.0, see `LICENSE`.
