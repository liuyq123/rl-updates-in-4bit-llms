"""GRPO on a GPTQ-INT4 base with a chosen trainable set. One recipe for every arm.
Usage: python rl/train_grpo.py --config configs/pilot_A_lora.yaml [--resume]
Arms: lora (PEFT LoRA on QuantLinear), scales (theta only), norms (RMSNorm gains + QKV biases), bf16_lora (no quant), qalora (QA-LoRA).
"""
import argparse, json, os, sys, time, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from eval.scoring import build_messages, is_correct
from rl.rewards import correctness_reward, make_shuffled_reward
from quant.quant_linear import quantize_model_inplace, set_trainable, iter_vllm_weights, QuantLinear


def load_jsonl(p, limit=0):
    rows = [json.loads(l) for l in open(p)]
    return rows[:limit] if limit else rows


class JsonLogCallback(TrainerCallback):
    def __init__(self, path):
        self.path, self.t0 = path, time.time()
    def on_log(self, args, state, control, logs=None, **kw):
        rec = dict(step=state.global_step, wall=time.time() - self.t0,
                   max_mem_gb=torch.cuda.max_memory_allocated() / 2**30, **(logs or {}))
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


class DevEvalCallback(TrainerCallback):
    """Greedy dev-set accuracy through the colocated vLLM engine every `every` steps (and at step 0)."""
    def __init__(self, trainer, dev_rows, every, path, max_tokens, n_sample=4, prompt_ids=False):
        self.tr, self.rows, self.every, self.path, self.max_tokens, self.n_sample = trainer, dev_rows, every, path, max_tokens, n_sample
        self.prompt_ids = prompt_ids
        self.done0 = False
    def _run(self, step):
        from vllm import SamplingParams
        tok = self.tr.processing_class
        prompts = [tok.apply_chat_template(build_messages(r["question"]), tokenize=False,
                                           add_generation_prompt=True) for r in self.rows]
        # dev_prompt_ids (Gemma): vLLM tokenizes text prompts with add_special_tokens=True, doubling the <bos> that
        # Gemma's chat template already has. Pass token ids instead, as TRL does for the rollouts. Off by default (Qwen: same ids).
        if self.prompt_ids:
            prompts = [{"prompt_token_ids": tok(p, add_special_tokens=False).input_ids} for p in prompts]
        vg = self.tr.vllm_generation
        sleep = getattr(vg, "enable_sleep_mode", False)  # level-2 sleep discards the engine's weights: always re-push, then wake the KV cache
        if sleep or self.tr._last_loaded_step != self.tr.state.global_step:
            vg.sync_weights(); self.tr._last_loaded_step = self.tr.state.global_step
        if sleep:
            vg.llm.wake_up(tags=["kv_cache"])
        outs = vg.llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=self.max_tokens))
        texts = [o.outputs[0].text for o in outs]
        acc = sum(is_correct(t, r["answer"]) for t, r in zip(texts, self.rows)) / len(self.rows)
        boxed = sum("\\boxed" in t for t in texts) / len(texts)
        ln = sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)
        outs_s = vg.llm.generate(prompts, SamplingParams(temperature=1.0, n=self.n_sample, max_tokens=self.max_tokens, seed=0))
        acc_s = sum(is_correct(c.text, r["answer"]) for o, r in zip(outs_s, self.rows) for c in o.outputs) / (len(self.rows) * self.n_sample)
        if sleep:  # back to sleep, as TRL leaves it after each generation
            vg.llm.sleep(level=2); vg._llm_weights_sleeping = True
        rec = dict(step=step, dev_acc=acc, dev_acc_T1=acc_s, boxed_rate=boxed, mean_len=ln)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[dev] step {step} greedy={acc:.4f} avg@{self.n_sample}T1={acc_s:.4f} boxed={boxed:.3f} len={ln:.0f}", flush=True)
    def on_train_begin(self, args, state, control, **kw):
        if state.global_step == 0 and not self.done0:
            self.done0 = True; self._run(0)
    def on_step_end(self, args, state, control, **kw):
        if state.global_step % self.every == 0:
            self._run(state.global_step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = cfg["output_dir"]; os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    torch.manual_seed(cfg.get("seed", 0))
    # cuda_mem_cap (Gemma): on WSL the driver can spill GPU allocations into system RAM instead of raising OOM; an
    # oversized Gemma run sat at 24.1 of 24.6 GB for 35 min without a step and the VM later froze. Cap the caching allocator so
    # such a run fails fast. Off by default.
    if cfg.get("cuda_mem_cap"):
        torch.cuda.set_per_process_memory_fraction(float(cfg["cuda_mem_cap"]))
        print(f"cuda_mem_cap: caching allocator limited to {float(cfg['cuda_mem_cap']):.2f} of the device", flush=True)

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    # build_on_cpu (7B): INT4 surgery on the GPU interleaves the int8 codes with the BF16 weights it replaces, so the
    # freed BF16 blocks cannot be released and vLLM's startup check sees ~12 GB less free (jobs 13221, 13249). Same tensors either way.
    build_cpu = cfg.get("build_on_cpu", False)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16, device_map="cpu" if build_cpu else "cuda")
    arm = cfg["arm"]
    if arm != "bf16_lora":
        replaced, meta = quantize_model_inplace(model, cfg["gptq_dir"])
        print(f"quantized {len(replaced)} linears, {meta}", flush=True)
    peft_config = None
    if arm in ("lora", "bf16_lora"):
        from peft import LoraConfig
        set_trainable(model, "frozen")
        peft_config = LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32),
                                 lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    else:
        n = set_trainable(model, arm, cfg.get("lora_r", 16), cfg.get("lora_alpha", 32))  # rank/alpha used by arm qalora only
        print(f"arm={arm}: {n/1e6:.3f}M trainable params", flush=True)
    if build_cpu:
        model.to("cuda")

    torch.cuda.synchronize()
    print(f"GPU mem after model build: {torch.cuda.memory_allocated()/2**30:.2f} GB allocated, {torch.cuda.max_memory_allocated()/2**30:.2f} GB peak", flush=True)
    if cfg.get("vllm_sleep", False):  # release whatever the build left cached before vLLM measures free memory (alone not enough at 7B: see build_on_cpu)
        torch.cuda.empty_cache()
    train = load_jsonl(cfg["train_data"], cfg.get("train_limit", 0))
    # Rollout-context guard: vLLM rejects a prompt longer than its context, which killed the 7B pilot at the same step
    # on every resume (one 1,698-token prompt). Drop such prompts. No-op for the 1.5B and 3B sets (longest prompts 1,071 and 947).
    ctx = cfg.get("max_prompt_length", 512) + cfg.get("max_completion_length", 1024)
    n_all = len(train)
    train = [r for r in train if len(tok(tok.apply_chat_template(build_messages(r["question"]), tokenize=False,
                                                              add_generation_prompt=True)).input_ids) <= ctx]
    if len(train) < n_all:
        print(f"dropped {n_all - len(train)} of {n_all} training prompts longer than the {ctx}-token rollout context", flush=True)
    ds = Dataset.from_list([dict(prompt=build_messages(r["question"]), answer=r["answer"]) for r in train])
    dev = load_jsonl(cfg["dev_data"], cfg.get("dev_limit", 0))

    G = cfg.get("num_generations", 8); P = cfg.get("prompts_per_step", 32)
    micro = cfg.get("micro_batch", 8)
    args = GRPOConfig(
        output_dir=out, seed=cfg.get("seed", 0),
        max_steps=cfg["steps"], learning_rate=float(cfg["lr"]),
        lr_scheduler_type="constant_with_warmup", warmup_steps=cfg.get("warmup_steps", 10),
        adam_beta1=0.9, adam_beta2=0.99, weight_decay=0.0, max_grad_norm=cfg.get("max_grad_norm", 1.0),
        per_device_train_batch_size=micro, gradient_accumulation_steps=P * G // micro,
        num_generations=G, num_iterations=1,
        max_completion_length=cfg.get("max_completion_length", 1024),
        temperature=cfg.get("temperature", 1.0), top_p=cfg.get("top_p", 1.0), top_k=cfg.get("top_k", 0), # top_p/top_k: Gemma recipe pilots; defaults = every earlier run
        loss_type=cfg.get("loss_type", "dapo"), epsilon=0.2, epsilon_high=0.28, beta=0.0,
        scale_rewards=cfg.get("scale_rewards", "none"),
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=cfg.get("vllm_gpu_mem", 0.35),
        # vLLM importance-sampling mode: TRL's default sequence_mask (every earlier run) multiplies each sequence's loss by
        # exp(sum of trainer - vLLM token logprob gaps) and zeroes it above 3; token_truncate clamps per-token ratios at 3 instead (Gemma pilots)
        vllm_importance_sampling_mode=cfg.get("vllm_is_mode", "sequence_mask"),
        vllm_enable_sleep_mode=cfg.get("vllm_sleep", False), # 7B on A100 40 GB; off for every earlier run
        vllm_max_model_length=cfg.get("max_prompt_length", 512) + cfg.get("max_completion_length", 1024) + 16,
        bf16=True, gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        logging_steps=1, save_steps=cfg.get("save_steps", 25), save_total_limit=3, save_strategy="steps",
        report_to=cfg.get("report_to", "none"), run_name=os.path.basename(out),
        log_completions=False, remove_unused_columns=False, dataloader_num_workers=0,
        shuffle_dataset=True,
    )
    # reward_mode: "correct" = every earlier run; "shuffled" = the same rewards dealt at random within each prompt's samples (control)
    mode = cfg.get("reward_mode", "correct"); assert mode in ("correct", "shuffled"), mode
    reward = correctness_reward if mode == "correct" else make_shuffled_reward(G, cfg.get("seed", 0))
    print(f"reward: {reward.__name__}", flush=True)
    trainer = GRPOTrainer(model=model, reward_funcs=reward, args=args, train_dataset=ds,
                          processing_class=tok, peft_config=peft_config)

    # --- custom weight sync: dequantized (+merged) BF16 weights instead of raw parameters
    if arm != "bf16_lora":
        vg = trainer.vllm_generation
        fix = vg._fix_param_name_to_vllm
        def _iter():
            for name, w in iter_vllm_weights(trainer.model):
                yield fix(name), w
        vg._iter_named_params = _iter

    # vLLM "Transformers backend" models (OLMo 2): vLLM 0.29 has no native Olmo2 and wraps the HF model class instead,
    # decorating it in-process with support_torch_compile, which REPLACES Olmo2Model.__init__ / __call__ on the very class the trainer's
    # model uses. The trainer's instance predates the patch, so it has no do_not_compile attribute -> AttributeError at its first forward.
    # With do_not_compile set, the patched __call__ runs plain forward() (skipping nn.Module hooks on those modules; none are registered
    # here, count printed). Native-backend models (Qwen, Gemma): no-op.
    n_patched = 0
    for m in trainer.model.modules():
        if getattr(type(m).__call__, "__module__", "") == "vllm.compilation.decorators" and not hasattr(m, "do_not_compile"):
            m.do_not_compile = True; n_patched += 1
            nh = len(m._forward_hooks) + len(m._forward_pre_hooks)
            if nh: print(f"WARNING: {type(m).__name__} has {nh} forward hook(s) that the vLLM-patched __call__ will skip", flush=True)
    if n_patched:
        print(f"vLLM Transformers backend: do_not_compile set on {n_patched} trainer module(s)", flush=True)

    trainer.add_callback(JsonLogCallback(os.path.join(out, "train_log.jsonl")))
    trainer.add_callback(DevEvalCallback(trainer, dev, cfg.get("dev_every", 50),
                                         os.path.join(out, "dev_log.jsonl"), cfg.get("max_completion_length", 1024),
                                         prompt_ids=cfg.get("dev_prompt_ids", False)))
    torch.cuda.synchronize()
    print(f"GPU mem after trainer+vLLM init: {torch.cuda.memory_allocated()/2**30:.2f} GB allocated, {torch.cuda.max_memory_allocated()/2**30:.2f} GB peak", flush=True)
    ntrain = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"trainable params: {ntrain/1e6:.3f}M", flush=True)

    resume = None
    if a.resume:
        cks = sorted(glob.glob(os.path.join(out, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
        resume = cks[-1] if cks else None
        print("resume from", resume, flush=True)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(os.path.join(out, "final"))
    if arm in ("scales", "scales_channel", "norms", "scales_attn"):
        from quant.quant_linear import export_scales_to_gptq
        export_scales_to_gptq(trainer.model, cfg["gptq_dir"], os.path.join(out, "final_gptq"))
    json.dump(dict(done=True, max_mem_gb=torch.cuda.max_memory_allocated() / 2**30),
              open(os.path.join(out, "done.json"), "w"))


if __name__ == "__main__":
    main()
