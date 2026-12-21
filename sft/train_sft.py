"""SFT counterpart of rl/train_grpo.py: same model surgery (QuantLinear), same trainable-set arms (lora / scales / norms),
TRL SFTTrainer on rejection-sampled data, completion-only loss. Matched-token budget via --steps and batch settings.
Usage: python sft/train_sft.py --config configs/sft_scales_s0.yaml [--resume]
"""
import argparse, json, os, sys, glob, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer
from quant.quant_linear import quantize_model_inplace, set_trainable, export_scales_to_gptq, iter_vllm_weights, QuantLinear


class JsonLogCallback(TrainerCallback):
    def __init__(self, path): self.path, self.t0 = path, time.time()
    def on_log(self, args, state, control, logs=None, **kw):
        with open(self.path, "a") as f:
            f.write(json.dumps(dict(step=state.global_step, wall=time.time() - self.t0, **(logs or {}))) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); out = cfg["output_dir"]; os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1); torch.manual_seed(cfg.get("seed", 0))
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16, device_map="cuda")
    arm = cfg["arm"]
    if arm != "bf16_lora":
        quantize_model_inplace(model, cfg["gptq_dir"])
    peft_config = None
    if arm in ("lora", "bf16_lora"):
        from peft import LoraConfig
        set_trainable(model, "frozen")
        peft_config = LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32), lora_dropout=0.0, bias="none",
                                 task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    else:
        print(f"arm={arm}: {set_trainable(model, arm)/1e6:.3f}M trainable params", flush=True)
    rows = [json.loads(l) for l in open(cfg["train_data"])]
    ds = Dataset.from_list([dict(prompt=r["prompt"], completion=r["completion"]) for r in rows])
    args = SFTConfig(output_dir=out, seed=cfg.get("seed", 0), max_steps=cfg["steps"], learning_rate=float(cfg["lr"]),
                     lr_scheduler_type="constant_with_warmup", warmup_steps=cfg.get("warmup_steps", 10), adam_beta2=0.99, weight_decay=0.0,
                     per_device_train_batch_size=cfg.get("micro_batch", 4), gradient_accumulation_steps=cfg.get("grad_accum", 16),
                     max_length=cfg.get("max_length", 1536), completion_only_loss=True, bf16=True, gradient_checkpointing=True,
                     logging_steps=1, save_steps=cfg.get("save_steps", 10), save_total_limit=3, save_strategy="steps",
                     report_to="none", run_name=os.path.basename(out), dataloader_num_workers=0)
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    trainer.add_callback(JsonLogCallback(os.path.join(out, "train_log.jsonl")))
    print(f"trainable params: {sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)/1e6:.3f}M", flush=True)
    resume = None
    if a.resume:
        cks = sorted(glob.glob(os.path.join(out, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1])); resume = cks[-1] if cks else None
        print("resume from", resume, flush=True)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(os.path.join(out, "final"))
    if arm in ("scales", "norms", "scales_attn"):
        export_scales_to_gptq(trainer.model, cfg["gptq_dir"], os.path.join(out, "final_gptq"))
    json.dump(dict(done=True), open(os.path.join(out, "done.json"), "w"))


if __name__ == "__main__":
    main()
