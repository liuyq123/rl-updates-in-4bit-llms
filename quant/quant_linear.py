"""QuantLinear: frozen INT4 GPTQ codes, dequantized on the fly, with trainable log-scales.

    W = s * (Q - z),   s = s0 * exp(theta),   theta init 0.

Subclasses nn.Linear (without calling its __init__) so PEFT's LoRA dispatcher wraps it like a plain
Linear; `.weight` is a property returning the dequantized BF16 matrix.

Also provides:
  load_gptq_tensors(dir)      -> dict name -> (codes int8 [out,in], scales [out,ngroups], zeros [out,ngroups], bias)
  quantize_model_inplace(hf_model, gptq_dir)   replaces every quantized nn.Linear
  iter_vllm_weights(model)    yields (name, bf16 tensor) for vLLM load_weights, merging LoRA if present
QA-LoRA arm: LoRA on the group-average-pooled input (Xu et al. 2024). Its update is constant within each group of
group_size inputs, delta[o, g] = scaling * (B @ A)[o, g] / group_size, so it folds into the zero-points: z' = z - delta / s.
"""
import json, os, glob, math
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file


class _Dequant(torch.autograd.Function):
    """W = (codes - zero) * s, computed in bf16 with nothing but the resident int8 codes kept for backward.
    grad_s[o, g] = sum_{i in group g} grad_W[o, i] * (codes[o, i] - zero[o, g])."""

    @staticmethod
    def forward(ctx, codes, zero, s, group_size, dtype):
        out_f, ng = s.shape
        ctx.save_for_backward(codes, zero)
        ctx.group_size, ctx.s_dtype = group_size, s.dtype
        q = codes.to(dtype).view(out_f, ng, group_size)
        w = (q - zero.to(dtype)[:, :, None]) * s.to(dtype)[:, :, None]
        return w.view(out_f, ng * group_size)

    @staticmethod
    def backward(ctx, grad_w):
        codes, zero = ctx.saved_tensors
        out_f, ng = zero.shape
        gs = ctx.group_size
        q = codes.to(torch.float32).view(out_f, ng, gs) - zero[:, :, None]
        grad_s = (grad_w.to(torch.float32).view(out_f, ng, gs) * q).sum(-1)
        return None, None, grad_s.to(ctx.s_dtype), None, None


class QuantLinear(nn.Linear):
    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                 bias: torch.Tensor | None, group_size: int, dtype=torch.bfloat16):
        nn.Module.__init__(self)
        out_f, in_f = codes.shape
        self.in_features, self.out_features, self.group_size = in_f, out_f, group_size
        self.compute_dtype = dtype
        # persistent=False: checkpoints hold only theta (+bias); codes are rebuilt from the GPTQ dir.
        self.register_buffer("codes", codes.to(torch.int8), persistent=False)          # [out, in]
        self.register_buffer("s0", scales.to(torch.float32), persistent=False)         # [out, ng]
        self.register_buffer("zero", zeros.to(torch.float32), persistent=False)        # [out, ng]
        self.theta = nn.Parameter(torch.zeros_like(self.s0))                           # [out, ng]
        self.bias = nn.Parameter(bias.to(dtype)) if bias is not None else None

    @property
    def weight(self):  # for PEFT device/dtype probing and analysis code; not used in forward
        return self.dequant()

    def scales(self):
        return self.s0 * torch.exp(self.theta)

    def dequant(self):
        if self.theta.requires_grad and torch.is_grad_enabled():
            return _Dequant.apply(self.codes, self.zero, self.scales(), self.group_size, self.compute_dtype)
        with torch.no_grad():
            return _Dequant.apply(self.codes, self.zero, self.scales(), self.group_size, self.compute_dtype)

    def forward(self, x):
        y = F.linear(x, self.dequant(), self.bias)
        if getattr(self, "qa_A", None) is not None:
            xp = x.reshape(*x.shape[:-1], -1, self.group_size).mean(-1, dtype=torch.float32)   # [..., ng]
            y = y + (self.qa_scaling * F.linear(F.linear(xp, self.qa_A), self.qa_B)).to(y.dtype)
        return y

    def add_qalora(self, r: int, alpha: float):
        """Attach a QA-LoRA adapter: A [r, ng] (PEFT's LoRA init), B [out, r] (zeros), fp32. Returns its parameter count."""
        ng = self.in_features // self.group_size
        self.qa_A = nn.Parameter(torch.empty(r, ng, device=self.s0.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.qa_A, a=math.sqrt(5))
        self.qa_B = nn.Parameter(torch.zeros(self.out_features, r, device=self.s0.device, dtype=torch.float32))
        self.qa_scaling = alpha / r
        return self.qa_A.numel() + self.qa_B.numel()

    def qa_delta(self):
        """[out, ng]: the additive weight shift QA-LoRA applies to every weight of group g in row o."""
        return self.qa_scaling * (self.qa_B.float() @ self.qa_A.float()) / self.group_size

    def merged_weight(self):
        """Weight for vLLM: dequant() unchanged without QA-LoRA; with it, (Q - z) * s + delta in fp32, cast once to compute_dtype."""
        if getattr(self, "qa_A", None) is None:
            return self.dequant()
        with torch.no_grad():
            w = (self.codes.float().view(self.out_features, -1, self.group_size) - self.zero[:, :, None]) * self.scales()[:, :, None]
            return (w + self.qa_delta()[:, :, None]).view(self.out_features, self.in_features).to(self.compute_dtype)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, g={self.group_size}, theta_grad={self.theta.requires_grad}"


# ---------------------------------------------------------------- GPTQ checkpoint loading

def _unpack_int32_nibbles(t: torch.Tensor, bits: int = 4, dim: int = 0):
    """Unpack int32 tensor along `dim` into 32//bits values each (low nibble first)."""
    n = 32 // bits
    mask = (1 << bits) - 1
    shifts = torch.arange(0, 32, bits, device=t.device, dtype=torch.int32)
    if dim == 0:
        u = (t.unsqueeze(1) >> shifts.view(1, n, 1)) & mask          # [k, n, out]
        return u.reshape(t.shape[0] * n, t.shape[1])
    else:
        u = (t.unsqueeze(2) >> shifts.view(1, 1, n)) & mask          # [rows, k, n]
        return u.reshape(t.shape[0], t.shape[1] * n)


def load_gptq_tensors(gptq_dir: str):
    qcfg = json.load(open(os.path.join(gptq_dir, "quantize_config.json")))
    bits, gs = qcfg["bits"], qcfg["group_size"]
    fmt = qcfg.get("checkpoint_format", "gptq")
    assert bits == 4, bits
    sd = {}
    for f in sorted(glob.glob(os.path.join(gptq_dir, "*.safetensors"))):
        sd.update(load_file(f))
    layers = {}
    for k in list(sd):
        if k.endswith(".qweight"):
            base = k[: -len(".qweight")]
            qw, qz, sc = sd[k], sd[base + ".qzeros"], sd[base + ".scales"]
            g_idx = sd.get(base + ".g_idx")
            if g_idx is not None:
                expect = torch.arange(g_idx.numel()) // gs
                assert torch.equal(g_idx.cpu().to(torch.int64), expect), f"{base}: desc_act reorder not supported"
            q = _unpack_int32_nibbles(qw, bits, dim=0)          # [in, out]
            if fmt == "gptq":
                # v1 stores zero-1, and GPTQModel subtracts on the packed word (convert_gptq_v2_to_v1_format: qzeros -= 0x11111111),
                # so a zero-point of 0 borrows from the next nibble. Undo it on the word too. An earlier version added 1 per
                # nibble, which is the same unless a zero-point is 0 (then it read 16, and the neighbour one too low). No file used
                # before had one: symmetric files store 8 everywhere, and every asymmetric file passed the exact round-trip check of
                # quant/gptq_to_awq.py, which fails on a 16. First case: RL-then-GPTQ seed 5, asymmetric (quantizer check).
                w = (qz.to(torch.int64) + 0x11111111) & 0xFFFFFFFF
                qz = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)
            z = _unpack_int32_nibbles(qz, bits, dim=1)          # [ng, out]
            codes = q.t().contiguous().to(torch.int8)           # [out, in]
            scales = sc.t().contiguous().to(torch.float32)      # [out, ng]
            zeros = z.t().contiguous().to(torch.float32)        # [out, ng]
            layers[base] = dict(codes=codes, scales=scales, zeros=zeros, bias=sd.get(base + ".bias"))
    return layers, dict(bits=bits, group_size=gs, format=fmt, sym=qcfg.get("sym"))


def is_awq_file(d: str) -> bool:
    """True for a file QUANTIZED by AWQ (quant/quantize.py --awq), not for a GPTQ file merely repacked into the AWQ layout
    (quant/gptq_to_awq.py writes awq_repack.json and keeps the 16-bit model's other tensors)."""
    p = os.path.join(d, "quantize_meta.json")
    return os.path.exists(p) and json.load(open(p)).get("method") == "awq"


def file_plain_tensors(d: str):
    """Every tensor of a 4-bit file that is not part of a packed weight: normalization gains, embeddings, biases. {name: tensor}."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        out.update({k: v for k, v in load_file(f).items() if not k.endswith((".qweight", ".qzeros", ".scales", ".g_idx"))})
    return out


def quantize_model_inplace(model: nn.Module, gptq_dir: str, dtype=torch.bfloat16):
    """Replace nn.Linear modules named in the GPTQ checkpoint with QuantLinear. Returns list of names.
    AWQ files (is_awq_file): AWQ folds its channel scales into the preceding normalization gains and into biases, so the
    16-bit model's own values are wrong for such a file. The packed layout is read by quant.int4_io and every other tensor of the
    file is copied into the model. For GPTQ files nothing changes: they are read by load_gptq_tensors and keep the model's tensors."""
    awq = is_awq_file(gptq_dir)
    if awq:
        from quant.int4_io import load_int4_tensors
        layers, meta = load_int4_tensors(gptq_dir)
    else:
        layers, meta = load_gptq_tensors(gptq_dir)
    gs = meta["group_size"]
    named = dict(model.named_modules())
    replaced = []
    for name, t in layers.items():
        mod = named.get(name)
        assert isinstance(mod, nn.Linear), f"{name} not a Linear in the BF16 model ({type(mod)})"
        assert mod.weight.shape == tuple(t["codes"].shape), (name, mod.weight.shape, t["codes"].shape)
        bias = mod.bias.data if mod.bias is not None else None
        if awq:
            assert (bias is None) == (t.get("bias") is None), (name, "bias in the model and in the file differ in presence")
            if bias is not None:
                assert bias.shape == t["bias"].shape, name; bias = t["bias"].to(device=bias.device, dtype=bias.dtype)
        ql = QuantLinear(t["codes"], t["scales"], t["zeros"], bias, gs, dtype).to(mod.weight.device)
        parent_name, child = name.rsplit(".", 1)
        setattr(named[parent_name], child, ql)
        replaced.append(name)
    if awq:
        params = dict(model.named_parameters()); n_set = n_changed = 0; skipped = []
        with torch.no_grad():
            for k, v in file_plain_tensors(gptq_dir).items():
                if k.rsplit(".", 1)[0] in layers: continue                    # biases of the packed layers: set above
                if k not in params or params[k].shape != v.shape: skipped.append(k); continue
                new = v.to(device=params[k].device, dtype=params[k].dtype)
                n_changed += int(not torch.equal(new, params[k].data)); params[k].data.copy_(new); n_set += 1
        assert all(k == "lm_head.weight" for k in skipped), ("tensors of the AWQ file with no matching parameter", skipped[:5])
        meta = dict(meta, awq=True, plain_set=n_set, plain_changed=n_changed, plain_skipped=skipped)
    return replaced, meta


# ---------------------------------------------------------------- trainable-set selection

def set_trainable(model: nn.Module, arm: str, lora_r: int = 16, lora_alpha: float = 32):
    """arm: 'qalora' (QA-LoRA adapters on every QuantLinear, rank lora_r) | 'scales' | 'scales_channel' (one theta per output row, shared by all its groups: the per-channel granularity ablation;
    s = s0 * exp(theta[out, 1]) still exports as per-group GPTQ scales) | 'scales_attn' (q/k/v/o scales only, the ladder
    rung between norms and scales) | 'norms' | 'frozen' (LoRA params are handled by PEFT)."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in model.named_modules():
        if arm == "scales" and isinstance(mod, QuantLinear):
            mod.theta.requires_grad_(True); n += mod.theta.numel()
        if arm == "qalora" and isinstance(mod, QuantLinear):
            n += mod.add_qalora(lora_r, lora_alpha)
        if arm == "scales_channel" and isinstance(mod, QuantLinear):
            mod.theta = nn.Parameter(torch.zeros(mod.out_features, 1, device=mod.s0.device, dtype=mod.s0.dtype))
            n += mod.theta.numel()
        if arm == "scales_attn" and isinstance(mod, QuantLinear) and name.endswith(("q_proj", "k_proj", "v_proj", "o_proj")):
            mod.theta.requires_grad_(True); n += mod.theta.numel()
        if arm == "norms":
            if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                mod.weight.requires_grad_(True); n += mod.weight.numel()
            if isinstance(mod, QuantLinear) and mod.bias is not None:
                mod.bias.requires_grad_(True); n += mod.bias.numel()
    return n


# ---------------------------------------------------------------- vLLM weight export

def _unwrap(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def iter_vllm_weights(model: nn.Module):
    """Yield (hf_param_name, tensor) for every weight vLLM needs: dequantized (+LoRA-merged) BF16 for
    QuantLinear, raw parameters for everything else. Names are in plain HF form (no PEFT prefixes)."""
    hf = _unwrap(model)
    with torch.no_grad():
        for name, mod in hf.named_modules():
            base = getattr(mod, "base_layer", None)           # PEFT lora.Linear wrapper
            if isinstance(base, QuantLinear):
                w = base.dequant().float()
                for a in mod.active_adapters:
                    A, B = mod.lora_A[a].weight.float(), mod.lora_B[a].weight.float()
                    w = w + mod.scaling[a] * (B @ A)
                yield f"{name}.weight", w.to(base.compute_dtype)
                if base.bias is not None:
                    yield f"{name}.bias", base.bias.data
            elif isinstance(mod, QuantLinear) and not name.endswith(".base_layer"):
                yield f"{name}.weight", mod.merged_weight()
                if mod.bias is not None:
                    yield f"{name}.bias", mod.bias.data
        for name, p in hf.named_parameters():
            if ".theta" in name or "lora_" in name or ".base_layer." in name:
                continue
            if any(name.startswith(pfx) for pfx in ()):
                continue
            # skip QuantLinear biases already yielded
            parent = name.rsplit(".", 1)[0]
            m = dict(hf.named_modules()).get(parent)
            if isinstance(m, QuantLinear):
                continue
            yield name, p.data


def export_scales_to_gptq(model: nn.Module, gptq_dir: str, out_dir: str):
    """Write learned scales (and biases) back into a copy of the GPTQ checkpoint."""
    import shutil
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(gptq_dir):
        if not f.endswith(".safetensors"):
            shutil.copy(os.path.join(gptq_dir, f), out_dir)
    hf = _unwrap(model)
    mods = {n: m for n, m in hf.named_modules() if isinstance(m, QuantLinear)}
    # every non-QuantLinear parameter (RMSNorm gains, embeddings, ...) by its HF name, for the norm arm
    plain = {n: p for n, p in hf.named_parameters()
             if ".theta" not in n and "lora_" not in n and not any(n.startswith(q + ".") for q in mods)}
    n_scales = n_bias = n_plain = 0
    for f in sorted(glob.glob(os.path.join(gptq_dir, "*.safetensors"))):
        sd = load_file(f)
        for k in list(sd):
            if k.endswith(".scales"):
                base = k[: -len(".scales")]
                if base in mods:
                    sd[k] = mods[base].scales().t().contiguous().to(sd[k].dtype).cpu(); n_scales += 1
            elif k.endswith(".bias") and k[: -len(".bias")] in mods:
                base = k[: -len(".bias")]
                if mods[base].bias is not None:
                    sd[k] = mods[base].bias.data.to(sd[k].dtype).cpu(); n_bias += 1
            elif k in plain and tuple(plain[k].shape) == tuple(sd[k].shape):
                new = plain[k].data.to(sd[k].dtype).cpu()
                if not torch.equal(new, sd[k]):
                    sd[k] = new; n_plain += 1
        save_file(sd, os.path.join(out_dir, os.path.basename(f)), metadata={"format": "pt"})
    print(f"export: {n_scales} scale tensors, {n_bias} QuantLinear biases, {n_plain} changed plain params -> {out_dir}")
    return out_dir


# ---------------------------------------------------------------- code re-packing (survival experiment)

def _pack_int32_nibbles(u: torch.Tensor, bits: int = 4, dim: int = 0):
    """Inverse of _unpack_int32_nibbles. u: int tensor with values in [0, 2**bits)."""
    n = 32 // bits
    u = u.to(torch.int64)
    if dim == 0:
        k = u.shape[0] // n
        v = u.view(k, n, u.shape[1])
        shifts = (torch.arange(n, device=u.device) * bits).view(1, n, 1)
        packed = (v << shifts).sum(1)
    else:
        k = u.shape[1] // n
        v = u.view(u.shape[0], k, n)
        shifts = (torch.arange(n, device=u.device) * bits).view(1, 1, n)
        packed = (v << shifts).sum(2)
    # wrap to signed int32 bit pattern
    packed = torch.where(packed >= 2**31, packed - 2**32, packed)
    return packed.to(torch.int32)


def export_codes_to_gptq(new_codes: dict, gptq_dir: str, out_dir: str, new_scales: dict | None = None):
    """Write new INT4 codes (dict name -> int tensor [out, in]) and optionally new scales (name -> [out, ng])
    into a copy of the GPTQ checkpoint. Zero-points are kept."""
    import shutil
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(gptq_dir):
        if not f.endswith(".safetensors") and os.path.isfile(os.path.join(gptq_dir, f)):
            shutil.copy(os.path.join(gptq_dir, f), out_dir)
    for f in sorted(glob.glob(os.path.join(gptq_dir, "*.safetensors"))):
        sd = load_file(f)
        for k in list(sd):
            if k.endswith(".qweight"):
                base = k[: -len(".qweight")]
                if base in new_codes:
                    sd[k] = _pack_int32_nibbles(new_codes[base].t().contiguous().cpu(), 4, dim=0)
            elif k.endswith(".scales") and new_scales:
                base = k[: -len(".scales")]
                if base in new_scales:
                    sd[k] = new_scales[base].t().contiguous().to(sd[k].dtype).cpu()
        save_file(sd, os.path.join(out_dir, os.path.basename(f)), metadata={"format": "pt"})
    return out_dir
