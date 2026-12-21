"""Repack an asymmetric GPTQ checkpoint into the AWQ (GEMM) layout with unchanged values.
vLLM 0.29 serves GPTQ files only when symmetric (auto_gptq.py TYPE_MAP); its 4-bit format with integer zero-points is AWQ. Both store
W = (Q - z) * s per group of 128 inputs with the same int4 codes, fp16 scales and integer zero-points; only the packing differs
(GPTQ v1 packs 8 inputs per int32 and stores z - 1; AWQ packs 8 outputs per int32 in the order 0,2,4,6,1,3,5,7 and stores z).
The output is checked by unpacking it and comparing codes, zero-points and scales exactly with the GPTQ source.
Usage: python quant/gptq_to_awq.py --gptq_dir DIR --out DIR
"""
import argparse, glob, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from safetensors.torch import load_file, save_file
from quant.quant_linear import load_gptq_tensors

AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def awq_pack(u: torch.Tensor) -> torch.Tensor:
    """[rows, cols] ints in [0, 16) -> [rows, cols // 8] int32, 8 consecutive columns per word in AWQ order."""
    v = u.to(torch.int64).view(u.shape[0], -1, 8)[:, :, AWQ_ORDER]
    packed = (v << (torch.arange(8) * 4)).sum(-1)
    return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)


def awq_unpack(p: torch.Tensor) -> torch.Tensor:
    u = (p.to(torch.int64).unsqueeze(-1) >> (torch.arange(8) * 4)) & 0xF
    return u[:, :, torch.argsort(torch.tensor(AWQ_ORDER))].reshape(p.shape[0], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gptq_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    layers, meta = load_gptq_tensors(a.gptq_dir)
    assert meta["sym"] is False, "only asymmetric GPTQ checkpoints need this (vLLM serves symmetric GPTQ directly)"
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.gptq_dir):
        src = os.path.join(a.gptq_dir, f)
        if os.path.isfile(src) and not f.endswith(".safetensors") and f not in ("quantize_config.json", "config.json"):
            shutil.copy(src, a.out)
    cfg = json.load(open(os.path.join(a.gptq_dir, "config.json")))
    cfg["quantization_config"] = dict(quant_method="awq", bits=4, group_size=meta["group_size"], zero_point=True, version="gemm",
                                      modules_to_not_convert=None)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    n = 0
    for f in sorted(glob.glob(os.path.join(a.gptq_dir, "*.safetensors"))):
        sd = load_file(f); new = {}
        for k, v in sd.items():
            base = k.rsplit(".", 1)[0]
            if base in layers and k.endswith((".qweight", ".qzeros", ".g_idx")):
                if k.endswith(".qweight"):
                    t = layers[base]
                    new[base + ".qweight"] = awq_pack(t["codes"].t().contiguous())            # [in, out // 8]
                    new[base + ".qzeros"] = awq_pack(t["zeros"].t().contiguous().round())     # [ng, out // 8]
                    n += 1
                continue
            new[k] = v                                                                         # scales [ng, out] fp16, biases, rest
        save_file(new, os.path.join(a.out, os.path.basename(f)), metadata={"format": "pt"})
    back = {}
    for f in sorted(glob.glob(os.path.join(a.out, "*.safetensors"))):
        back.update(load_file(f))
    for base, t in layers.items():
        assert torch.equal(awq_unpack(back[base + ".qweight"]).t().to(torch.int8), t["codes"]), base
        assert torch.equal(awq_unpack(back[base + ".qzeros"]).t().float(), t["zeros"]), base
        assert torch.equal(back[base + ".scales"].t().float(), t["scales"]), base
    json.dump(dict(source=a.gptq_dir, n_linear=n, layout="awq gemm", checked="codes, zero-points, scales equal"),
              open(os.path.join(a.out, "awq_repack.json"), "w"), indent=1)
    print(f"repacked {n} linears {a.gptq_dir} -> {a.out} (verified)")


if __name__ == "__main__":
    main()
