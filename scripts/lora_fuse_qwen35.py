"""Make a Qwen3.5 LoRA GGUF loadable on a base GGUF whose shared-input projections are fused (F-028).

llama.cpp b12977's convert_hf_to_gguf fuses, in linear-attention layers, attn_qkv+attn_gate -> attn_qkv_gate and
ssm_beta+ssm_alpha -> ssm_beta_alpha (rows concatenated [first | second], conversion/qwen.py
_merge_shared_input), but convert_lora_to_gguf skips the merge for LoRA tensors, so the adapter names the unfused
halves and fails to load. The fused update is exact with a block LoRA:

    delta = [B1 A1 ; B2 A2] = blockdiag(B1, B2) @ [A1 ; A2]       (rank r1 + r2)

llama.cpp scales each tensor by alpha / rank with rank read from that tensor (lora_b ne[0]), so doubling the rank
halves the scale; B is multiplied by (r1 + r2) / r to keep the update identical. Everything else is copied as is.

  python3 scripts/lora_fuse_qwen35.py in.gguf out.gguf   (needs gguf-py: third_party/llama.cpp-b12977/gguf-py)
"""
from __future__ import annotations

import re
import sys

import numpy as np
import gguf

PAIRS = (("attn_qkv", "attn_gate", "attn_qkv_gate"), ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"))


def main(src: str, dst: str) -> None:
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), vt)
    alpha = float(r.fields["adapter.lora.alpha"].contents())
    t = {x.name: np.array(x.data) for x in r.tensors}
    done = set()
    out: list[tuple[str, np.ndarray]] = []
    fused = 0
    for name in [x.name for x in r.tensors]:
        if name in done:
            continue
        m = re.match(r"blk\.(\d+)\.(\w+)\.weight\.lora_([ab])$", name)
        pair = next((p for p in PAIRS if m and m.group(2) in p[:2]), None)
        if pair is None:
            out.append((name, t[name]))
            continue
        bid = m.group(1)
        k1, k2 = (f"blk.{bid}.{pair[0]}.weight", f"blk.{bid}.{pair[1]}.weight")
        a1, b1, a2, b2 = t[k1 + ".lora_a"], t[k1 + ".lora_b"], t[k2 + ".lora_a"], t[k2 + ".lora_b"]
        r1, r2 = a1.shape[0], a2.shape[0]
        assert b1.shape[1] == r1 and b2.shape[1] == r2 and a1.shape[1] == a2.shape[1], (name, a1.shape, b1.shape, a2.shape, b2.shape)
        assert r1 == r2, "unequal ranks: the per-tensor alpha/rank compensation below assumes r1 == r2"
        a = np.concatenate([a1, a2], axis=0)                                  # (r1+r2, in)
        b = np.zeros((b1.shape[0] + b2.shape[0], r1 + r2), dtype=np.float32)  # (out1+out2, r1+r2)
        b[: b1.shape[0], :r1] = b1
        b[b1.shape[0]:, r1:] = b2
        b *= (r1 + r2) / r1                                                    # keep alpha/rank scaling identical
        nm = f"blk.{bid}.{pair[2]}.weight"
        out += [(nm + ".lora_a", a.astype(np.float32)), (nm + ".lora_b", b)]
        done |= {k1 + ".lora_a", k1 + ".lora_b", k2 + ".lora_a", k2 + ".lora_b"}
        fused += 1
    for nm, arr in out:
        w.add_tensor(nm, np.ascontiguousarray(arr))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print({"fused_pairs": fused, "tensors_in": len(r.tensors), "tensors_out": len(out), "alpha": alpha})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
