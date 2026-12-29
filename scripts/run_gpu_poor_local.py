"""One-Command Local Runner for DiffusionGemma-26B-A4B-it + Diff-DSA + JumpCast.

Features:
  1. Loads google/diffusiongemma-26B-A4B-it with 100% frozen weights.
  2. Attaches our tiny 6.25 MB Diff-DSA Lightning Indexer adapter to the 5 global D=512 layers.
  3. Offloads 90% of global D=512 KV pages to pinned CPU RAM (`diff_dsa_cpu_offload`),
     keeping only the tiny 2.5 MB index + top-10% active pages in GPU VRAM (9.9x less KV VRAM).
  4. Optionally enables training-free JumpCast (`--jumpcast`) to cut 128-expert MoE FLOPs &
     bandwidth by 36%-55% while preserving Shared-MLP + Attention live on every step.

Note on `--load-4bit` (bitsandbytes NF4):
  DiffusionGemma stores its 128 routed MoE experts (~22B params) as fused 3D `nn.Parameter`
  tensors rather than `nn.Linear`, so Hugging Face `bitsandbytes` currently only quantizes
  the ~2B dense `nn.Linear` layers (~48.7 GB peak VRAM on BF16+NF4). For true 16-24 GB total
  VRAM on consumer GPUs, pair Diff-DSA + JumpCast with pre-quantized 4-bit weights
  (GGUF Q4 via llama.cpp#24423, Unsloth Q4, or NVIDIA NVFP4 ~14-16 GB).

Example:
  python scripts/run_gpu_poor_local.py \
      --adapter-dir checkpoints/diff_dsa_gemma26b_v1 \
      --cpu-offload-kv --jumpcast \
      --prompt "Summarize the architecture of Diff-DSA in 3 bullets."
"""

from __future__ import annotations

import argparse
import time
import types
from typing import Dict

import torch
from diffusers import BlockRefinementScheduler, DiffusionGemmaPipeline
from transformers import AutoProcessor, BitsAndBytesConfig, DiffusionGemmaForBlockDiffusion

from diff_dsa import DiffDSABank, register_diff_dsa_backend


def enable_jumpcast_1to1(model, anchor_interval: int = 2, taylor_gamma: float = 0.20):
    """Enable training-free JumpCast (1:1 or 1:2) exploiting parallel Shared-MLP + MoE."""
    decoder = model.model.decoder
    layer_state: Dict[int, dict] = {i: {} for i in range(len(decoder.layers))}

    def reset():
        for st in layer_state.values():
            st.clear()

    for l_idx, layer in enumerate(decoder.layers):
        def make_fwd(idx: int):
            def fwd(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs):
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                hidden_states, _ = self.self_attn(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )
                hidden_states = residual + self.post_attention_layernorm(hidden_states)

                residual = hidden_states
                h1 = self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(residual)))

                st = layer_state[idx]
                step = st.get("step", 0)
                st["step"] = step + 1

                if step >= 2 and "prev_moe" in st and (step % anchor_interval != 0):
                    h2 = st["prev_moe"] + (taylor_gamma * st["vel_moe"] if "vel_moe" in st else 0.0)
                else:
                    h_flat = residual.reshape(-1, residual.shape[-1])
                    h_exp = self.pre_feedforward_layernorm_2(h_flat)
                    _, w, topk = self.router(h_flat)
                    h2 = self.post_feedforward_layernorm_2(self.experts(h_exp, topk, w).reshape(residual.shape))
                    if "prev_moe" in st:
                        st["vel_moe"] = h2 - st["prev_moe"]
                    st["prev_moe"] = h2

                out = self.post_feedforward_layernorm(h1 + h2)
                return (residual + out) * self.layer_scalar

            return fwd

        layer.forward = types.MethodType(make_fwd(l_idx), layer)

    return reset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="google/diffusiongemma-26B-A4B-it")
    parser.add_argument("--adapter-dir", default="checkpoints/diff_dsa_gemma26b_v1")
    parser.add_argument(
        "--load-4bit",
        action="store_true",
        help="Quantize dense nn.Linear layers via bitsandbytes NF4 (note: fused 3D MoE experts stay BF16, ~48.7 GB VRAM; use pre-quantized GGUF/NVFP4 weights for 16-24 GB GPUs)",
    )
    parser.add_argument("--cpu-offload-kv", action="store_true", help="Offload 90% of global D=512 KV pages to CPU RAM")
    parser.add_argument("--jumpcast", action="store_true", help="Enable training-free JumpCast MoE forecasting")
    parser.add_argument("--keep-ratio", type=float, default=0.10)
    parser.add_argument("--refresh-interval", type=int, default=6)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()

    load_kwargs = {"device_map": "auto"}
    if args.load_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kwargs["dtype"] = torch.bfloat16

    print(f"Loading {args.model_id} (4bit={args.load_4bit}) ...")
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(args.model_id, **load_kwargs)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_id)

    device = next(model.parameters()).device
    bank = DiffDSABank.from_pretrained(args.adapter_dir, device=str(device)).to(dtype=torch.bfloat16)
    bank.eval()

    state = register_diff_dsa_backend(model)
    state.bank = bank
    state.keep_ratio = args.keep_ratio
    state.refresh_interval = args.refresh_interval
    state.mode = "diff_dsa_cpu_offload" if args.cpu_offload_kv else "diff_dsa"

    reset_jc = enable_jumpcast_1to1(model) if args.jumpcast else (lambda: None)

    pipe = DiffusionGemmaPipeline(model=model, scheduler=BlockRefinementScheduler(), processor=processor)
    state.reset_prompt()
    reset_jc()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = pipe(
            messages=[{"role": "user", "content": args.prompt}],
            gen_length=256,
            num_inference_steps=args.steps,
            cache_implementation="dynamic",
        )
    elapsed = time.perf_counter() - t0
    print(f"\n--- Output ({elapsed:.2f}s) ---\n{out.texts[0]}\n")
    if torch.cuda.is_available():
        print(f"Peak GPU VRAM allocated: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB")
    if state.offload_cache is not None:
        print("Diff-DSA KV Offload Report:", state.offload_cache.memory_report_mb())


if __name__ == "__main__":
    main()
