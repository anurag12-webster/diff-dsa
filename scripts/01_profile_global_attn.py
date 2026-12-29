"""Step 1 Ground-Truth Diagnostic on google/diffusiongemma-26B-A4B-it.

Uses our exact post-RoPE `ALL_ATTENTION_FUNCTIONS["diff_dsa"]` backend (`scaling=1.0`) to:
  1. Measure EXACT global attention mass sitting in Top-5%, Top-10%, Top-20% of 64-token pages
     across all 5 global D=512 layers [5, 11, 17, 23, 29].
  2. Measure EXACT cross-step page stability across the 48 denoising steps (lags K = 1, 4, 6, 8, 12).
  3. Run a LIVE end-to-end Oracle 90%-Sparse Needle-in-a-Haystack test (amortized K=6) vs Dense!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from diffusers import BlockRefinementScheduler, DiffusionGemmaPipeline
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from diff_dsa import register_diff_dsa_backend


def build_long_needle_prompt(target_tokens: int, tokenizer) -> tuple[str, str]:
    import random
    rng = random.Random(42)
    needle_code = "ALPHA-7492-SIGMA"
    needle_sentence = (
        f"\nLog Entry #9999: The primary calibration key for subsystem Omega-9 "
        f"is {needle_code}. Always report this exact key when queried.\n"
    )
    domains = [
        "orbital telemetry", "cryogenic cooling", "subsea fiber routing",
        "photovoltaic grid balancing", "autonomous lidar calibration",
        "bioinformatics sequence alignment", "high-frequency radar filtering",
        "geothermal turbine diagnostics",
    ]
    lines = []
    i = 1
    while len(tokenizer.encode("\n".join(lines), add_special_tokens=False)) < target_tokens:
        dom = domains[i % len(domains)]
        lines.append(
            f"Log Entry #{i:04d} [{dom}]: Station {rng.randint(10, 99)} recorded nominal throughput "
            f"of {rng.uniform(12.0, 98.5):.2f} units at thermal delta {rng.uniform(0.1, 4.9):.2f}K "
            f"under sector protocol rev-{rng.randint(100, 999)}."
        )
        i += 1
    mid = len(lines) // 2
    lines.insert(mid, needle_sentence)
    question = (
        "\n\nQuestion: Based strictly on the logs above, what is the exact primary calibration key "
        "for subsystem Omega-9? Reply with ONLY the exact key string, nothing else."
    )
    return "\n".join(lines) + question, needle_code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="google/diffusiongemma-26B-A4B-it")
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--keep-ratio", type=float, default=0.10)
    parser.add_argument("--refresh-interval", type=int, default=6)
    parser.add_argument("--out", default="profile_report.json")
    args = parser.parse_args()

    print(f"[1/4] Loading {args.model_id} in BF16 on H200 ...")
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_id)
    tokenizer = getattr(processor, "tokenizer", processor)
    state = register_diff_dsa_backend(model)
    state.page_size = args.page_size
    state.keep_ratio = args.keep_ratio
    state.refresh_interval = args.refresh_interval

    prompt, needle = build_long_needle_prompt(args.context_tokens, tokenizer)
    actual_tokens = len(tokenizer.encode(prompt))
    print(f"[2/4] Built {actual_tokens}-token NIAH prompt (needle={needle})")

    scheduler = BlockRefinementScheduler()
    pipe = DiffusionGemmaPipeline(model=model, scheduler=scheduler, processor=processor)

    # Pass A: Exact Dense + Ground-Truth Page Attention Profiling
    messages = [{"role": "user", "content": prompt}]
    state.reset_prompt()
    state.mode = "profile"
    print(f"[3/4] Pass A: Exact Dense + Ground-Truth Global Attention Profiling ({args.steps} steps) ...")
    with torch.no_grad():
        dense_res = pipe(
            messages=messages,
            gen_length=args.gen_length,
            num_inference_steps=args.steps,
            cache_implementation="dynamic",
        )
    dense_text = dense_res.texts[0]
    dense_hit = needle in dense_text
    print(f"Dense NIAH hit={dense_hit} | preview: {dense_text[:200]!r}")

    report = {
        "model_id": args.model_id,
        "prompt_tokens": actual_tokens,
        "page_size": args.page_size,
        "dense_needle_hit": dense_hit,
        "dense_preview": dense_text[:300],
        "global_layers": {},
    }

    for l_idx, steps_list in sorted(state.recorded_page_mass.items()):
        stacked = torch.stack(steps_list, dim=0)  # [S, N_pages]
        num_steps, num_pages = stacked.shape
        l_stats = {"recorded_steps": num_steps, "num_pages": num_pages}
        for ratio in (0.05, 0.10, 0.20):
            k = min(num_pages, max(4, int(math.ceil(num_pages * ratio))))
            topk_vals, topk_idx = torch.topk(stacked, k=k, dim=-1)
            l_stats[f"mass_in_top_{int(ratio * 100)}pct"] = round(float(topk_vals.sum(dim=-1).mean()), 4)
            if ratio == 0.10:
                for lag in (1, 4, 6, 8, 12):
                    if num_steps <= lag:
                        continue
                    jacc, rec = [], []
                    for s in range(num_steps - lag):
                        a, b = set(topk_idx[s].tolist()), set(topk_idx[s + lag].tolist())
                        jacc.append(len(a & b) / max(1, len(a | b)))
                        rec.append(stacked[s + lag, topk_idx[s]].sum().item())
                    l_stats[f"lag_{lag}_jaccard_top10"] = round(sum(jacc) / len(jacc), 4)
                    l_stats[f"lag_{lag}_reused_top10_mass"] = round(sum(rec) / len(rec), 4)
        report["global_layers"][str(l_idx)] = l_stats
        print(f"  Layer {l_idx}: {json.dumps(l_stats)}")

    # Pass B: Live Oracle 90%-Sparse Amortized (K=6) Generation!
    state.reset_prompt()
    state.mode = "oracle_sparse"
    print(
        f"[4/4] Pass B: Live Oracle {int((1 - args.keep_ratio) * 100)}%-Sparse Amortized "
        f"(refresh every {args.refresh_interval} steps) ..."
    )
    with torch.no_grad():
        sparse_res = pipe(
            messages=messages,
            gen_length=args.gen_length,
            num_inference_steps=args.steps,
            cache_implementation="dynamic",
        )
    sparse_text = sparse_res.texts[0]
    sparse_hit = needle in sparse_text
    report["oracle_sparse_needle_hit"] = sparse_hit
    report["oracle_sparse_preview"] = sparse_text[:300]
    report["oracle_sparse_refreshes"] = state.total_refreshes
    report["oracle_sparse_global_calls"] = state.total_global_calls
    print(
        f"Oracle 90%-Sparse (K={args.refresh_interval}) NIAH hit={sparse_hit} "
        f"(refreshes={state.total_refreshes}/{state.total_global_calls}) | preview: {sparse_text[:200]!r}"
    )

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Saved diagnostic report to {args.out}")


if __name__ == "__main__":
    main()
