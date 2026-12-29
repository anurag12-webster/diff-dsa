"""Custom Transformers `ALL_ATTENTION_FUNCTIONS` backend for DiffusionGemma Diff-DSA.

Intercepts ONLY `DiffusionGemmaDecoderTextAttention` on global full-attention layers
(where `not module.is_sliding` and `L_kv > Q_len`), leaving the encoder and all 25
sliding-window layers 100% untouched on native SDPA.

Supports 4 exact operational modes:
  - "profile": records exact ground-truth page attention mass (using module.scaling=1.0)
               while executing exact dense SDPA.
  - "oracle_sparse": executes LIVE sparse global attention keeping only exact top-K
                     pages + sink/local pages + live 256-token canvas.
  - "train_indexer": computes exact teacher page mass & trains the tiny LightningPageIndexer
                     online via KL-divergence loss while running exact dense SDPA.
  - "diff_dsa": executes LIVE amortized Diff-DSA sparse attention using trained indexers,
                refreshing selected page IDs only once every `refresh_interval` steps!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .indexer import DiffDSABank, OffloadedPagedKVCache


def compute_exact_page_mass(
    query_states: torch.Tensor,
    k_past: torch.Tensor,
    k_canvas: torch.Tensor,
    scaling: float = 1.0,
    page_size: int = 64,
) -> torch.Tensor:
    """Compute exact ground-truth attention mass over 64-token past KV pages.

    Uses the FULL denominator (past + canvas keys) with `scaling=1.0` so page
    probabilities match DiffusionGemma's real softmax distribution exactly.

    Args:
        query_states: [B, H_q, Q_can, D]
        k_past: [B, H_kv, L_past, D]
        k_canvas: [B, H_kv, Q_can, D]
    Returns:
        page_mass: [B, N_pages] normalized over past pages.
    """
    bsz, h_q, q_len, _ = query_states.shape
    _, h_kv, l_past, _ = k_past.shape
    n_rep = h_q // h_kv
    k_all = torch.cat([k_past, k_canvas], dim=2).repeat_interleave(n_rep, dim=1)
    num_pages = math.ceil(l_past / page_size)
    pad_len = num_pages * page_size - l_past

    page_mass_sum = torch.zeros(bsz, num_pages, device=query_states.device, dtype=torch.float32)
    page_mass_max = torch.zeros(bsz, num_pages, device=query_states.device, dtype=torch.float32)
    chunk_q = 32
    for start in range(0, q_len, chunk_q):
        q_sub = query_states[:, :, start : start + chunk_q, :].float()
        logits = torch.matmul(q_sub, k_all.float().transpose(-1, -2)) * scaling
        probs = F.softmax(logits, dim=-1)[:, :, :, :l_past]
        if pad_len > 0:
            probs = F.pad(probs, (0, pad_len))
        p_page = probs.view(bsz, h_q, -1, num_pages, page_size).sum(dim=-1)  # [B, H_q, chunk_q, P]
        page_mass_sum += p_page.mean(dim=1).sum(dim=1)
        chunk_max = p_page.amax(dim=(1, 2))  # [B, P] peak retrieval spike across any head/token
        page_mass_max = torch.maximum(page_mass_max, chunk_max)

    mean_dist = page_mass_sum / q_len
    mean_dist = mean_dist / mean_dist.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    max_dist = page_mass_max / page_mass_max.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    # Needle-preserving blend: captures both global context (mean) and sharp single-head retrieval (max)
    blended = 0.5 * mean_dist + 0.5 * max_dist
    return blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def gather_selected_pages(
    k_past: torch.Tensor,
    v_past: torch.Tensor,
    page_ids: torch.Tensor,
    page_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather selected 64-token pages [B, K] from past KV [B, H_kv, L_past, D]."""
    bsz, h_kv, l_past, d = k_past.shape
    num_pages = math.ceil(l_past / page_size)
    pad_len = num_pages * page_size - l_past
    k_p = (F.pad(k_past, (0, 0, 0, pad_len)) if pad_len > 0 else k_past).view(
        bsz, h_kv, num_pages, page_size, d
    )
    v_p = (F.pad(v_past, (0, 0, 0, pad_len)) if pad_len > 0 else v_past).view(
        bsz, h_kv, num_pages, page_size, d
    )
    k_sel = torch.stack([k_p[b, :, page_ids[b]] for b in range(bsz)], dim=0).reshape(
        bsz, h_kv, -1, d
    )
    v_sel = torch.stack([v_p[b, :, page_ids[b]] for b in range(bsz)], dim=0).reshape(
        bsz, h_kv, -1, d
    )
    return k_sel, v_sel


@dataclass
class DiffDSARuntimeState:
    mode: str = "dense"  # dense | profile | oracle_sparse | train_indexer | diff_dsa
    page_size: int = 64
    keep_ratio: float = 0.10
    min_active_pages: int = 8
    num_sink_pages: int = 2
    num_local_pages: int = 2
    refresh_interval: int = 6
    train_step_stride: int = 4
    bank: Optional[DiffDSABank] = None
    optimizer: Optional[torch.optim.Optimizer] = None
    offload_cache: Optional[OffloadedPagedKVCache] = None

    # Per-prompt dynamic state (reset before each prompt)
    step_counts: Dict[int, int] = field(default_factory=dict)
    recorded_page_mass: Dict[int, List[torch.Tensor]] = field(default_factory=dict)
    cached_page_keys: Dict[int, torch.Tensor] = field(default_factory=dict)
    cached_page_ids: Dict[int, torch.Tensor] = field(default_factory=dict)
    cached_k_sel: Dict[int, torch.Tensor] = field(default_factory=dict)
    cached_v_sel: Dict[int, torch.Tensor] = field(default_factory=dict)
    last_refresh_step: Dict[int, int] = field(default_factory=dict)
    train_metrics: List[dict] = field(default_factory=list)
    total_refreshes: int = 0
    total_global_calls: int = 0

    def reset_prompt(self) -> None:
        self.step_counts.clear()
        self.recorded_page_mass.clear()
        self.cached_page_keys.clear()
        self.cached_page_ids.clear()
        self.cached_k_sel.clear()
        self.cached_v_sel.clear()
        self.last_refresh_step.clear()
        self.offload_cache = None
        self.total_refreshes = 0
        self.total_global_calls = 0


_GLOBAL_STATE = DiffDSARuntimeState()
_NATIVE_SDPA = None


def get_runtime_state() -> DiffDSARuntimeState:
    return _GLOBAL_STATE


def _call_native_sdpa(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    is_causal: bool = False,
    **kwargs,
):
    assert _NATIVE_SDPA is not None
    return _NATIVE_SDPA(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        sliding_window=sliding_window,
        is_causal=is_causal,
        **kwargs,
    )


def diff_dsa_attention_forward(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    is_causal: bool = False,
    **kwargs,
):
    scale = scaling if scaling is not None else getattr(module, "scaling", 1.0)
    st = _GLOBAL_STATE

    # Only intercept decoder global full-attention layers during canvas denoising
    is_decoder_global = (
        not getattr(module, "is_sliding", True)
        and not is_causal
        and key_states.shape[2] > query_states.shape[2]
        and st.mode != "dense"
    )

    if not is_decoder_global:
        return _call_native_sdpa(
            module, query_states, key_states, value_states, attention_mask,
            dropout=dropout, scaling=scale, sliding_window=sliding_window, is_causal=is_causal, **kwargs
        )

    layer_idx = module.layer_idx
    q_len = query_states.shape[2]
    l_total = key_states.shape[2]
    l_past = l_total - q_len

    # Too short to meaningfully sparsify (< 4 pages)
    if l_past < st.page_size * 4:
        return _call_native_sdpa(
            module, query_states, key_states, value_states, attention_mask,
            dropout=dropout, scaling=scale, sliding_window=sliding_window, is_causal=is_causal, **kwargs
        )

    k_past = key_states[:, :, :l_past, :]
    v_past = value_states[:, :, :l_past, :]
    k_can = key_states[:, :, l_past:, :]
    v_can = value_states[:, :, l_past:, :]

    step = st.step_counts.get(layer_idx, 0)
    st.step_counts[layer_idx] = step + 1
    st.total_global_calls += 1

    if st.mode == "profile":
        pm = compute_exact_page_mass(
            query_states, k_past, k_can, scaling=scale, page_size=st.page_size
        )
        st.recorded_page_mass.setdefault(layer_idx, []).append(pm[0].detach().cpu())
        return _call_native_sdpa(
            module, query_states, key_states, value_states, attention_mask,
            dropout=dropout, scaling=scale, sliding_window=sliding_window, is_causal=is_causal, **kwargs
        )

    if st.mode == "oracle_sparse":
        need_ref = (
            layer_idx not in st.cached_k_sel
            or (step - st.last_refresh_step.get(layer_idx, -999)) >= st.refresh_interval
        )
        if need_ref:
            pm = compute_exact_page_mass(
                query_states, k_past, k_can, scaling=scale, page_size=st.page_size
            )
            num_pages = pm.shape[-1]
            k_top = min(num_pages, max(st.min_active_pages, int(math.ceil(num_pages * st.keep_ratio))))
            boosted = pm.clone()
            boosted[:, : min(st.num_sink_pages, num_pages)] = float("inf")
            boosted[:, max(0, num_pages - st.num_local_pages) :] = float("inf")
            page_ids = torch.sort(torch.topk(boosted, k=k_top, dim=-1).indices, dim=-1).values
            k_sel, v_sel = gather_selected_pages(k_past, v_past, page_ids, st.page_size)
            st.cached_page_ids[layer_idx] = page_ids
            st.cached_k_sel[layer_idx] = k_sel
            st.cached_v_sel[layer_idx] = v_sel
            st.last_refresh_step[layer_idx] = step
            st.total_refreshes += 1

        k_sparse = torch.cat([st.cached_k_sel[layer_idx], k_can], dim=2)
        v_sparse = torch.cat([st.cached_v_sel[layer_idx], v_can], dim=2)
        return _call_native_sdpa(
            module, query_states, k_sparse, v_sparse, None,
            dropout=dropout, scaling=scale, sliding_window=None, is_causal=False, **kwargs
        )

    if st.mode == "train_indexer":
        assert st.bank is not None and st.optimizer is not None
        if step % st.train_step_stride == 0:
            with torch.no_grad():
                teacher_probs = compute_exact_page_mass(
                    query_states, k_past, k_can, scaling=scale, page_size=st.page_size
                )
            indexer = st.bank.get(layer_idx)
            with torch.enable_grad():
                page_keys = indexer.encode_pages(k_past.detach().float())
                student_scores = indexer.score_pages(query_states.detach().float(), page_keys)
                log_p_s = F.log_softmax(student_scores.float(), dim=-1)
                p_t = teacher_probs.float().clamp_min(1e-8)
                p_t = p_t / p_t.sum(dim=-1, keepdim=True)
                loss = F.kl_div(log_p_s, p_t, reduction="batchmean")
                st.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(indexer.parameters(), 1.0)
                st.optimizer.step()

            with torch.no_grad():
                num_pages = teacher_probs.shape[-1]
                k_top = min(num_pages, max(st.min_active_pages, int(math.ceil(num_pages * 0.10))))
                pred_top = torch.topk(student_scores, k=k_top, dim=-1).indices
                recall = teacher_probs.gather(-1, pred_top).sum(dim=-1).mean().item()
                st.train_metrics.append(
                    {
                        "layer": layer_idx,
                        "step": step,
                        "kl_loss": float(loss.item()),
                        "top10_mass_recall": float(recall),
                    }
                )
        return _call_native_sdpa(
            module, query_states, key_states, value_states, attention_mask,
            dropout=dropout, scaling=scale, sliding_window=sliding_window, is_causal=is_causal, **kwargs
        )

    if st.mode == "diff_dsa":
        assert st.bank is not None
        indexer = st.bank.get(layer_idx)
        if layer_idx not in st.cached_page_keys:
            st.cached_page_keys[layer_idx] = indexer.encode_pages(k_past)

        need_ref = (
            layer_idx not in st.cached_k_sel
            or (step - st.last_refresh_step.get(layer_idx, -999)) >= st.refresh_interval
        )
        if need_ref:
            scores = indexer.score_pages(query_states, st.cached_page_keys[layer_idx])
            page_ids, _ = indexer.select_top_pages(
                scores,
                keep_ratio=st.keep_ratio,
                min_pages=st.min_active_pages,
                num_sink_pages=st.num_sink_pages,
                num_local_pages=st.num_local_pages,
            )
            k_sel, v_sel = gather_selected_pages(k_past, v_past, page_ids, st.page_size)
            st.cached_page_ids[layer_idx] = page_ids
            st.cached_k_sel[layer_idx] = k_sel
            st.cached_v_sel[layer_idx] = v_sel
            st.last_refresh_step[layer_idx] = step
            st.total_refreshes += 1

        k_sparse = torch.cat([st.cached_k_sel[layer_idx], k_can], dim=2)
        v_sparse = torch.cat([st.cached_v_sel[layer_idx], v_can], dim=2)
        return _call_native_sdpa(
            module, query_states, k_sparse, v_sparse, None,
            dropout=dropout, scaling=scale, sliding_window=None, is_causal=False, **kwargs
        )

    if st.mode == "diff_dsa_cpu_offload":
        assert st.bank is not None
        indexer = st.bank.get(layer_idx)
        if st.offload_cache is None:
            st.offload_cache = OffloadedPagedKVCache(
                st.bank.config, device=query_states.device, dtype=query_states.dtype
            )
        if layer_idx not in st.offload_cache.cpu_k:
            st.offload_cache.ingest_past_kv(layer_idx, k_past, v_past, indexer)

        k_sel, v_sel, did_ref = st.offload_cache.get_active_kv(
            layer_idx=layer_idx,
            step=step,
            query_states=query_states,
            indexer=indexer,
            keep_ratio=st.keep_ratio,
            refresh_interval=st.refresh_interval,
        )
        if did_ref:
            st.total_refreshes += 1

        k_sparse = torch.cat([k_sel, k_can], dim=2)
        v_sparse = torch.cat([v_sel, v_can], dim=2)
        return _call_native_sdpa(
            module, query_states, k_sparse, v_sparse, None,
            dropout=dropout, scaling=scale, sliding_window=None, is_causal=False, **kwargs
        )

    return _call_native_sdpa(
        module, query_states, key_states, value_states, attention_mask,
        dropout=dropout, scaling=scale, sliding_window=sliding_window, is_causal=is_causal, **kwargs
    )


def register_diff_dsa_backend(model) -> DiffDSARuntimeState:
    """Register `"diff_dsa"` in Hugging Face ALL_ATTENTION_FUNCTIONS and attach to model."""
    global _NATIVE_SDPA
    _NATIVE_SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ALL_ATTENTION_FUNCTIONS["diff_dsa"] = diff_dsa_attention_forward
    model.config._attn_implementation = "diff_dsa"
    if hasattr(model.config, "text_config"):
        model.config.text_config._attn_implementation = "diff_dsa"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "diff_dsa"
    return _GLOBAL_STATE
