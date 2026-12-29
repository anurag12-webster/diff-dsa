"""Diff-DSA: GQA-Native Amortized Lightning Page Indexers for Diffusion LLMs.

Operates strictly on post-RoPE (Q, K_past) inside the attention backend so it
plugs directly into Hugging Face `ALL_ATTENTION_FUNCTIONS`, vLLM (#72415),
SGLang (#55951), llama.cpp, and MLX with ZERO changes to the Transformer backbone.

Target geometry for google/diffusiongemma-26B-A4B-it:
  - 5 global full-attention layers: [5, 11, 17, 23, 29]
  - 16 Q heads, 2 KV heads (8:1 GQA), D_global = 512, scaling = 1.0
  - 64-token KV pages (matching vLLM / SGLang page size)
  - Total trainable parameters across all 5 indexers: ~3.28M (~6.5 MB BF16)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class DiffDSAConfig:
    """Configuration for a 5-layer GQA-native Diff-DSA Lightning Indexer bank."""

    model_id: str = "google/diffusiongemma-26B-A4B-it"
    global_layer_indices: Tuple[int, ...] = (5, 11, 17, 23, 29)
    num_q_heads: int = 16
    num_kv_heads: int = 2
    global_head_dim: int = 512
    indexer_head_dim: int = 64
    page_size: int = 64
    canvas_pool_chunks: int = 4
    num_sink_pages: int = 2
    num_local_pages: int = 2
    default_keep_ratio: float = 0.10
    min_active_pages: int = 8
    refresh_interval: int = 6

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "DiffDSAConfig":
        data = json.loads(Path(path).read_text())
        data["global_layer_indices"] = tuple(data["global_layer_indices"])
        return cls(**data)


class GQALightningPageIndexer(nn.Module):
    """Per-layer GQA-native DeepSeek-style ReLU Lightning Page Indexer.

    Preserves all `num_q_heads` (16) independent query retrieval heads and maps
    each 64-token KV page (using concatenated [mean, signed_max_abs] keys) from
    D=512 down to d_idx=64 per KV head (8x narrower, 64x fewer page entries).
    """

    def __init__(
        self,
        num_q_heads: int = 16,
        num_kv_heads: int = 2,
        global_head_dim: int = 512,
        indexer_head_dim: int = 64,
        page_size: int = 64,
        canvas_pool_chunks: int = 4,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_q_heads // num_kv_heads
        self.global_head_dim = global_head_dim
        self.indexer_head_dim = indexer_head_dim
        self.page_size = page_size
        self.canvas_pool_chunks = canvas_pool_chunks
        self.scale = 1.0 / math.sqrt(indexer_head_dim)

        # Independent per-Q-head projection: [H_q, D_global, d_idx]
        self.w_q = nn.Parameter(
            torch.empty(num_q_heads, global_head_dim, indexer_head_dim)
        )
        # Independent per-KV-head projection from [mean(K_page), max_abs(K_page)]: [H_kv, 2*D_global, d_idx]
        self.w_k = nn.Parameter(
            torch.empty(num_kv_heads, global_head_dim * 2, indexer_head_dim)
        )
        # Positive per-head importance weights (DeepSeek-V3.2 DSA style)
        self.head_logits = nn.Parameter(torch.zeros(num_q_heads))
        # Learnable bias per head for ReLU threshold calibration
        self.score_bias = nn.Parameter(torch.zeros(num_q_heads))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Random orthogonal Johnson-Lindenstrauss init so even step-0 preserves dot products!
        with torch.no_grad():
            for h in range(self.num_q_heads):
                nn.init.orthogonal_(self.w_q[h])
            for h in range(self.num_kv_heads):
                # Initialize mean half to match corresponding first Q-head subspace, max half small
                q_ref = self.w_q[h * self.num_kv_groups]
                self.w_k[h, : self.global_head_dim, :].copy_(q_ref)
                self.w_k[h, self.global_head_dim :, :].normal_(0.0, 0.02)
            self.head_logits.zero_()
            self.score_bias.fill_(0.5)

    @staticmethod
    def pool_key_pages(keys_past: torch.Tensor, page_size: int = 64) -> Tuple[torch.Tensor, int]:
        """Pool post-RoPE keys [B, H_kv, L_past, D] into [B, H_kv, N_pages, 2*D]."""
        bsz, h_kv, l_past, d = keys_past.shape
        num_pages = math.ceil(l_past / page_size)
        pad_len = num_pages * page_size - l_past
        k = F.pad(keys_past, (0, 0, 0, pad_len)) if pad_len > 0 else keys_past
        k_pages = k.view(bsz, h_kv, num_pages, page_size, d)
        mean_k = k_pages.mean(dim=3)
        # Signed max-magnitude pooling preserves sharp needle tokens inside a 64-token page
        idx_max = k_pages.abs().argmax(dim=3, keepdim=True)
        max_k = torch.gather(k_pages, dim=3, index=idx_max).squeeze(3)
        return torch.cat([mean_k, max_k], dim=-1), num_pages

    def encode_pages(self, keys_past: torch.Tensor) -> torch.Tensor:
        """Compute lightweight page keys [B, H_kv, N_pages, d_idx] once per committed prompt/block."""
        page_feats, _ = self.pool_key_pages(keys_past, self.page_size)
        # einsum: [B, H_kv, P, 2D] x [H_kv, 2D, d_idx] -> [B, H_kv, P, d_idx]
        return torch.einsum("bhpd,hdk->bhpk", page_feats.to(self.w_k.dtype), self.w_k)

    def encode_queries(self, query_states: torch.Tensor) -> torch.Tensor:
        """Pool 256 canvas queries [B, H_q, Q_can, D] -> [B, H_q, G, d_idx]."""
        bsz, h_q, q_len, d = query_states.shape
        g = self.canvas_pool_chunks
        if g is not None and q_len > g:
            chunk = math.ceil(q_len / g)
            pad = chunk * g - q_len
            q = F.pad(query_states, (0, 0, 0, pad)) if pad > 0 else query_states
            q = q.view(bsz, h_q, g, chunk, d).mean(dim=3)
        else:
            q = query_states
        return torch.einsum("bhgd,hdk->bhgk", q.to(self.w_q.dtype), self.w_q)

    def score_pages(
        self,
        query_states: torch.Tensor,
        page_keys_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Compute DeepSeek-V3.2 DSA ReLU page importance logits [B, N_pages]."""
        q_idx = self.encode_queries(query_states)  # [B, H_q, G, d_idx]
        k_idx = page_keys_idx.to(q_idx.dtype).repeat_interleave(self.num_kv_groups, dim=1)
        # [B, H_q, G, N_pages]
        dots = torch.matmul(q_idx, k_idx.transpose(-1, -2)) * self.scale
        dots = dots + self.score_bias.view(1, self.num_q_heads, 1, 1)
        act = F.relu(dots)
        w = F.softplus(self.head_logits).view(1, self.num_q_heads, 1, 1)
        # Sum over heads -> [B, G, N_pages], max over canvas sub-blocks -> [B, N_pages]
        return (act * w).sum(dim=1).max(dim=1).values

    def select_top_pages(
        self,
        page_scores: torch.Tensor,
        keep_ratio: float = 0.10,
        min_pages: int = 8,
        num_sink_pages: int = 2,
        num_local_pages: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select sorted top-K page indices while pinning sink & recent local pages."""
        bsz, num_pages = page_scores.shape
        target_k = max(min_pages, int(math.ceil(num_pages * keep_ratio)))
        target_k = min(target_k, num_pages)

        boosted = page_scores.clone()
        if num_sink_pages > 0:
            boosted[:, : min(num_sink_pages, num_pages)] = float("inf")
        if num_local_pages > 0:
            boosted[:, max(0, num_pages - num_local_pages) :] = float("inf")

        _, topk_idx = torch.topk(boosted, k=target_k, dim=-1, sorted=False)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)
        return topk_idx, F.softmax(page_scores.float(), dim=-1)


class DiffDSABank(nn.Module):
    """Holds all 5 GQALightningPageIndexers for DiffusionGemma's global layers."""

    def __init__(self, config: DiffDSAConfig) -> None:
        super().__init__()
        self.config = config
        self.indexers = nn.ModuleDict(
            {
                str(l_idx): GQALightningPageIndexer(
                    num_q_heads=config.num_q_heads,
                    num_kv_heads=config.num_kv_heads,
                    global_head_dim=config.global_head_dim,
                    indexer_head_dim=config.indexer_head_dim,
                    page_size=config.page_size,
                    canvas_pool_chunks=config.canvas_pool_chunks,
                )
                for l_idx in config.global_layer_indices
            }
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get(self, layer_idx: int) -> GQALightningPageIndexer:
        return self.indexers[str(layer_idx)]

    def save_pretrained(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.config.save(out / "config.json")
        self.config.save(out / "diff_dsa_config.json")
        save_file(self.state_dict(), str(out / "diff_dsa_indexers.safetensors"))

    @classmethod
    def from_pretrained(cls, model_dir_or_repo: str | Path, device: str = "cpu") -> "DiffDSABank":
        d = Path(model_dir_or_repo)
        if not d.exists():
            from huggingface_hub import snapshot_download

            d = Path(snapshot_download(repo_id=str(model_dir_or_repo)))
        cfg_path = d / "config.json" if (d / "config.json").exists() else d / "diff_dsa_config.json"
        cfg = DiffDSAConfig.load(cfg_path)
        bank = cls(cfg)
        bf16_path = d / "diff_dsa_indexers_bf16.safetensors"
        fp32_path = d / "diff_dsa_indexers.safetensors"
        weights_path = bf16_path if bf16_path.exists() else fp32_path
        state = load_file(str(weights_path), device=device)
        bank.load_state_dict(state)
        return bank.to(device)


class OffloadedPagedKVCache:
    """GPU-Poor CPU-Offloaded Paged KV Store for DiffusionGemma's 5 Global Layers.

    - Stores heavy D=512 (K, V) pages in pinned CPU RAM.
    - Retains ONLY the tiny d_idx=64 page index (~64x smaller) + top-K active pages on GPU.
    - Amortizes both indexer compute AND CPU->GPU page transfers across `refresh_interval` steps.
    """

    def __init__(
        self,
        config: DiffDSAConfig,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype

        self.cpu_k: Dict[int, torch.Tensor] = {}
        self.cpu_v: Dict[int, torch.Tensor] = {}
        self.seq_lens: Dict[int, int] = {}
        self.gpu_page_index: Dict[int, torch.Tensor] = {}
        self.active_page_ids: Dict[int, torch.Tensor] = {}
        self.active_k_gpu: Dict[int, torch.Tensor] = {}
        self.active_v_gpu: Dict[int, torch.Tensor] = {}
        self.last_refresh_step: Dict[int, int] = {}

    @torch.no_grad()
    def ingest_past_kv(
        self,
        layer_idx: int,
        k_past: torch.Tensor,
        v_past: torch.Tensor,
        indexer: GQALightningPageIndexer,
    ) -> None:
        bsz, h_kv, seq_len, d_glob = k_past.shape
        ps = self.config.page_size
        num_pages = math.ceil(seq_len / ps)
        pad_len = num_pages * ps - seq_len

        page_idx_keys = indexer.encode_pages(k_past)
        self.gpu_page_index[layer_idx] = page_idx_keys.to(device=self.device, dtype=self.dtype)

        k_pad = F.pad(k_past, (0, 0, 0, pad_len)) if pad_len > 0 else k_past
        v_pad = F.pad(v_past, (0, 0, 0, pad_len)) if pad_len > 0 else v_past
        k_paged = k_pad.view(bsz, h_kv, num_pages, ps, d_glob)
        v_paged = v_pad.view(bsz, h_kv, num_pages, ps, d_glob)

        use_pin = self.device.type == "cuda"
        self.cpu_k[layer_idx] = k_paged.to("cpu", dtype=self.dtype).contiguous()
        self.cpu_v[layer_idx] = v_paged.to("cpu", dtype=self.dtype).contiguous()
        if use_pin:
            self.cpu_k[layer_idx] = self.cpu_k[layer_idx].pin_memory()
            self.cpu_v[layer_idx] = self.cpu_v[layer_idx].pin_memory()

        self.seq_lens[layer_idx] = seq_len
        self.last_refresh_step[layer_idx] = -999

    @torch.no_grad()
    def get_active_kv(
        self,
        layer_idx: int,
        step: int,
        query_states: torch.Tensor,
        indexer: GQALightningPageIndexer,
        keep_ratio: Optional[float] = None,
        refresh_interval: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        interval = refresh_interval or self.config.refresh_interval
        ratio = keep_ratio if keep_ratio is not None else self.config.default_keep_ratio
        need_refresh = (
            layer_idx not in self.active_k_gpu
            or (step - self.last_refresh_step.get(layer_idx, -999)) >= interval
        )
        if not need_refresh:
            return self.active_k_gpu[layer_idx], self.active_v_gpu[layer_idx], False

        page_scores = indexer.score_pages(query_states, self.gpu_page_index[layer_idx])
        selected_ids, _ = indexer.select_top_pages(
            page_scores,
            keep_ratio=ratio,
            min_pages=self.config.min_active_pages,
            num_sink_pages=self.config.num_sink_pages,
            num_local_pages=self.config.num_local_pages,
        )

        bsz, k_pages = selected_ids.shape
        ids_cpu = selected_ids.to("cpu")
        k_cpu_all = self.cpu_k[layer_idx]
        v_cpu_all = self.cpu_v[layer_idx]
        _, h_kv, _, ps, d_glob = k_cpu_all.shape

        k_gathered = torch.stack(
            [k_cpu_all[b, :, ids_cpu[b]] for b in range(bsz)], dim=0
        ).reshape(bsz, h_kv, k_pages * ps, d_glob)
        v_gathered = torch.stack(
            [v_cpu_all[b, :, ids_cpu[b]] for b in range(bsz)], dim=0
        ).reshape(bsz, h_kv, k_pages * ps, d_glob)

        self.active_page_ids[layer_idx] = selected_ids
        self.active_k_gpu[layer_idx] = k_gathered.to(self.device, non_blocking=True)
        self.active_v_gpu[layer_idx] = v_gathered.to(self.device, non_blocking=True)
        self.last_refresh_step[layer_idx] = step
        return self.active_k_gpu[layer_idx], self.active_v_gpu[layer_idx], True

    def memory_report_mb(self) -> Dict[str, float]:
        full_kv_bytes = sum(t.numel() * t.element_size() for t in self.cpu_k.values()) * 2
        index_bytes = sum(t.numel() * t.element_size() for t in self.gpu_page_index.values())
        active_bytes = sum(t.numel() * t.element_size() for t in self.active_k_gpu.values()) * 2
        mb = 1024 * 1024
        return {
            "full_global_kv_mb": full_kv_bytes / mb,
            "gpu_index_mb": index_bytes / mb,
            "gpu_active_kv_mb": active_bytes / mb,
            "gpu_total_diff_dsa_mb": (index_bytes + active_bytes) / mb,
            "vram_reduction_x": full_kv_bytes / max(1, index_bytes + active_bytes),
        }
