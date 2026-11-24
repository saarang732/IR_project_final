"""Super-Weight-Aware Blockwise Quantizer and Buffer Packer.

Extends BEACON's blockwise affine quantizer with:
1. --preserve-super-weights: Sparse FP16 dictionary extraction and restoration.
2. --protected-core-layers: Configurable 16-bit core (allow 0 to dissolve core).
3. --outlier-clip: Percentile or z-score clipping for non-super-weight values.
4. --block-size {128, 256, 512} & --meta-dtype {fp32, fp16}: Reduced metadata overhead.
5. Exact byte-level buffer accounting matching BEACON standards.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn


@dataclass
class QuantizationConfig:
    block_size: int = 128
    meta_dtype: str = "fp32"  # "fp32" or "fp16"
    preserve_super_weights: bool = True
    protected_core_layers: int = 0  # 0 to dissolve core; otherwise ceil(0.1 * L)
    outlier_clip: Optional[str] = "percentile"  # "percentile", "zscore", or None
    clip_threshold: float = 99.95  # 99.95 percentile or 4.0 std devs for zscore


class SparseSuperWeightDict:
    """Stores extracted super weights in an exact sparse FP16 dictionary."""

    def __init__(self):
        # Key: (layer_idx, module_name, row, col) -> float (FP16 stored as float)
        self.entries: Dict[Tuple[int, str, int, int], float] = {}

    def add(self, layer_idx: int, module_name: str, row: int, col: int, value: float):
        self.entries[(layer_idx, module_name, row, col)] = float(value)

    def get(self, layer_idx: int, module_name: str, row: int, col: int) -> Optional[float]:
        return self.entries.get((layer_idx, module_name, row, col))

    def restore_to_tensor(self, layer_idx: int, module_name: str, tensor: torch.Tensor):
        """Restores exact FP16 super weights to the dequantized weight tensor in-place."""
        for (l_idx, m_name, r, c), val in self.entries.items():
            if l_idx == layer_idx and (m_name == module_name or module_name.endswith(m_name)):
                tensor[r, c] = val

    def byte_size(self) -> int:
        """Exact storage bytes for the sparse dictionary.
        Accounting: 8 bytes per entry (uint16 layer + uint16 row + uint16 col + fp16 value).
        """
        return len(self.entries) * 8

    def clear(self):
        self.entries.clear()


class SuperWeightBlockwiseQuantizer:
    """Blockwise affine quantizer with super-weight isolation and outlier clipping."""

    def __init__(self, config: QuantizationConfig):
        self.cfg = config
        self.sparse_dict = SparseSuperWeightDict()

    def clip_outliers(self, tensor: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Clips non-super-weight values based on percentile or z-score."""
        if self.cfg.outlier_clip is None:
            return tensor

        # Evaluate statistics only on non-super-weight entries
        valid_vals = tensor if mask is None else tensor[~mask]
        if valid_vals.numel() == 0:
            return tensor

        if self.cfg.outlier_clip == "percentile":
            q_hi = self.cfg.clip_threshold / 100.0
            q_lo = 1.0 - q_hi
            vals_for_q = valid_vals.cpu() if valid_vals.is_cuda else valid_vals
            vals_flat = vals_for_q.flatten()
            if vals_flat.numel() > 1_000_000:
                stride = vals_flat.numel() // 1_000_000
                vals_flat = vals_flat[::stride]
            lo = float(torch.quantile(vals_flat.float(), q_lo).item())
            hi = float(torch.quantile(vals_flat.float(), q_hi).item())
        elif self.cfg.outlier_clip == "zscore":
            mean = valid_vals.mean().item()
            std = valid_vals.std().item() + 1e-8
            lo = mean - self.cfg.clip_threshold * std
            hi = mean + self.cfg.clip_threshold * std
        else:
            return tensor

        clipped = torch.clamp(tensor, lo, hi)
        if mask is not None:
            # Preserve original super weight values from being clipped
            clipped[mask] = tensor[mask]
        return clipped

    def quantize_and_dequantize(
        self,
        weight: torch.Tensor,
        bits: int,
        layer_idx: int,
        module_name: str,
        super_weights: Optional[List[Dict[str, Any]]] = None
    ) -> torch.Tensor:
        """Simulates quantization and dequantization, restoring super weights."""
        if bits == 16:
            return weight.clone()

        orig_dtype = weight.dtype
        orig_shape = weight.shape
        w_float = weight.float()
        total_numel = w_float.numel()

        # Build mask for super weights in this module
        sw_mask = torch.zeros(orig_shape, dtype=torch.bool, device=weight.device)
        has_sw = False
        if self.cfg.preserve_super_weights and super_weights:
            for sw in super_weights:
                sw_layer = sw.get("layer")
                sw_mod = sw.get("module", "")
                if sw_layer == layer_idx and (not sw_mod or sw_mod.endswith(module_name) or module_name.endswith(sw_mod)):
                    r, c = sw["row"], sw["col"]
                    sw_val = float(weight[r, c].item())
                    self.sparse_dict.add(layer_idx, module_name, r, c, sw_val)
                    sw_mask[r, c] = True
                    has_sw = True

        # Outlier clipping
        w_work = w_float.clone()
        if self.cfg.outlier_clip:
            w_work = self.clip_outliers(w_work, mask=sw_mask if has_sw else None)

        # Pad to multiple of block size
        block_size = self.cfg.block_size
        pad_len = (block_size - (total_numel % block_size)) % block_size
        if pad_len > 0:
            w_work_flat = torch.cat([w_work.flatten(), torch.zeros(pad_len, dtype=torch.float32, device=weight.device)])
            sw_mask_flat = torch.cat([sw_mask.flatten(), torch.zeros(pad_len, dtype=torch.bool, device=weight.device)])
        else:
            w_work_flat = w_work.flatten()
            sw_mask_flat = sw_mask.flatten()

        n_blocks = w_work_flat.numel() // block_size
        blocks = w_work_flat.view(n_blocks, block_size)
        mask_blocks = sw_mask_flat.view(n_blocks, block_size)

        # If super weights exist in block, replace with block mean during quantization
        if has_sw and mask_blocks.any():
            clean_blocks = blocks.clone()
            for b_idx in range(n_blocks):
                if mask_blocks[b_idx].any():
                    non_sw = clean_blocks[b_idx][~mask_blocks[b_idx]]
                    mean_val = non_sw.mean() if non_sw.numel() > 0 else 0.0
                    clean_blocks[b_idx][mask_blocks[b_idx]] = mean_val
        else:
            clean_blocks = blocks

        # Min-max affine quantization (in float32)
        b_min = clean_blocks.amin(dim=-1, keepdim=True)
        b_max = clean_blocks.amax(dim=-1, keepdim=True)

        qmax = 2**bits - 1
        scales = (b_max - b_min) / float(qmax)

        if self.cfg.meta_dtype == "fp16":
            scales = scales.half().float()
            b_min = b_min.half().float()

        # Clamp AFTER half() conversion so scales never underflows to 0.0
        scales = torch.clamp(scales, min=1e-5)

        # Quantize
        q = torch.clamp(torch.round((clean_blocks - b_min) / scales), 0, qmax)

        # Dequantize
        w_hat_blocks = q * scales + b_min
        w_hat_flat = w_hat_blocks.flatten()[:total_numel]
        w_hat = w_hat_flat.view(orig_shape).to(orig_dtype)

        # Restore exact super weights
        if has_sw:
            self.sparse_dict.restore_to_tensor(layer_idx, module_name, w_hat)

        return w_hat


def compute_layer_buffer_bytes(
    numel: int,
    bits: int,
    block_size: int = 128,
    meta_dtype: str = "fp32",
    bias_bytes: int = 0
) -> int:
    """Exact packed buffer bytes for a single projection matrix."""
    if bits == 16:
        return numel * 2 + bias_bytes

    # Packed weight payload
    # bits * numel / 8 bytes
    weight_payload = (numel * bits + 7) // 8

    # Metadata payload: scale and zero-point per block
    n_blocks = (numel + block_size - 1) // block_size
    meta_bytes_per_block = 8 if meta_dtype == "fp32" else 4
    metadata_payload = n_blocks * meta_bytes_per_block

    return weight_payload + metadata_payload + bias_bytes


def audit_packed_storage(
    model_key: str,
    assigned_bits: Dict[Tuple[int, str], int],
    block_size: int = 128,
    meta_dtype: str = "fp32",
    protected_core_layers: int = 0,
    preserved_super_weights_count: int = 0,
    audit_data_path: Optional[str] = None
) -> Dict[str, Any]:
    """Computes exact byte-level storage breakdown matching BEACON standards.
    
    Returns:
    {
        'weight_payload_bytes': int,
        'metadata_bytes': int,
        'core_fp16_bytes': int,
        'super_weight_dict_bytes': int,
        'bias_bytes': int,
        'embeddings_and_norms_bytes': int,
        'total_packed_bytes': int,
        'total_packed_gb': float,
        'effective_avg_bits_per_weight': float
    }
    """
    import json
    if audit_data_path is None:
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        audit_data_path = os.path.join(here, "..", "data", f"{model_key}__M2__audit.json")

    with open(audit_data_path) as f:
        m2_audit = json.load(f)

    # Base non-projection bytes (embeddings, lm_head, rmsnorms)
    # Derive from difference between M2 total and projection total
    base_info_path = audit_data_path.replace("__M2__audit.json", "__M2.json")
    with open(base_info_path) as f:
        m2_info = json.load(f)

    m2_proj_bytes = sum(p["stored_bytes"] for p in m2_audit["per_projection_storage"])
    embed_and_norm_bytes = int(round(m2_info["weights_gb"] * 1e9 - m2_proj_bytes))
    total_numel_all = sum(p["numel"] for p in m2_audit["per_projection_storage"])

    weight_payload_bytes = 0
    metadata_bytes = 0
    core_fp16_bytes = 0
    bias_bytes = 0

    for p in m2_audit["per_projection_storage"]:
        l_idx = p["layer_idx"]
        ptype = p["proj_type"]
        numel = p["numel"]
        b_bytes = p["dense_fp16_equivalent_bytes"] - numel * 2
        bias_bytes += b_bytes

        # Check if layer is in protected core
        if l_idx < protected_core_layers:
            # Locked in FP16
            core_fp16_bytes += numel * 2
        else:
            # Quantized
            bits = assigned_bits.get((l_idx, ptype), 4)
            if bits == 16:
                core_fp16_bytes += numel * 2
            else:
                w_payload = (numel * bits + 7) // 8
                n_blocks = (numel + block_size - 1) // block_size
                m_bytes = 8 if meta_dtype == "fp32" else 4
                meta_payload = n_blocks * m_bytes

                weight_payload_bytes += w_payload
                metadata_bytes += meta_payload

    # Sparse super weight dictionary
    sw_bytes = preserved_super_weights_count * 8

    total_bytes = (
        weight_payload_bytes
        + metadata_bytes
        + core_fp16_bytes
        + sw_bytes
        + bias_bytes
        + embed_and_norm_bytes
    )

    total_gb = total_bytes / 1e9
    eff_bpw = (total_bytes * 8.0) / (total_numel_all + embed_and_norm_bytes // 2)

    return {
        "weight_payload_bytes": weight_payload_bytes,
        "metadata_bytes": metadata_bytes,
        "core_fp16_bytes": core_fp16_bytes,
        "super_weight_dict_bytes": sw_bytes,
        "bias_bytes": bias_bytes,
        "embeddings_and_norms_bytes": embed_and_norm_bytes,
        "total_packed_bytes": total_bytes,
        "total_packed_gb": total_gb,
        "effective_avg_bits_per_weight": eff_bpw
    }
