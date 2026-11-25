"""Super-Weight-Aware Blockwise Quantizer and Buffer Packer.

Extends BEACON's blockwise affine quantizer with:
1. --preserve-super-weights: Sparse FP16 dictionary extraction and restoration.
2. --protected-core-layers: Configurable 16-bit core (allow 0 to dissolve core).
3. --outlier-clip: Percentile or z-score clipping for non-super-weight values.
4. --block-size {128, 256, 512} & --meta-dtype {fp32, fp16}: Reduced metadata overhead.
5. Exact byte-level buffer accounting matching BEACON standards.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn


def resolve_device_map(device: str) -> str:
    """Uses 'balanced' sharding on multi-GPU CUDA nodes (e.g. T4 x2) for even VRAM headroom."""
    if device == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        return "balanced"
    return "auto" if device == "cuda" else device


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


def _extract_super_weight_mask(
    weight: torch.Tensor,
    layer_idx: int,
    module_name: str,
    super_weights: Optional[List[Dict[str, Any]]],
    sparse_dict: SparseSuperWeightDict,
    preserve_super_weights: bool = True,
) -> Tuple[torch.Tensor, bool]:
    """Extracts matching super weights into sparse_dict and returns boolean mask + flag."""
    sw_mask = torch.zeros(weight.shape, dtype=torch.bool, device=weight.device)
    has_sw = False
    if preserve_super_weights and super_weights:
        for sw in super_weights:
            sw_layer = sw.get("layer")
            sw_mod = sw.get("module", "")
            if sw_layer == layer_idx and (
                not sw_mod or sw_mod.endswith(module_name) or module_name.endswith(sw_mod)
            ):
                r, c = sw["row"], sw["col"]
                if r < weight.shape[0] and c < weight.shape[1]:
                    sw_val = float(weight[r, c].item())
                    sparse_dict.add(layer_idx, module_name, r, c, sw_val)
                    sw_mask[r, c] = True
                    has_sw = True
    return sw_mask, has_sw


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
        sw_mask, has_sw = _extract_super_weight_mask(
            weight,
            layer_idx,
            module_name,
            super_weights,
            self.sparse_dict,
            preserve_super_weights=self.cfg.preserve_super_weights,
        )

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


class SequentialGPTQQuantizer:
    """Strict-PTQ layer-by-layer GPTQ quantizer with Super-Weight FP16 preservation.

    Uses closed-form inverse Hessian column error compensation within block-aligned
    groups of ``block_size`` along ``in_features``, matching BEACON-SW's exact packed
    buffer layout (zero extra storage overhead vs. RTN).
    """

    def __init__(self, config: QuantizationConfig):
        self.cfg = config
        self.sparse_dict = SparseSuperWeightDict()

    @staticmethod
    def _compute_hinv_upper(H: torch.Tensor) -> Optional[torch.Tensor]:
        """Computes upper-triangular inverse Cholesky factor safely with escalating damping."""
        cols = H.shape[0]
        idx = torch.arange(cols, device=H.device)
        mean_diag = torch.mean(torch.diag(H)).clamp(min=1e-6)
        for mult in (0.01, 0.05, 0.25):
            try:
                H_d = H.clone()
                H_d[idx, idx] += mult * mean_diag
                L = torch.linalg.cholesky(H_d)
                Hinv = torch.cholesky_inverse(L)
                return torch.linalg.cholesky(Hinv, upper=True)
            except Exception:
                continue
        return None

    def quantize_matrix(
        self,
        weight: torch.Tensor,
        H: torch.Tensor,
        bits: int,
        layer_idx: int,
        module_name: str,
        super_weights: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        """Quantizes a single linear weight [out, in] via group-wise Block GPTQ."""
        if bits == 16:
            return weight.clone()

        orig_dtype = weight.dtype
        orig_dev = weight.device
        W = weight.float().clone()
        rows, cols = W.shape

        # Extract super weights and replace with row mean to avoid Hessian distortion
        sw_mask, has_sw = _extract_super_weight_mask(
            weight,
            layer_idx,
            module_name,
            super_weights,
            self.sparse_dict,
            preserve_super_weights=self.cfg.preserve_super_weights,
        )
        if has_sw:
            row_means = W.mean(dim=1, keepdim=True).expand_as(W)
            W[sw_mask] = row_means[sw_mask]

        # Ensure H and W live on same compute device (CPU fallback if VRAM tight)
        H_work = H.float()
        if H_work.device != W.device:
            W = W.to(H_work.device)

        Hinv = self._compute_hinv_upper(H_work)
        if Hinv is None and H_work.device.type == "cuda":
            # Graceful fallback to CPU Cholesky if CUDA VRAM is too tight
            H_work = H_work.cpu()
            W = W.cpu()
            torch.cuda.empty_cache()
            Hinv = self._compute_hinv_upper(H_work)
        if Hinv is None:
            # Diagonal-only inverse fallback guarantees no LinAlgError crash
            diag_safe = torch.diag(H_work).clamp(min=1e-5).rsqrt().sqrt()
            Hinv = torch.diag(diag_safe)

        qmax = 2**bits - 1
        block_size = self.cfg.block_size
        Q = torch.zeros_like(W)

        for i1 in range(0, cols, block_size):
            i2 = min(i1 + block_size, cols)
            count = i2 - i1
            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            b_min = W1.amin(dim=1, keepdim=True)
            b_max = W1.amax(dim=1, keepdim=True)
            scales = (b_max - b_min) / float(qmax)
            if self.cfg.meta_dtype == "fp16":
                scales = scales.half().float()
                b_min = b_min.half().float()
            scales = torch.clamp(scales, min=1e-5)

            for i in range(count):
                w = W1[:, i : i + 1]
                d = Hinv1[i, i].clamp(min=1e-6)
                q = torch.clamp(torch.round((w - b_min) / scales), 0, qmax) * scales + b_min
                Q1[:, i : i + 1] = q
                err = (w - q) / d
                if i + 1 < count:
                    W1[:, i + 1 :] -= err @ Hinv1[i : i + 1, i + 1 :]
                Err1[:, i : i + 1] = err

            Q[:, i1:i2] = Q1
            if i2 < cols:
                W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

        w_hat = Q.to(device=orig_dev, dtype=orig_dtype)
        if has_sw:
            self.sparse_dict.restore_to_tensor(layer_idx, module_name, w_hat)
        return w_hat

    @staticmethod
    def _find_decoder_layers(model: nn.Module) -> Tuple[Optional[nn.ModuleList], List[nn.Module]]:
        """Locates transformer block list + peripheral large modules (embed/lm_head/norm)."""
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            periph = [
                getattr(model.model, attr)
                for attr in ("embed_tokens", "norm", "rotary_emb")
                if hasattr(model.model, attr) and getattr(model.model, attr) is not None
            ]
            if hasattr(model, "lm_head") and model.lm_head is not None:
                periph.append(model.lm_head)
            return model.model.layers, periph
        if hasattr(model, "layers"):
            periph = [
                getattr(model, attr)
                for attr in ("embed", "lm_head")
                if hasattr(model, attr) and getattr(model, attr) is not None
            ]
            return model.layers, periph
        return None, []

    @staticmethod
    def _select_hessian_device(pref_dev: torch.device, in_features: int) -> torch.device:
        """Selects a CUDA GPU with safe free VRAM for H + Cholesky, or CPU fallback."""
        if pref_dev.type != "cuda" or not torch.cuda.is_available():
            return pref_dev
        needed_b = int(in_features * in_features * 4 * 2.2) + 250_000_000
        if torch.cuda.mem_get_info(pref_dev)[0] >= needed_b:
            return pref_dev
        best_dev: Optional[torch.device] = None
        best_free = -1
        for idx in range(torch.cuda.device_count()):
            cand = torch.device(f"cuda:{idx}")
            free_b = torch.cuda.mem_get_info(cand)[0]
            if free_b >= needed_b and free_b > best_free:
                best_free = free_b
                best_dev = cand
        return best_dev if best_dev is not None else torch.device("cpu")

    @staticmethod
    def _safe_offload_module(
        mod: nn.Module,
        saved_list: List[Tuple[nn.Module, torch.device]],
        min_free_bytes: Optional[int] = None,
    ) -> bool:
        """Temporarily moves an unoffloaded CUDA module to CPU if free VRAM is tight."""
        hook = getattr(mod, "_hf_hook", None)
        if hook is not None and getattr(hook, "offload", False):
            return False
        params = list(mod.parameters())
        if not params or any(getattr(p, "is_meta", False) for p in params):
            return False
        dev = params[0].device
        if dev.type != "cuda":
            return False
        if min_free_bytes is not None and torch.cuda.mem_get_info(dev)[0] >= min_free_bytes:
            return False
        mod.to("cpu")
        saved_list.append((mod, dev))
        return True

    @staticmethod
    def _send_to_device(obj: Any, device: torch.device) -> Any:
        """Moves tensor or nested tuple/dict inputs onto target device when unhooked."""
        if isinstance(obj, torch.Tensor):
            return obj if obj.device == device else obj.to(device)
        if isinstance(obj, tuple):
            return tuple(SequentialGPTQQuantizer._send_to_device(x, device) for x in obj)
        if isinstance(obj, list):
            return [SequentialGPTQQuantizer._send_to_device(x, device) for x in obj]
        if isinstance(obj, dict):
            return {k: SequentialGPTQQuantizer._send_to_device(v, device) for k, v in obj.items()}
        return obj

    @torch.no_grad()
    def quantize_model(
        self,
        model: nn.Module,
        calib_batches: List[torch.Tensor],
        assigned_bits: Dict[Tuple[int, str], int],
        super_weights: Optional[List[Dict[str, Any]]] = None,
        protected_core_layers: int = 0,
    ):
        """Sequentially quantizes all decoder layers with zero extra storage bytes."""
        import gc

        layers, peripherals = self._find_decoder_layers(model)
        if layers is None:
            raise ValueError("Unsupported model architecture: could not locate transformer layers.")

        # 1. Capture exact layer-0 inputs across calibration micro-batches via Catcher
        caught: List[Tuple[torch.Tensor, Dict[str, Any]]] = []

        class _StopForward(Exception):
            pass

        def _catch_hook(_mod, args, kwargs):
            caught.append((args[0].detach(), kwargs))
            raise _StopForward()

        hook = layers[0].register_forward_pre_hook(_catch_hook, with_kwargs=True)
        in_dev = next(model.parameters()).device
        try:
            for batch in calib_batches:
                try:
                    _ = model(batch.to(in_dev))
                except _StopForward:
                    pass
        finally:
            hook.remove()

        # 2. Temporarily offload idle peripherals (+ up to 3 tail layers) ONLY when VRAM is tight (< 4.2 GB)
        saved_periph_devs: List[Tuple[nn.Module, torch.device]] = []
        for pm in peripherals:
            self._safe_offload_module(pm, saved_periph_devs, min_free_bytes=4_200_000_000)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if in_dev.type == "cuda" and torch.cuda.mem_get_info(in_dev)[0] < 3_600_000_000:
                for tail_layer in reversed(layers[max(1, len(layers) - 3) :]):
                    if self._safe_offload_module(tail_layer, saved_periph_devs):
                        torch.cuda.empty_cache()
                        if torch.cuda.mem_get_info(in_dev)[0] >= 3_600_000_000:
                            break
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 3. Sequential layer-by-layer Hessian capture + GPTQ quantization
        total_tokens = sum(h.shape[0] * h.shape[1] for h, _ in caught)
        scale_factor = 2.0 / max(1, total_tokens)
        offloaded_lookup = {id(m): d for m, d in saved_periph_devs}

        try:
            for l_idx, layer in enumerate(layers):
                layer_t0 = time.time()
                if id(layer) in offloaded_lookup:
                    layer.to(offloaded_lookup[id(layer)])
                    saved_periph_devs = [(m, d) for m, d in saved_periph_devs if id(m) != id(layer)]
                    del offloaded_lookup[id(layer)]

                # Ensure inputs match layer device even when a model lacks Accelerate _hf_hook
                if getattr(layer, "_hf_hook", None) is None:
                    try:
                        layer_dev = next(layer.parameters()).device
                        caught = [
                            (self._send_to_device(h_in, layer_dev), self._send_to_device(kw, layer_dev))
                            for h_in, kw in caught
                        ]
                    except StopIteration:
                        pass

                layer_projs = [
                    (sub_name, mod)
                    for sub_name, mod in layer.named_modules()
                    if isinstance(mod, nn.Linear) and any(sub_name.endswith(p) for p in ("proj",))
                ]
                skip_layer = l_idx < protected_core_layers or all(
                    assigned_bits.get((l_idx, sn.split(".")[-1]), 4) == 16 for sn, _ in layer_projs
                )

                used_devs: List[str] = []
                if not skip_layer and layer_projs:
                    group_leaders: Dict[str, nn.Linear] = {}
                    leader_for_proj: Dict[str, str] = {}
                    for sub_name, mod in layer_projs:
                        ptype = sub_name.split(".")[-1]
                        if ptype in ("q_proj", "k_proj", "v_proj"):
                            gkey = "attn_qkv"
                        elif ptype in ("gate_proj", "up_proj"):
                            gkey = "mlp_gu"
                        else:
                            gkey = ptype
                        leader_for_proj[sub_name] = gkey
                        if gkey not in group_leaders:
                            group_leaders[gkey] = mod

                    hessians: Dict[str, torch.Tensor] = {}
                    acc_hooks = []

                    def _make_h_hook(gk: str):
                        def _fn(m, args, _out):
                            x = args[0].detach().reshape(-1, args[0].shape[-1])
                            in_f = x.shape[-1]
                            if gk in hessians:
                                target_dev = hessians[gk].device
                            else:
                                target_dev = self._select_hessian_device(x.device, in_f)
                            # Transfer thin activations BEFORE forming (in_f x in_f) Hessian
                            xf = (x.to(target_dev) if x.device != target_dev else x).float()
                            h_chunk = (xf.t() @ xf) * scale_factor
                            if gk in hessians:
                                hessians[gk].add_(h_chunk)
                            else:
                                hessians[gk] = h_chunk
                        return _fn

                    for gk, leader_mod in group_leaders.items():
                        acc_hooks.append(leader_mod.register_forward_hook(_make_h_hook(gk)))

                    try:
                        for h_in, kw in caught:
                            _ = layer(h_in, **kw)
                    finally:
                        for hh in acc_hooks:
                            hh.remove()

                    group_order = ["attn_qkv", "o_proj", "mlp_gu", "down_proj"]
                    by_group: Dict[str, List[Tuple[str, nn.Module]]] = {g: [] for g in group_order}
                    for sub_name, mod in layer_projs:
                        by_group[leader_for_proj[sub_name]].append((sub_name, mod))

                    for gkey in group_order:
                        if gkey not in hessians:
                            continue
                        H_mat = hessians.pop(gkey)
                        used_devs.append(str(H_mat.device))
                        for sub_name, mod in by_group[gkey]:
                            if getattr(mod.weight, "is_meta", False):
                                continue
                            ptype = sub_name.split(".")[-1]
                            b = assigned_bits.get((l_idx, ptype), 4)
                            w_q = self.quantize_matrix(
                                mod.weight.data,
                                H_mat,
                                bits=b,
                                layer_idx=l_idx,
                                module_name=ptype,
                                super_weights=super_weights,
                            )
                            mod.weight.data.copy_(w_q)
                        del H_mat
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    del hessians
                    gc.collect()

                dev_summary = ",".join(dict.fromkeys(used_devs)) if used_devs else "fp16-core"
                print(
                    f"  [GPTQ Layer {l_idx + 1:02d}/{len(layers):02d}] "
                    f"{len(layer_projs)} projs ({dev_summary}) in {time.time() - layer_t0:.1f}s",
                    flush=True,
                )

                # Propagate updated quantized layer outputs forward to calibrate layer l_idx + 1
                if l_idx + 1 < len(layers):
                    next_caught: List[Tuple[torch.Tensor, Dict[str, Any]]] = []
                    for h_in, kw in caught:
                        out = layer(h_in, **kw)
                        h_next = out[0] if isinstance(out, tuple) else out
                        next_caught.append((h_next.detach(), kw))
                    caught = next_caught
        finally:
            # 4. Always restore offloaded peripherals/layers to original GPU devices
            for pm, p_dev in saved_periph_devs:
                pm.to(p_dev)
            del caught
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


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
