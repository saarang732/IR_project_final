"""Unit tests for Phase 3: Quantizer, Packer, and Storage Accounting."""

import pytest
import torch
import torch.nn as nn
from beacon_sw.packer import (
    QuantizationConfig,
    SuperWeightBlockwiseQuantizer,
    SequentialGPTQQuantizer,
    SparseSuperWeightDict,
    audit_packed_storage,
    compute_layer_buffer_bytes,
)


def test_sparse_dict_exact_restoration():
    s_dict = SparseSuperWeightDict()
    s_dict.add(layer_idx=1, module_name="down_proj", row=10, col=25, value=123.456)
    assert s_dict.get(1, "down_proj", 10, 25) == pytest.approx(123.456, rel=1e-5)
    assert s_dict.byte_size() == 8

    tensor = torch.zeros((32, 64))
    s_dict.restore_to_tensor(1, "down_proj", tensor)
    assert tensor[10, 25].item() == pytest.approx(123.456, rel=1e-5)
    assert tensor.sum().item() == pytest.approx(123.456, rel=1e-5)


def test_quantizer_super_weight_preservation_and_clipping():
    torch.manual_seed(42)
    # Weight matrix: 64 x 128
    W = torch.randn(64, 128) * 0.1
    # Introduce an extreme super weight
    sw_row, sw_col = 5, 20
    sw_val = 88.88
    W[sw_row, sw_col] = sw_val

    # Non-super-weight outlier
    outlier_row, outlier_col = 15, 30
    W[outlier_row, outlier_col] = 12.0

    # 1. Quantize WITH super-weight preservation & percentile clipping
    cfg = QuantizationConfig(
        block_size=128,
        meta_dtype="fp16",
        preserve_super_weights=True,
        outlier_clip="percentile",
        clip_threshold=99.9
    )
    quantizer = SuperWeightBlockwiseQuantizer(cfg)
    sw_list = [{"layer": 0, "module": "down_proj", "row": sw_row, "col": sw_col}]

    w_dequant = quantizer.quantize_and_dequantize(
        W, bits=4, layer_idx=0, module_name="down_proj", super_weights=sw_list
    )

    # Super weight MUST be restored to exact value
    assert w_dequant[sw_row, sw_col].item() == pytest.approx(sw_val, rel=1e-5)

    # Normal weights should have low quantization error
    normal_mask = torch.ones_like(W, dtype=torch.bool)
    normal_mask[sw_row, sw_col] = False
    normal_mask[outlier_row, outlier_col] = False
    normal_rmse = torch.sqrt(((w_dequant[normal_mask] - W[normal_mask])**2).mean()).item()
    assert normal_rmse < 0.05, f"Normal weights distorted: RMSE {normal_rmse}"


def test_block_sizes_and_meta_dtype():
    numel = 67895296
    bits = 4

    # Block 128, FP32 meta (original BEACON: 8 bytes per 128 weights = 0.5 b/w)
    bytes_128_fp32 = compute_layer_buffer_bytes(numel, bits, block_size=128, meta_dtype="fp32")
    # Block 512, FP16 meta (BEACON-SW: 4 bytes per 512 weights = 0.0625 b/w)
    bytes_512_fp16 = compute_layer_buffer_bytes(numel, bits, block_size=512, meta_dtype="fp16")

    # Ratio of metadata reduction
    meta_128_fp32 = ((numel + 127) // 128) * 8
    meta_512_fp16 = ((numel + 511) // 512) * 4
    reduction = (meta_128_fp32 - meta_512_fp16) / meta_128_fp32
    assert reduction == pytest.approx(0.875, rel=1e-3), f"Expected 87.5% metadata reduction, got {reduction}"
    assert bytes_512_fp16 < bytes_128_fp32


def test_exact_baseline_storage_reproduction():
    import json
    # Verify that audit_packed_storage matches original BEACON exactly on logged allocations
    with open("data/qwen-2.5-7b__BOSESIR__audit.json") as f:
        qwen_bose_audit = json.load(f)
    with open("data/qwen-2.5-7b__BOSESIR.json") as f:
        qwen_bose = json.load(f)

    # Extract assigned bits for SST-2
    sst2_layers = qwen_bose_audit["bosesir"]["sst2"]["per_layer"]
    assigned_bits = {}
    for l in sst2_layers:
        l_idx = l["layer_idx"]
        for p_name, b in l["assigned_bits_per_proj"].items():
            ptype = p_name.split(".")[-1]
            assigned_bits[(l_idx, ptype)] = b

    # Audit with original BEACON settings: block 128, fp32 meta, 2 core layers
    audit = audit_packed_storage(
        model_key="qwen-2.5-7b",
        assigned_bits=assigned_bits,
        block_size=128,
        meta_dtype="fp32",
        protected_core_layers=2,
        preserved_super_weights_count=0
    )

    logged_gb = qwen_bose["bosesir"]["sst2"]["weights_gb"]
    assert audit["total_packed_gb"] == pytest.approx(logged_gb, abs=1e-9)
    assert audit["total_packed_bytes"] == int(round(logged_gb * 1e9))


def test_fp16_zero_block_no_nan():
    """Verify FP16 constant/zero blocks with FP16 metadata never underflow to NaN."""
    q = SuperWeightBlockwiseQuantizer(QuantizationConfig(
        block_size=512,
        meta_dtype="fp16",
        preserve_super_weights=True,
        outlier_clip="percentile",
        clip_threshold=99.95,
    ))
    w = torch.randn(1024, 1024, dtype=torch.float16) * 0.01
    w[0, :512] = 0.0  # Constant block where b_max == b_min
    out = q.quantize_and_dequantize(w, bits=4, layer_idx=0, module_name="q_proj")
    assert out.dtype == torch.float16
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_sequential_gptq_beats_rtn_and_preserves_super_weight():
    """Verify SequentialGPTQQuantizer lowers correlated output error vs RTN and preserves SW."""
    torch.manual_seed(7)
    W = torch.randn(32, 256, dtype=torch.float16) * 0.2
    sw_r, sw_c = 5, 19
    W[sw_r, sw_c] = 75.5

    # Correlated calibration activations
    z = torch.randn(64, 1)
    X = z @ torch.randn(1, 256) + 0.2 * torch.randn(64, 256)
    H = (X.t() @ X) * (2.0 / X.shape[0])

    cfg = QuantizationConfig(block_size=128, meta_dtype="fp16", preserve_super_weights=True, outlier_clip=None)
    sw = [{"layer": 1, "module": "down_proj", "row": sw_r, "col": sw_c}]

    rtn = SuperWeightBlockwiseQuantizer(cfg)
    w_rtn = rtn.quantize_and_dequantize(W, bits=4, layer_idx=1, module_name="down_proj", super_weights=sw)

    gptq = SequentialGPTQQuantizer(cfg)
    w_gptq = gptq.quantize_matrix(W, H, bits=4, layer_idx=1, module_name="down_proj", super_weights=sw)

    assert w_gptq[sw_r, sw_c].item() == pytest.approx(75.5, rel=1e-4)
    assert not torch.isnan(w_gptq).any()

    y_ref = X.float() @ W.float().t()
    err_rtn = (y_ref - X.float() @ w_rtn.float().t()).pow(2).mean().item()
    err_gptq = (y_ref - X.float() @ w_gptq.float().t()).pow(2).mean().item()
    assert err_gptq < err_rtn, f"Expected GPTQ MSE ({err_gptq:.4f}) < RTN MSE ({err_rtn:.4f})"


def test_sequential_gptq_multi_batch_tiny_transformer():
    """Verify multi-batch GPTQ quantize_model accumulates cleanly and preserves SW."""
    from tests.test_super_weight import TinyTransformer

    torch.manual_seed(11)
    model = TinyTransformer(num_layers=2, hidden_dim=128, intermediate_dim=256)
    with torch.no_grad():
        model.layers[1].mlp.down_proj.weight[10, 20] = 95.0
    sw = [{"layer": 1, "module": "down_proj", "row": 10, "col": 20}]
    batches = [torch.randint(0, 1000, (1, 16)) for _ in range(4)]

    gptq = SequentialGPTQQuantizer(QuantizationConfig(block_size=128, meta_dtype="fp16", outlier_clip=None))
    gptq.quantize_model(model, batches, {}, super_weights=sw)
    assert model.layers[1].mlp.down_proj.weight[10, 20].item() == pytest.approx(95.0, rel=1e-4)
    for p in model.parameters():
        assert not torch.isnan(p).any()


def test_multi_gpu_device_map_and_hessian_device_selection(monkeypatch):
    """Verify multi-GPU uses balanced sharding and spills Hessians to roomy CUDA GPU before CPU."""
    from beacon_sw.packer import resolve_device_map

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device_map("cuda") == "balanced"

    # cuda:0 full (0.5 GiB free), cuda:1 roomy (10 GiB free) -> pick cuda:1 for 18944-dim down_proj
    free_map = {0: (int(0.5e9), int(15e9)), 1: (int(10.0e9), int(15e9))}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda dev=0: free_map[dev.index if isinstance(dev, torch.device) else dev],
    )
    selected = SequentialGPTQQuantizer._select_hessian_device(torch.device("cuda:0"), in_features=18944)
    assert selected == torch.device("cuda:1")

    # Both GPUs full -> CPU fallback
    tight_map = {0: (int(0.5e9), int(15e9)), 1: (int(1.0e9), int(15e9))}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda dev=0: tight_map[dev.index if isinstance(dev, torch.device) else dev],
    )
    assert SequentialGPTQQuantizer._select_hessian_device(torch.device("cuda:0"), in_features=18944) == torch.device("cpu")

    # Single GPU stays 'auto'
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_device_map("cuda") == "auto"
    assert resolve_device_map("cpu") == "cpu"


def test_matched_fp16_retention_helper(monkeypatch):
    """Verify get_sw_retention uses matched-harness FP16 when present and M0 fallback otherwise."""
    import beacon_sw.plot_results as pr

    monkeypatch.setitem(
        pr.TAB["qwen-2.5-7b"],
        ("BEACON_SW", "squad_v2"),
        (75.38, 5.764, 6.05, 15.231),
    )
    monkeypatch.setattr(
        pr,
        "load",
        lambda m, c: {"fp16_matched": {"squad_v2": 77.0}} if (m == "qwen-2.5-7b" and c == "BEACON_SW") else None,
    )
    assert pr.get_sw_retention("qwen-2.5-7b", "squad_v2") == pytest.approx(100.0 * 75.38 / 77.0, rel=1e-4)

    monkeypatch.setattr(pr, "load", lambda m, c: None)
    assert pr.get_sw_retention("qwen-2.5-7b", "squad_v2") == pytest.approx(pr.ret("qwen-2.5-7b", "BEACON_SW", "squad_v2"), rel=1e-4)
