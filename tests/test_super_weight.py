"""Unit tests for Phase 2: Super Weight detection and zero-out verification."""

import pytest
import torch
import torch.nn as nn
from beacon_sw.super_weight import (
    SuperWeightDetector,
    zero_out_super_weights,
    restore_super_weights,
    get_super_weights_for_model,
)


class TinyMLP(nn.Module):
    def __init__(self, hidden_dim=128, intermediate_dim=256):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class TinyTransformerLayer(nn.Module):
    def __init__(self, hidden_dim=128, intermediate_dim=256):
        super().__init__()
        self.mlp = TinyMLP(hidden_dim, intermediate_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size=1000, hidden_dim=128, intermediate_dim=256, num_layers=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList([
            TinyTransformerLayer(hidden_dim, intermediate_dim) for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


def test_super_weight_detection_and_extraction():
    torch.manual_seed(42)
    model = TinyTransformer(num_layers=4, hidden_dim=128, intermediate_dim=256)

    # Inject an intentional super weight into layer 1, coordinate [row=42, col=77]
    target_layer = 1
    target_row = 42
    target_col = 77
    with torch.no_grad():
        # Make the weight at [42, 77] and its driving activation prominent
        model.layers[target_layer].mlp.down_proj.weight[target_row, target_col] = 150.0
        # Also give up_proj and gate_proj strong bias toward activating col 77
        model.layers[target_layer].mlp.up_proj.weight[target_col, :] *= 5.0
        model.layers[target_layer].mlp.gate_proj.weight[target_col, :] *= 5.0

    detector = SuperWeightDetector(model)
    input_ids = torch.randint(0, 1000, (2, 32))
    detected = detector.detect(input_ids, top_k=3)

    assert len(detected) >= 1
    top_hit = detected[0]
    assert top_hit["layer"] == target_layer, f"Expected layer {target_layer}, got {top_hit['layer']}"
    assert top_hit["row"] == target_row, f"Expected row {target_row}, got {top_hit['row']}"
    assert top_hit["col"] == target_col, f"Expected col {target_col}, got {top_hit['col']}"
    assert top_hit["spike_score"] > 50.0


def test_zero_out_and_collapse_verification():
    torch.manual_seed(42)
    model = TinyTransformer(num_layers=4, hidden_dim=128, intermediate_dim=256)

    target_layer = 1
    target_row = 42
    target_col = 77
    with torch.no_grad():
        model.layers[target_layer].mlp.down_proj.weight[target_row, target_col] = 100.0

    input_ids = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        orig_logits = model(input_ids)

    # Zero out only the super weight
    coords = [{
        "layer": target_layer,
        "row": target_row,
        "col": target_col,
        "module": f"layers.{target_layer}.mlp.down_proj"
    }]
    saved = zero_out_super_weights(model, coords)

    assert model.layers[target_layer].mlp.down_proj.weight[target_row, target_col].item() == 0.0

    with torch.no_grad():
        collapsed_logits = model(input_ids)

    # Verify significant output perturbation / collapse
    diff = (collapsed_logits - orig_logits).abs().max().item()
    assert diff > 5.0, f"Expected large collapse when zeroing super weight, got max diff {diff}"

    # Verify bit-for-bit exact restoration
    restore_super_weights(model, saved)
    assert model.layers[target_layer].mlp.down_proj.weight[target_row, target_col].item() == 100.0

    with torch.no_grad():
        restored_logits = model(input_ids)

    max_restore_diff = (restored_logits - orig_logits).abs().max().item()
    assert max_restore_diff == 0.0, f"Expected exact bit-for-bit restoration, got {max_restore_diff}"


def test_reference_coordinates_lookup():
    mistral_sw = get_super_weights_for_model("mistral-7b")
    assert len(mistral_sw) >= 1
    assert mistral_sw[0]["layer"] == 1
    assert mistral_sw[0]["row"] == 2070
    assert mistral_sw[0]["col"] == 7310

    llama_sw = get_super_weights_for_model("llama-3_1-8b")
    assert len(llama_sw) >= 1
    assert llama_sw[0]["layer"] == 2
    assert llama_sw[0]["row"] == 3968
    assert llama_sw[0]["col"] == 7003
