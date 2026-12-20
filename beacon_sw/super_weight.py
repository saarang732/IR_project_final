"""Super Weight Detection and Verification Module.

Based on Yu et al., 'The Super Weight in Large Language Models' (Apple / ICML 2024).
Provides single-forward-pass detection via PyTorch forward hooks on mlp.down_proj,
mapping extreme activation spikes (super activations) back to exact scalar
weight coordinates (layer_idx, row, col), and sanity-check verification for model collapse.
"""

import json
import os
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any


# Pre-computed reference coordinates from Yu et al. / LLMSuperWeight repository
REFERENCE_SUPER_WEIGHTS = {
    "mistralai/Mistral-7B-v0.1": [
        {"layer": 1, "row": 2070, "col": 7310, "module": "model.layers.1.mlp.down_proj"}
    ],
    "mistralai/Mistral-7B-Instruct-v0.1": [
        {"layer": 1, "row": 2070, "col": 7310, "module": "model.layers.1.mlp.down_proj"}
    ],
    "mistral-7b": [
        {"layer": 1, "row": 2070, "col": 7310, "module": "model.layers.1.mlp.down_proj"}
    ],
    "meta-llama/Meta-Llama-3.1-8B-Instruct": [
        {"layer": 1, "row": 788, "col": 2427, "module": "model.layers.1.mlp.down_proj"},
        {"layer": 0, "row": 805, "col": 491, "module": "model.layers.0.mlp.down_proj"},
    ],
    "llama-3_1-8b": [
        {"layer": 1, "row": 788, "col": 2427, "module": "model.layers.1.mlp.down_proj"},
        {"layer": 0, "row": 805, "col": 491, "module": "model.layers.0.mlp.down_proj"},
    ],
    "Qwen/Qwen2.5-7B-Instruct": [
        {"layer": 26, "row": 458, "col": 5891, "module": "model.layers.26.mlp.down_proj"},
        {"layer": 3, "row": 458, "col": 16645, "module": "model.layers.3.mlp.down_proj"},
    ],
    "qwen-2.5-7b": [
        {"layer": 26, "row": 458, "col": 5891, "module": "model.layers.26.mlp.down_proj"},
        {"layer": 3, "row": 458, "col": 16645, "module": "model.layers.3.mlp.down_proj"},
    ]
}


class SuperWeightDetector:
    """Detects super weights in transformer models via a single forward pass."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.hooks = []
        self.activations: Dict[str, Dict[str, torch.Tensor]] = {}

    def _find_down_proj_modules(self) -> List[Tuple[str, int, nn.Module]]:
        """Locates all down_proj modules and their layer indices."""
        targets = []
        for name, module in self.model.named_modules():
            # Match standard HuggingFace architectures: e.g. model.layers.1.mlp.down_proj
            # or synthetic models with down_proj linear layers
            if isinstance(module, nn.Linear) and (name.endswith("down_proj") or "down_proj" in name):
                # Extract layer index from name
                parts = name.split(".")
                layer_idx = 0
                for i, p in enumerate(parts):
                    if p in ("layers", "layer", "blocks", "block", "h") and i + 1 < len(parts):
                        try:
                            layer_idx = int(parts[i + 1])
                            break
                        except ValueError:
                            pass
                targets.append((name, layer_idx, module))
        return targets

    def register_hooks(self):
        """Attaches forward hooks to record input and output activation peak magnitudes."""
        self.remove_hooks()
        self.activations.clear()
        modules = self._find_down_proj_modules()

        for name, layer_idx, mod in modules:
            self.activations[name] = {
                "layer_idx": layer_idx,
                "module": mod,
                "max_input": None,
                "max_output": None,
            }

            def make_hook(n=name):
                def hook_fn(module, args, output):
                    # args[0] is the input activation to down_proj: [batch, seq, in_features]
                    # output is the output activation from down_proj: [batch, seq, out_features]
                    inp = args[0].detach()
                    out = output.detach()

                    # Collapse batch and seq dimensions to get max absolute activation per feature
                    if inp.dim() >= 2:
                        max_in = inp.abs().reshape(-1, inp.shape[-1]).amax(dim=0).cpu()
                    else:
                        max_in = inp.abs().cpu()

                    if out.dim() >= 2:
                        max_out = out.abs().reshape(-1, out.shape[-1]).amax(dim=0).cpu()
                    else:
                        max_out = out.abs().cpu()

                    self.activations[n]["max_input"] = max_in
                    self.activations[n]["max_output"] = max_out

                return hook_fn

            h = mod.register_forward_hook(make_hook(name))
            self.hooks.append(h)

    def remove_hooks(self):
        """Removes all registered hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    @torch.no_grad()
    def detect(self, input_ids: torch.Tensor, top_k: int = 1) -> List[Dict[str, Any]]:
        """Runs a single forward pass and returns detected super weight coordinates.
        
        Returns a list of dicts:
        [{
            'layer': layer_idx,
            'module': module_name,
            'row': output_channel_index,
            'col': input_channel_index,
            'weight_value': scalar_val,
            'input_spike': float,
            'output_spike': float,
            'spike_score': float,
            'input_ratio_over_median': float,
            'output_ratio_over_median': float,
        }]
        """
        self.register_hooks()
        try:
            # Single forward pass
            _ = self.model(input_ids)
        finally:
            self.remove_hooks()

        candidates = []
        for name, data in self.activations.items():
            max_in = data["max_input"]
            max_out = data["max_output"]
            if max_in is None or max_out is None:
                continue

            # Identify input peak (col) and output peak (row)
            col = int(torch.argmax(max_in).item())
            row = int(torch.argmax(max_out).item())

            in_val = float(max_in[col].item())
            out_val = float(max_out[row].item())

            in_median = float(torch.median(max_in).item()) + 1e-8
            out_median = float(torch.median(max_out).item()) + 1e-8

            in_ratio = in_val / in_median
            out_ratio = out_val / out_median

            # Multiplicative spike score
            score = in_ratio * out_ratio

            mod = data["module"]
            if getattr(mod.weight, "is_meta", False):
                w_val = 0.0
            else:
                w_val = float(mod.weight[row, col].item())

            candidates.append({
                "layer": data["layer_idx"],
                "module": name,
                "row": row,
                "col": col,
                "weight_value": w_val,
                "input_spike": in_val,
                "output_spike": out_val,
                "spike_score": score,
                "input_ratio_over_median": in_ratio,
                "output_ratio_over_median": out_ratio,
            })

        # Sort descending by spike score
        candidates.sort(key=lambda x: x["spike_score"], reverse=True)
        return candidates[:top_k]


def get_super_weights_for_model(
    model_key_or_name: str,
    model: Optional[nn.Module] = None,
    input_ids: Optional[torch.Tensor] = None,
    top_k: int = 1
) -> List[Dict[str, Any]]:
    """Retrieves super weights: either via dynamic hook detection or pre-computed coordinates."""
    # If dynamic model and input_ids provided, run detector
    if model is not None and input_ids is not None:
        detector = SuperWeightDetector(model)
        detected = detector.detect(input_ids, top_k=top_k)
        if detected:
            return detected

    # Fallback to reference table
    norm_key = model_key_or_name.lower().replace("_", "-")
    for k, v in REFERENCE_SUPER_WEIGHTS.items():
        if k.lower().replace("_", "-") == norm_key or norm_key in k.lower():
            return v[:top_k]

    return []


def zero_out_super_weights(model: nn.Module, coordinates: List[Dict[str, Any]]) -> Dict[str, float]:
    """Zeros out ONLY the specified super weight coordinates. Returns original scalar values."""
    saved_weights = {}
    named_mods = dict(model.named_modules())

    for coord in coordinates:
        mod_name = coord.get("module")
        layer_idx = coord.get("layer")
        row = coord["row"]
        col = coord["col"]

        target_mod = None
        if mod_name and mod_name in named_mods:
            target_mod = named_mods[mod_name]
        else:
            # Fallback search by layer index and down_proj
            for nm, mod in named_mods.items():
                if f"layers.{layer_idx}." in nm and "down_proj" in nm and isinstance(mod, nn.Linear):
                    target_mod = mod
                    mod_name = nm
                    break

        if target_mod is not None:
            key = f"{mod_name}[{row},{col}]"
            if not getattr(target_mod.weight, "is_meta", False):
                saved_weights[key] = float(target_mod.weight.data[row, col].item())
                target_mod.weight.data[row, col] = 0.0

    return saved_weights


def restore_super_weights(model: nn.Module, saved_weights: Dict[str, float]):
    """Restores zeroed-out super weights to their original values."""
    named_mods = dict(model.named_modules())
    for key, val in saved_weights.items():
        # Parse module name and coords: "mod_name[row,col]"
        mod_name, coords = key.split("[")
        coords = coords.rstrip("]")
        row, col = map(int, coords.split(","))

        if mod_name in named_mods:
            named_mods[mod_name].weight.data[row, col] = val


def save_super_weights_config(output_path: str, super_weights_dict: Dict[str, List[Dict[str, Any]]]):
    """Saves detected coordinates per model to JSON config."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(super_weights_dict, f, indent=2)


def load_super_weights_config(input_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Loads super weights configuration from JSON."""
    if not os.path.exists(input_path):
        return {}
    with open(input_path) as f:
        return json.load(f)
