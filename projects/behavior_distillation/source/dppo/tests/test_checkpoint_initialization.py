#!/usr/bin/env python3
"""Verify that the distillation config initializes from the visual EMA weights."""

import argparse
import math

import hydra
from omegaconf import OmegaConf
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="/home/yrz/dual_rgb_dp_distill/dual_rgb_distill.yaml",
    )
    args = parser.parse_args()

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    cfg = OmegaConf.load(args.config)
    cfg.device = "cpu"
    cfg.model.device = "cpu"

    model = hydra.utils.instantiate(cfg.model)
    checkpoint = torch.load(
        cfg.model.network_path, map_location="cpu", weights_only=True
    )
    expected = checkpoint["ema"]
    actual = model.state_dict()

    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    if missing or unexpected:
        raise AssertionError(
            f"state-dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    max_abs_diff = 0.0
    for key, expected_value in expected.items():
        difference = (actual[key].cpu() - expected_value.cpu()).abs().max().item()
        max_abs_diff = max(max_abs_diff, difference)
    if max_abs_diff != 0.0:
        raise AssertionError(f"EMA initialization differs by {max_abs_diff}")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        "VISUAL_EMA_INITIALIZATION_OK "
        f"epoch={checkpoint['epoch']} tensors={len(expected)} "
        f"parameters={parameter_count} max_abs_diff={max_abs_diff}"
    )


if __name__ == "__main__":
    main()
