"""Reproduce or verify the H4E WiSE-FT checkpoint without starting MineRL."""
import argparse
from pathlib import Path

import torch


PARENTS = ["checkpoints/bc_v9_wood_tools_r3s1_h4e.pt", "runs/dapg_v9_h4e_safe/best.pt"]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def mix(a, b, alpha):
    if not 0 <= alpha <= 1 or a["config"] != b["config"]:
        raise ValueError("Check alpha and network configuration")
    left, right = a["state_dict"], b["state_dict"]
    if left.keys() != right.keys():
        raise ValueError("Parameter names differ")
    result = {}
    for k, x in left.items():
        y = right[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Incompatible tensors: {k}")
        result[k] = (((1 - alpha) * x.float() + alpha * y.float()).to(x.dtype)
                     if x.is_floating_point() else x.clone())
        if not torch.isfinite(result[k]).all():
            raise ValueError(f"Invalid value: {k}")
    return {"config": a["config"], "state_dict": result,
            "extra": {"method": "WiSE-FT", "alpha": alpha, "parents": PARENTS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.85)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify", type=Path)
    target.add_argument("--out", type=Path)
    args = parser.parse_args()
    ckpt = mix(*map(load, PARENTS), args.alpha)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            torch.save(ckpt, stream)
    saved = load(args.verify or args.out)
    actual, expected = saved["state_dict"], ckpt["state_dict"]
    if (actual.keys() != expected.keys() or saved["config"] != ckpt["config"]
            or saved["extra"] != ckpt["extra"]):
        raise ValueError("Checkpoint structure or provenance mismatch")
    for key, value in expected.items():
        if actual[key].dtype != value.dtype or not torch.equal(actual[key], value):
            raise ValueError(f"Mismatch: {key}")
    print(f"Verified alpha={args.alpha}, {len(actual)} tensors")


if __name__ == "__main__":
    main()
