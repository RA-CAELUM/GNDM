#!/usr/bin/env python3
"""Convert any COMBAT (unified 292->12) RSL-RL checkpoint `model_<iter>.pt` into a deployable ONNX.

Reuses the exact graph + deployment metadata of a template ONNX exported by mjlab for the same
architecture (default: the shipped v0 `policies/checkpoints/gndm_unified/policy.onnx`) and only swaps
the learned tensors (observation normaliser + actor MLP), like `export_kick_progression_onnx.py`.

Run in the training venv:
    LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/export_ckpt_onnx.py \
        training/logs/rsl_rl/gndm_g1_paintball_decoupled_v2/<run>/model_15600.pt --out /tmp/v2_15600.onnx
    # self-test: re-exporting v0 model_14000.pt must reproduce the shipped v0 policy.onnx
    ... export_ckpt_onnx.py --self-test
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def export(pt_path: Path, out_path: Path, template, norm_eps: float = 0.0) -> None:
    """Swap actor MLP + obs-normaliser tensors of `template` with those of `pt_path` (mjlab export layout:
    `Sub(obs, mean) -> Div(std + eps)`). Current mjlab exports use eps = 0.01 (pass --norm-eps 0.01); the shipped
    v0 template used none. A zero std (an observation that never changed in training) with eps = 0 would divide
    by zero, so that is refused."""
    import onnx  # noqa: F401
    import torch
    from onnx import numpy_helper

    model = onnx.ModelProto()
    model.CopyFrom(template)
    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    tens = {k: v.detach().cpu().numpy() for k, v in sd.items() if k.startswith("mlp.")}
    sub_mean = {n.input[1] for n in model.graph.node if n.op_type == "Sub" and n.input[0] == "obs"}
    div_std = {n.input[1] for n in model.graph.node if n.op_type == "Div"}
    n_rep = 0
    for init in model.graph.initializer:
        if init.name in tens:
            new = tens[init.name]
        elif init.name in sub_mean or init.name == "obs_normalizer._mean":
            new = sd["obs_normalizer._mean"].cpu().numpy()
        elif init.name in div_std:
            std = sd["obs_normalizer._std"].cpu().numpy()
            if norm_eps <= 0 and (std <= 0).any():
                raise RuntimeError(f"{int((std <= 0).sum())} observation(s) have zero std; pass --norm-eps 0.01 "
                                   "(the mjlab export convention) or the policy divides by zero")
            new = std + norm_eps
        else:
            continue
        dt = numpy_helper.to_array(init).dtype
        init.CopyFrom(numpy_helper.from_array(new.astype(dt).reshape(tuple(init.dims)), init.name))
        n_rep += 1
    if n_rep < 10:
        raise RuntimeError(f"only {n_rep} tensors replaced - template layout mismatch")
    meta = {p.key: p for p in model.metadata_props}
    if "run_path" in meta:
        meta["run_path"].value = str(pt_path)
    p = model.metadata_props.add()
    p.key, p.value = "training_iteration", str(int(ck.get("iter", -1)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))

TEMPLATE = REPO_ROOT / "policies" / "checkpoints" / "gndm_unified" / "policy.onnx"
V0_PT = REPO_ROOT / "training" / "logs" / "rsl_rl" / "gndm_g1_paintball_decoupled" / "2026-12-14_03-48-54" / "model_14000.pt"


def main() -> int:
    import onnx
    from onnx import numpy_helper

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, nargs="?")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--template", type=Path, default=TEMPLATE)
    ap.add_argument("--norm-eps", type=float, default=0.0,
                    help="added to the normaliser std (mjlab exports use 0.01)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    template = onnx.load(str(args.template))

    if args.self_test:
        out = Path("/tmp/gndm_export_selftest.onnx")
        export(V0_PT, out, template)
        a = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(out)).graph.initializer}
        b = {i.name: numpy_helper.to_array(i) for i in template.graph.initializer}
        err = max(float(np.max(np.abs(a[k] - b[k]))) for k in b)
        print(f"[export_ckpt_onnx] v0 re-export vs shipped policy.onnx max |diff| = {err:.3e}")
        return 0 if err < 1e-5 else 1

    if args.checkpoint is None:
        ap.error("checkpoint required")
    ck = args.checkpoint.resolve()
    out = args.out or ck.with_suffix(".onnx")
    export(ck, out, template, norm_eps=args.norm_eps)
    print(f"[export_ckpt_onnx] {ck} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
