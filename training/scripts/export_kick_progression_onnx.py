#!/usr/bin/env python3
"""Export intermediate General Soldier KICK checkpoints (`model_<iter>.pt`) to deployable ONNX.

Used by the training-progression GIF (`sim/runners/capture_gifs.py --only training_progression`):
every intermediate RSL-RL checkpoint is converted into an ONNX file with the *exact* graph and
deployment metadata (joint order, PD gains, action scale, observation layout) of the final exported
kick skill, with only the learned tensors (observation normaliser + actor MLP) replaced by the
checkpoint's own values. That lets the MuJoCo deployment stack (`StairPolicyRouter`) roll out any
training iteration unchanged.

Sanity check: re-exporting the final checkpoint must reproduce the shipped
`policies/checkpoints/gndm_soldier_kick/policy.onnx` weights (all initializer tensors, max |diff| <= 1e-6;
the files differ only in metadata: `training_iteration` added, `run_path` = full checkpoint path). Verified at the end.

Run in the training venv (needs torch + onnx):
    LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/export_kick_progression_onnx.py \
        --iters 0 100 200 1700 2899
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
KICK_LOG_ROOT = REPO_ROOT / "training" / "logs" / "rsl_rl" / "gndm_g1_soldier_kick"
TEMPLATE_ONNX = REPO_ROOT / "policies" / "checkpoints" / "gndm_soldier_kick" / "policy.onnx"
DEFAULT_OUT = KICK_LOG_ROOT / "progression_onnx"
NORM_EPS = 1e-2
RUN_DIRS = ("2026-12-14_19-06-53_kick_v2", "2026-12-14_19-32-05_kick_v3_robust")


def find_checkpoint(it: int) -> Path:
    # Prefer the later (stage-2) run for overlapping iterations except the stage-1 end point
    hits = [KICK_LOG_ROOT / r / f"model_{it}.pt" for r in RUN_DIRS]
    hits = [h for h in hits if h.exists()]
    if not hits:
        raise FileNotFoundError(f"No kick checkpoint model_{it}.pt under {KICK_LOG_ROOT}")
    return hits[0]


def actor_tensors(pt_path: Path) -> dict[str, np.ndarray]:
    import torch

    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    out = {k: v.detach().cpu().numpy() for k, v in sd.items() if k.startswith("mlp.")}
    out["obs_normalizer._mean"] = sd["obs_normalizer._mean"].cpu().numpy()
    out["__std__"] = sd["obs_normalizer._std"].cpu().numpy()
    out["__iter__"] = np.array(int(ck.get("iter", -1)))
    return out


def export(pt_path: Path, out_path: Path, template) -> dict[str, float]:
    import onnx
    from onnx import numpy_helper

    model = onnx.ModelProto()
    model.CopyFrom(template)
    tens = actor_tensors(pt_path)
    # The single non-named [1, obs] initializer feeding Div is the normaliser std + eps (rsl_rl EmpiricalNormalization
    # exports `(x - mean) / (std + eps)` with eps = 1e-2)
    div_inputs = {n.input[1] for n in model.graph.node if n.op_type == "Div"}
    replaced = {}
    for init in model.graph.initializer:
        if init.name in tens:
            new = tens[init.name].astype(numpy_helper.to_array(init).dtype)
        elif init.name in div_inputs:
            tmpl_std = numpy_helper.to_array(init)
            new = (tens["__std__"] + NORM_EPS).astype(tmpl_std.dtype)
        else:
            continue
        init.CopyFrom(numpy_helper.from_array(new.reshape(tuple(init.dims)), init.name))
        replaced[init.name] = float(np.abs(new).mean())
    meta = {p.key: p for p in model.metadata_props}
    if "run_path" in meta:
        meta["run_path"].value = str(pt_path.relative_to(REPO_ROOT))
    p = model.metadata_props.add()
    p.key, p.value = "training_iteration", str(int(tens["__iter__"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return replaced


def main() -> int:
    import onnx
    from onnx import numpy_helper

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, nargs="+", default=[0, 100, 200, 1700, 2899])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    template = onnx.load(str(TEMPLATE_ONNX))
    for it in args.iters:
        src = find_checkpoint(it)
        dst = args.out_dir / f"kick_iter_{it:04d}.onnx"
        export(src, dst, template)
        print(f"[export_kick_progression] {src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)}")

    # Verify the converter against the shipped final policy (same tensors <=> faithful conversion)
    final_it = max(args.iters)
    final = args.out_dir / f"kick_iter_{final_it:04d}.onnx"
    if final_it == 2899:
        a = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(final)).graph.initializer}
        b = {i.name: numpy_helper.to_array(i) for i in template.graph.initializer}
        err = max(float(np.max(np.abs(a[k] - b[k]))) for k in b)
        print(f"[export_kick_progression] final re-export vs shipped policy.onnx max |diff| = {err:.3e}")
        if err > 1e-6:
            raise SystemExit("converter mismatch vs shipped policy.onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
