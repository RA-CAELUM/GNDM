#!/usr/bin/env python3
"""Policy registry: pin exported policies (sha256 + I/O dims) and publish immutable soldier stacks.

The ONNX files are git-ignored and move between machines with scripts/sync_artifacts.sh; the registry
(policies/registry.yaml, tracked in git) is what tells every machine *which bytes* a name means. A commander /
behaviour run pins a stack name (e.g. soldier-2026-12-17) and keeps training against exactly that soldier while
the soldier machine keeps improving and publishes new stacks.

usage:
  policy_registry.py register NAME [--path P] [--role combat|general|kick|getup|palm|other] [--source-run R] [--notes N]
  policy_registry.py stack NAME --config sim/configs/stacks/X.yaml [--notes N]   # policies read from the config
  policy_registry.py verify [--stack NAME]       # files present + hashes match (exit 1 on any problem)
  policy_registry.py list
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "policies" / "registry.yaml"
CKPT_KEYS = {"checkpoint_path": "combat", "athletic_checkpoint_path": "general", "kick_checkpoint_path": "kick",
             "getup_checkpoint_path": "getup", "palm_push_checkpoint_path": "palm"}


def _load() -> dict:
    if REG.exists():
        return yaml.safe_load(REG.read_text()) or {}
    return {}


def _save(reg: dict) -> None:
    head = ("# Policy registry (managed by scripts/policy_registry.py). ONNX files are git-ignored: fetch them with\n"
            "# scripts/sync_artifacts.sh pull <remote> policies, then scripts/policy_registry.py verify.\n"
            "# Stacks are immutable: publish a new one instead of editing.\n")
    REG.write_text(head + yaml.safe_dump(reg, sort_keys=False, width=120))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dims(p: Path) -> tuple[int | None, int | None]:
    try:
        import onnx  # noqa: PLC0415

        m = onnx.load(str(p), load_external_data=False)

        def d(v):
            dims = v.type.tensor_type.shape.dim
            return int(dims[-1].dim_value) if dims and dims[-1].dim_value else None

        return d(m.graph.input[0]), d(m.graph.output[0])
    except Exception:  # onnx not installed or exotic graph: dims are informational only
        return None, None


def _name_for(path: str) -> str:
    return Path(path).parent.name


def cmd_register(a) -> int:
    reg = _load()
    pols = reg.setdefault("policies", {})
    path = a.path or f"policies/checkpoints/{a.name}/policy.onnx"
    p = ROOT / path
    if not p.exists():
        print(f"[registry] missing {path}")
        return 1
    sha = _sha(p)
    old = pols.get(a.name)
    if old and old.get("sha256") != sha:
        print(f"[registry] {a.name} already registered with a different hash; register under a new name")
        return 1
    obs, act = _dims(p)
    pols[a.name] = {
        "path": path, "sha256": sha, "role": a.role, "obs_dim": obs, "act_dim": act,
        "source_run": a.source_run or (old or {}).get("source_run"), "host": os.environ.get("GNDM_HOST_TAG", ""),
        "registered": (old or {}).get("registered") or _dt.date.today().isoformat(), "notes": a.notes or "",
    }
    _save(reg)
    print(f"[registry] {a.name}: {path} sha256 {sha[:12]} obs {obs} act {act}")
    return 0


def cmd_stack(a) -> int:
    reg = _load()
    stacks = reg.setdefault("stacks", {})
    if a.name in stacks:
        print(f"[registry] stack {a.name} exists (immutable); publish a new name")
        return 1
    cfg_path = ROOT / a.config
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    members = {}
    for key, role in CKPT_KEYS.items():
        if key in cfg or role in ("combat", "getup"):
            path = cfg.get(key, "policies/checkpoints/gndm_getup/policy.onnx" if role == "getup" else None)
            if path is None:
                continue
            name = _name_for(path)
            if name not in reg.get("policies", {}):
                rc = cmd_register(argparse.Namespace(name=name, path=path, role=role, source_run=None, notes=""))
                if rc:
                    return rc
                reg = _load()
            members[role] = name
    stacks = reg.setdefault("stacks", {})
    stacks[a.name] = {"config": a.config, "config_sha256": _sha(cfg_path), "policies": members,
                      "published": _dt.date.today().isoformat(), "host": os.environ.get("GNDM_HOST_TAG", ""),
                      "notes": a.notes or ""}
    _save(reg)
    print(f"[registry] stack {a.name}: {members}")
    return 0


def cmd_verify(a) -> int:
    reg = _load()
    pols = reg.get("policies", {})
    names = list(pols)
    bad = 0
    if a.stack:
        st = reg.get("stacks", {}).get(a.stack)
        if st is None:
            print(f"[registry] unknown stack {a.stack}")
            return 1
        names = list(st["policies"].values())
        c = ROOT / st["config"]
        if not c.exists() or _sha(c) != st["config_sha256"]:
            print(f"  BAD  stack config {st['config']} missing or modified (stacks are immutable)")
            bad += 1
    for n in names:
        e = pols.get(n)
        p = ROOT / e["path"] if e else None
        if e is None:
            print(f"  BAD  {n}: not registered")
            bad += 1
        elif not p.exists():
            print(f"  MISS {n}: {e['path']} (pull with scripts/sync_artifacts.sh)")
            bad += 1
        elif _sha(p) != e["sha256"]:
            print(f"  BAD  {n}: {e['path']} hash differs from registry")
            bad += 1
        else:
            print(f"  ok   {n}")
    print(f"[registry] {'OK' if bad == 0 else f'{bad} problem(s)'}")
    return 1 if bad else 0


def cmd_list(_a) -> int:
    reg = _load()
    for n, e in reg.get("policies", {}).items():
        print(f"policy {n:28s} {e.get('role', ''):8s} obs {e.get('obs_dim')} act {e.get('act_dim')}  {e['path']}")
    for n, s in reg.get("stacks", {}).items():
        print(f"stack  {n:28s} {s['policies']}  ({s['config']})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("name")
    r.add_argument("--path")
    r.add_argument("--role", default="other")
    r.add_argument("--source-run")
    r.add_argument("--notes")
    s = sub.add_parser("stack")
    s.add_argument("name")
    s.add_argument("--config", required=True)
    s.add_argument("--notes")
    v = sub.add_parser("verify")
    v.add_argument("--stack")
    sub.add_parser("list")
    a = ap.parse_args()
    return {"register": cmd_register, "stack": cmd_stack, "verify": cmd_verify, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
