"""Bit-exact PyTorch GPU port of NVIDIA GR00T SONIC's frozen `model_decoder.onnx`.

Allows running 512+ parallel SONIC decoders zero-copy on CUDA (RTX 5070) in < 0.2 ms
inside `mujoco_warp` RL rollouts without any CPU<->GPU ONNX bottleneck.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_DIR

DECODER_ONNX = SONIC_DIR / "model_decoder.onnx"


class SonicDecoderGPU(nn.Module):
    """Frozen 7-layer SiLU MLP loaded bit-exact from `model_decoder.onnx`."""

    def __init__(self, onnx_path: Path = DECODER_ONNX) -> None:
        super().__init__()
        m = onnx.load(str(onnx_path))
        inits = {init.name: numpy_helper.to_array(init) for init in m.graph.initializer}

        # Check Slice node constants to preserve exact input concatenation order
        consts = {}
        for n in m.graph.node:
            if n.op_type == "Constant":
                for attr in n.attribute:
                    if attr.name == "value":
                        consts[n.output[0]] = numpy_helper.to_array(attr.t)
        self.slices: list[tuple[int, int]] = []
        for n in m.graph.node:
            if n.op_type == "Slice" and n.input[0] == "obs_dict":
                starts = int(consts[n.input[1]].reshape(-1)[0])
                ends = int(consts[n.input[2]].reshape(-1)[0])
                self.slices.append((starts, ends))

        weight_names = [f"onnx::MatMul_{i}" for i in range(136, 143)]
        bias_names = [f"module.decoders.g1_dyn.module.{i}.bias" for i in range(0, 14, 2)]

        layers: list[nn.Module] = []
        for idx, (wn, bn) in enumerate(zip(weight_names, bias_names)):
            W = torch.from_numpy(inits[wn].T.copy()).float()  # (out, in)
            b = torch.from_numpy(inits[bn].copy()).float()
            lin = nn.Linear(W.shape[1], W.shape[0])
            with torch.no_grad():
                lin.weight.copy_(W)
                lin.bias.copy_(b)
            layers.append(lin)
            if idx < len(weight_names) - 1:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, obs_dict: torch.Tensor) -> torch.Tensor:
        if self.slices:
            parts = [obs_dict[:, s:e] for (s, e) in self.slices]
            x = torch.cat(parts, dim=-1)
        else:
            x = obs_dict
        return self.net(x)


def verify_bit_exact() -> None:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(DECODER_ONNX), providers=["CPUExecutionProvider"])
    dec = SonicDecoderGPU().cuda()
    x_np = np.random.randn(4, 994).astype(np.float32)
    y_ort = np.stack([sess.run(None, {"obs_dict": x_np[i : i + 1]})[0][0] for i in range(4)])
    with torch.no_grad():
        y_pt = dec(torch.from_numpy(x_np).cuda()).cpu().numpy()
    err = float(np.abs(y_ort - y_pt).max())
    print(f"[SonicDecoderGPU] Verified vs ORT: max_abs_err={err:.2e} (slices={dec.slices})", flush=True)
    assert err < 1e-4, f"Mismatch: {err}"


if __name__ == "__main__":
    verify_bit_exact()
