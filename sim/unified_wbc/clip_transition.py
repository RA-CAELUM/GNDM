"""Blend optional motion references into live joint targets in radians."""

import numpy as np


def blend_reference(live, previous, clip=None, index=0, *, strength=0.25,
                    ramp=20, max_step=np.deg2rad(4.0)):
    """Apply a smooth edge envelope and a per-control-tick slew limit.

    At 50 Hz the default ramp takes 400 ms. Continue calling with clip=None
    after cancellation to return to live control without a command jump.
    """
    live, previous = np.asarray(live), np.asarray(previous)
    if live.ndim != 1 or live.shape != previous.shape:
        raise ValueError("Expected matching joint vectors")
    if not (0 <= strength <= 1 and ramp > 0 and max_step > 0):
        raise ValueError("Invalid blend settings")
    target = live
    if clip is not None:
        if clip.shape[1:] != live.shape or not 0 <= index < len(clip):
            raise ValueError("Invalid motion reference or frame")
        x = min(1., index / ramp, (len(clip) - 1 - index) / ramp)
        weight = strength * x * x * (3 - 2 * x)
        target = live + weight * (clip[index] - live)
    if not (np.isfinite(target).all() and np.isfinite(previous).all()):
        raise ValueError("Nonfinite joint command")
    return previous + np.clip(target - previous, -max_step, max_step)
