#!/usr/bin/env python3
"""Arrow-key PTY launcher for GR00T GEAR-SONIC's C++ keyboard controller.

Wraps `gear_sonic_deploy/deploy.sh --input-type keyboard sim` inside a
pseudo-terminal (PTY) and transparently translates terminal Arrow Key escape
sequences into GEAR-SONIC's planner locomotion keys — without modifying any
code in `thirdparty/GR00T-WholeBodyControl`.

Key mapping:
  Up Arrow    -> forward  ('w')
  Down Arrow  -> backward ('s')
  Left Arrow  -> steer left  ('a')
  Right Arrow -> steer right ('d')
  Shift+Left  -> strafe left  (',')
  Shift+Right -> strafe right ('.')
  ]           -> start policy
  Enter       -> toggle Planner Mode (real-time locomotion)
  1 / 2 / 3   -> slow walk / walk / run
  q / e       -> turn in place left / right
  n / p       -> cycle motion sets (Locomotion, Squat, Boxing, Styled Walk...)
  r or `      -> brake / zero momentum immediately
  o           -> emergency stop & exit
"""

from __future__ import annotations

import errno
import fcntl
import os
from pathlib import Path
import pty
import select
import signal
import struct
import sys
import termios
import tty


REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "thirdparty" / "GR00T-WholeBodyControl" / "gear_sonic_deploy"

# Escape sequence -> GEAR-SONIC keyboard_handler byte translation
ARROW_TRANSLATIONS: dict[bytes, bytes] = {
    b"\x1b[A": b"w",      # Up Arrow (normal mode)
    b"\x1bOA": b"w",      # Up Arrow (application mode)
    b"\x1b[B": b"s",      # Down Arrow
    b"\x1bOB": b"s",
    b"\x1b[D": b"a",      # Left Arrow
    b"\x1bOD": b"a",
    b"\x1b[C": b"d",      # Right Arrow
    b"\x1bOC": b"d",
    b"\x1b[1;2D": b",",   # Shift + Left Arrow -> strafe left
    b"\x1b[1;2C": b".",   # Shift + Right Arrow -> strafe right
}


def _copy_winsize(src_fd: int, dst_fd: int) -> None:
    try:
        winsize = fcntl.ioctl(src_fd, termios.TIOCGWINSZ, b"\x00" * 8)
        fcntl.ioctl(dst_fd, termios.TIOCSWINSZ, winsize)
    except OSError:
        pass


def _translate_input(buf: bytes) -> tuple[bytes, bytes]:
    """Translate arrow escape sequences in `buf`.

    Returns (bytes_to_send, remaining_incomplete_prefix).
    """
    out = bytearray()
    i = 0
    n = len(buf)
    while i < n:
        if buf[i] != 0x1B:
            out.append(buf[i])
            i += 1
            continue

        matched = False
        possible_prefix = False
        rem = buf[i:]
        for seq, replacement in ARROW_TRANSLATIONS.items():
            if rem.startswith(seq):
                out.extend(replacement)
                i += len(seq)
                matched = True
                break
            if seq.startswith(rem):
                possible_prefix = True

        if matched:
            continue
        if possible_prefix:
            # Wait briefly for remaining bytes of an escape sequence
            return bytes(out), rem

        # Unknown escape sequence or bare ESC: forward the ESC byte as-is
        out.append(buf[i])
        i += 1

    return bytes(out), b""


def main() -> int:
    print("=" * 68)
    print(" GR00T GEAR-SONIC Paintball Controller (Arrow-Key Edition)")
    print("--------------------------------------------------------------------")
    print("   1. Press `]`            -> start policy")
    print("   2. Click MuJoCo window  -> press `9` to drop G1 to the ground")
    print("   3. Back here, press Enter -> enable Planner Mode")
    print("   4. Press `2` (walk) or `3` (run), then move with ARROW KEYS:")
    print("        Up / Down          -> walk forward / backward")
    print("        Left / Right       -> steer left / right")
    print("        Shift+Left / Right -> strafe left / right (or `,` / `.`)")
    print("        q / e              -> turn in place")
    print("        n / p              -> switch styles (Squat, Boxing, etc.)")
    print("        r                  -> instant stop   |   o -> E-stop & exit")
    print("=" * 68, flush=True)

    env = os.environ.copy()
    env.setdefault("TensorRT_ROOT", "/opt/TensorRT")
    env.setdefault("onnxruntime_DIR", "/opt/onnxruntime/lib/cmake/onnxruntime")
    unitree_lib = DEPLOY_DIR / "thirdparty" / "unitree_sdk2" / "thirdparty" / "lib" / "x86_64"
    env["LD_LIBRARY_PATH"] = (
        f"{unitree_lib}:{env['TensorRT_ROOT']}/lib:/opt/onnxruntime/lib:"
        "/opt/ros/jazzy/lib:/usr/local/cuda/lib64"
    )
    env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"

    # Invoke g1_deploy_onnx_ref directly (instead of deploy.sh, which re-sources
    # setup_env.sh -> /opt/ros/jazzy/setup.bash and injects Iceoryx libddsc.so.0).
    binary = DEPLOY_DIR / "target" / "release" / "g1_deploy_onnx_ref"
    if not binary.exists():
        print(f"[ERROR] {binary} not found. Run `just setup-sim` first.", file=sys.stderr)
        return 1

    cmd = [
        str(binary),
        "lo",
        "policy/release/model_decoder.onnx",
        "reference/example/",
        "--obs-config",
        "policy/release/observation_config.yaml",
        "--encoder-file",
        "policy/release/model_encoder.onnx",
        "--planner-file",
        "planner/target_vel/V2/planner_sonic.onnx",
        "--input-type",
        "keyboard",
        "--output-type",
        "all",
        "--zmq-host",
        "localhost",
        "--disable-crc-check",
        *sys.argv[1:],
    ]

    pid, master_fd = pty.fork()
    if pid == 0:
        os.chdir(DEPLOY_DIR)
        os.execvpe(cmd[0], cmd, env)

    stdin_fd = sys.stdin.fileno()
    stdout_fd = sys.stdout.fileno()
    is_tty = os.isatty(stdin_fd)
    old_tty = None

    if is_tty:
        _copy_winsize(stdin_fd, master_fd)
        old_tty = termios.tcgetattr(stdin_fd)
        tty.setraw(stdin_fd)

        def _on_winch(_signum, _frame):
            _copy_winsize(stdin_fd, master_fd)
            try:
                os.kill(pid, signal.SIGWINCH)
            except OSError:
                pass

        signal.signal(signal.SIGWINCH, _on_winch)

    pending_esc = b""
    try:
        while True:
            rlist = [master_fd]
            if is_tty:
                rlist.append(stdin_fd)
            timeout = 0.03 if pending_esc else None
            try:
                ready, _, _ = select.select(rlist, [], [], timeout)
            except InterruptedError:
                continue

            # Flush a bare ESC if no trailing arrow sequence arrived within 30ms
            if not ready and pending_esc:
                os.write(master_fd, pending_esc)
                pending_esc = b""
                continue

            if master_fd in ready:
                try:
                    data = os.read(master_fd, 4096)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
                if not data:
                    break
                os.write(stdout_fd, data)

            if stdin_fd in ready:
                raw = os.read(stdin_fd, 64)
                if not raw:
                    break
                # Allow Ctrl-C to terminate the child cleanly
                if b"\x03" in raw:
                    os.write(master_fd, b"\x03")
                    continue
                to_send, pending_esc = _translate_input(pending_esc + raw)
                if to_send:
                    os.write(master_fd, to_send)
    finally:
        if old_tty is not None:
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)
        try:
            os.close(master_fd)
        except OSError:
            pass
        _, status = os.waitpid(pid, 0)
        return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    raise SystemExit(main())
