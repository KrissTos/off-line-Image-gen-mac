"""Upscale a video: ffmpeg frames -> per-frame image upscaler -> resize -> ffmpeg mp4.

The upscaler is injected (`app.upscale_image` in the server) so this module has no torch
dependency. A light `hqdn3d` temporal denoise on the encode pass pulls the frame-to-frame
shimmer a per-frame upscaler adds back to plain-resize level (measured on LTX output:
4.04 -> 3.44 vs 3.16 for a plain Lanczos resize).
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from PIL import Image

DENOISE = "hqdn3d=1.5:1.5:6:6"


class UpscaleStopped(Exception):
    pass


def target_size(w: int, h: int, scale: int) -> tuple[int, int]:
    """Output size for yuv420p: width and height rounded down to even."""
    return (w * scale) // 2 * 2, (h * scale) // 2 * 2


def _run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr.strip()[-300:]}")
    return p.stdout


def upscale_video(src, dst, upscale_frame: Callable[[Image.Image], Image.Image], scale: int,
                  should_stop: Callable[[], bool] | None = None,
                  on_progress: Callable[[int, int], None] | None = None) -> tuple[int, int]:
    """Write `dst` = `src` upscaled `scale`x (the upscaler may be x4: its output is resized).

    Returns the output (width, height). Raises UpscaleStopped (no `dst` left) if
    `should_stop()` turns true between frames.
    """
    src, dst = Path(src), Path(dst)
    probe = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                  "-show_entries", "stream=width,height,r_frame_rate",
                  "-of", "csv=p=0", str(src)]).strip().split(",")
    w, h, fps = int(probe[0]), int(probe[1]), probe[2]
    out_w, out_h = target_size(w, h, scale)
    tmp = Path(tempfile.mkdtemp(prefix="vidup_"))
    try:
        (tmp / "in").mkdir()
        (tmp / "out").mkdir()
        _run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), str(tmp / "in" / "%05d.png")])
        frames = sorted((tmp / "in").glob("*.png"))
        if not frames:
            raise RuntimeError("no frames decoded")
        for i, f in enumerate(frames, start=1):
            if should_stop and should_stop():
                raise UpscaleStopped()
            with Image.open(f) as im:
                up = upscale_frame(im.convert("RGB"))
            if up.size != (out_w, out_h):
                up = up.resize((out_w, out_h), Image.LANCZOS)
            up.save(tmp / "out" / f.name)
            if on_progress:
                on_progress(i, len(frames))
        part = tmp / "result.mp4"
        _run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", fps,
              "-i", str(tmp / "out" / "%05d.png"), "-vf", DENOISE,
              "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(part)])
        shutil.move(str(part), dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_w, out_h
