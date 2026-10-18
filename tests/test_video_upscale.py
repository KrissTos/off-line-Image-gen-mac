"""Video upscale: frames -> per-frame upscaler -> resize -> mp4 (core/video_upscale.py)."""
import json
import subprocess

import pytest
from PIL import Image


def _make_clip(path, w=64, h=36, frames=6, fps=12):
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"testsrc=size={w}x{h}:rate={fps}", "-frames:v", str(frames),
         "-pix_fmt", "yuv420p", str(path)], check=True)


def _probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate",
         "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_frames"]), s["r_frame_rate"]


def test_target_size_is_even():
    from core.video_upscale import target_size
    assert target_size(832, 480, 2) == (1664, 960)
    assert target_size(833, 481, 3) == (2498, 1442)        # odd source: yuv420p needs even dims


def test_upscale_video_keeps_frames_and_fps(tmp_path):
    from core.video_upscale import upscale_video
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    _make_clip(src)
    seen = []

    def fake_upscaler(img: Image.Image) -> Image.Image:     # model-style x4
        return img.resize((img.width * 4, img.height * 4))

    upscale_video(src, dst, fake_upscaler, scale=2, on_progress=lambda i, n: seen.append((i, n)))
    assert _probe(dst) == (128, 72, 6, "12/1")
    assert seen[-1] == (6, 6) and len(seen) == 6


def test_upscale_video_stop_leaves_no_output(tmp_path):
    from core.video_upscale import UpscaleStopped, upscale_video
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    _make_clip(src)
    calls = {"n": 0}

    def stop_after_two():
        calls["n"] += 1
        return calls["n"] > 2

    with pytest.raises(UpscaleStopped):
        upscale_video(src, dst, lambda im: im.resize((im.width * 4, im.height * 4)),
                      scale=2, should_stop=stop_after_two)
    assert not dst.exists()


def test_upscale_video_bad_input_raises(tmp_path):
    from core.video_upscale import upscale_video
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError):
        upscale_video(bad, tmp_path / "o.mp4", lambda im: im, scale=2)
