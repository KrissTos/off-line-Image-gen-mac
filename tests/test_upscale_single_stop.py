"""POST /api/upscale/single on a video honours /api/stop (it used to run to the end, ~2 s/frame)."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

import server
from pipeline import manager
from tests.test_video_upscale import _make_clip


def _client(monkeypatch, tmp_path, on_frame):
    fake = SimpleNamespace(get_available_devices=lambda: ["cpu"],
                           upscale_image=lambda im, model, dev: on_frame(im))
    monkeypatch.setattr(server, "_app", lambda: fake)
    monkeypatch.setattr(server, "_output_dir", lambda: str(tmp_path / "gallery"))
    return TestClient(server.app)


def _post(c, clip):
    return c.post("/api/upscale/single", json={
        "source": "path", "file_path": str(clip), "model_path": "m.safetensors", "scale_choice": "×2"})


def test_stop_aborts_video_upscale_and_leaves_no_output(monkeypatch, tmp_path):
    clip = tmp_path / "in.mp4"
    _make_clip(clip)
    calls = {"n": 0}

    def on_frame(im):
        calls["n"] += 1
        if calls["n"] == 2:
            manager.request_stop()
        return im.resize((im.width * 2, im.height * 2))

    r = _post(_client(monkeypatch, tmp_path, on_frame), clip)
    assert r.status_code == 409 and "stopped" in r.json()["detail"].lower()
    assert calls["n"] == 2
    assert [p.name for p in tmp_path.glob("in_*.mp4")] == []


def test_stale_stop_flag_does_not_abort_next_upscale(monkeypatch, tmp_path):
    clip = tmp_path / "in.mp4"
    _make_clip(clip)
    manager.request_stop()          # a Stop clicked earlier, nothing consumed it
    r = _post(_client(monkeypatch, tmp_path, lambda im: im.resize((im.width * 2, im.height * 2))), clip)
    assert r.status_code == 200, r.text
    assert (tmp_path / "in_128x72.mp4").exists()
