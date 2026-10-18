"""POST /api/depth-map `filename` (legacy) resolves inside run folders and stays under the output dir."""
from fastapi.testclient import TestClient

import server


def _client(monkeypatch, tmp_path, seen):
    out = tmp_path / "gallery"
    (out / "261018-120000_run" / "outputs").mkdir(parents=True)
    (out / "261018-120000_run" / "outputs" / "a.png").write_bytes(b"x")
    monkeypatch.setattr(server, "_output_dir", lambda: str(out))
    monkeypatch.setattr(server, "_run_depth_map", lambda path, repo: seen.append(path) or b"png")
    return TestClient(server.app)


def test_filename_inside_a_run_folder_is_found(monkeypatch, tmp_path):
    seen = []
    r = _client(monkeypatch, tmp_path, seen).post(
        "/api/depth-map", json={"filename": "261018-120000_run/outputs/a.png"})
    assert r.status_code == 200, r.text
    assert seen[0].endswith("261018-120000_run/outputs/a.png")


def test_filename_cannot_escape_the_output_dir(monkeypatch, tmp_path):
    seen = []
    (tmp_path / "secret.png").write_bytes(b"x")
    r = _client(monkeypatch, tmp_path, seen).post("/api/depth-map", json={"filename": "../secret.png"})
    assert r.status_code == 400 and not seen
