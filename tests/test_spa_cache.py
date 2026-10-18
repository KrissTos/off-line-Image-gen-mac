"""index.html must revalidate: with no Cache-Control Chrome heuristic-caches it and keeps
loading the previous bundle after a rebuild (the UI showed old defaults until a hard reload)."""
from fastapi.testclient import TestClient

import server


def test_index_html_is_revalidated(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<html></html>")
    monkeypatch.setattr(server, "DIST", tmp_path)
    c = TestClient(server.app)
    for path in ("/", "/some/spa/route"):
        r = c.get(path)
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-cache", path
