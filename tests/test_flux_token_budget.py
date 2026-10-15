"""FLUX.2-klein cost follows the total image-token count (target + every ref), squared in
attention. Measured on an M5 Max: ~8k tokens fine, ~14k completes but takes 70-90 GB, more dies
with 'Invalid buffer size'. generate_image must refuse an oversized job before sampling."""
import pytest
from PIL import Image

from tests.test_flux_inpaint import _FakeInpaint, _generate, _mask, _setup


def test_target_tokens_are_16px_patches():
    import app
    assert app.flux_token_estimate(1024, 1024, []) == 4096
    assert app.flux_token_estimate(1360, 736, []) == 85 * 46


def test_refs_are_capped_to_one_megapixel_like_the_pipeline():
    import app
    big = Image.new("RGB", (2560, 1707))
    small = Image.new("RGB", (512, 512))
    cap = app.flux_token_estimate(512, 512, [big]) - app.flux_token_estimate(512, 512, [])
    assert 3800 <= cap <= 4096                                   # ~1 MP / 256, never the native 17k
    assert app.flux_token_estimate(512, 512, [small]) == 1024 + 1024


def test_budget_check_passes_under_and_names_the_numbers_over():
    import app
    app.check_flux_token_budget(1024, 1024, [Image.new("RGB", (1024, 1024))])       # 8192
    refs = [Image.new("RGB", (2560, 1707))] * 5
    with pytest.raises(ValueError) as e:
        app.check_flux_token_budget(1536, 1024, refs)
    msg = str(e.value)
    assert str(app.FLUX_MAX_TOKENS) in msg and "one reference at a time" in msg and "Crop & Composite" in msg
    assert "sheet" not in msg                     # merged sheets lose small details (headdresses vanished)


def test_oversized_job_is_refused_before_any_pipeline_runs(monkeypatch, tmp_path):
    import app
    img2img = _setup(monkeypatch)
    base = Image.new("RGB", (1536, 1024), "red")
    extras = [Image.new("RGB", (2560, 1707), "white") for _ in range(4)]
    mask = Image.new("L", (1536, 1024), 0)
    mask.paste(255, (700, 600, 900, 800))
    with pytest.raises(ValueError, match="too many image tokens"):
        _generate(app, tmp_path, [base] + extras, mask, "Inpainting Pipeline (Quality)",
                  width=1536, height=1024)
    assert img2img.call_count == 0
    assert _FakeInpaint.instances == [] or all(not i.calls for i in _FakeInpaint.instances)


def test_job_within_budget_still_runs(monkeypatch, tmp_path):
    import app
    img2img = _setup(monkeypatch)
    res = _generate(app, tmp_path, [Image.new("RGB", (512, 512), "red"),
                                    Image.new("RGB", (1024, 1024), "white")],
                    _mask(), "Crop & Composite (Fast)")
    assert img2img.call_count == 1 and res[-1][0] is not None


def test_limit_matches_the_measured_runs_of_2026_10_15():
    """Good: 7.9k (0 extras, 912x1104 crop) and 10.2k (plain 1536x1024 edit, 52 GB, 334 s).
    Bad: 12k (crop + 1 sheet: washed out) and 16k (2 sheets: a ref's texture filled the mask)."""
    import app
    crop = Image.new("RGB", (912, 1104))
    sheet = Image.new("RGB", (1024, 1024))
    app.check_flux_token_budget(912, 1104, [crop])                                    # 7.9k
    app.check_flux_token_budget(1536, 1024, [Image.new("RGB", (1536, 1024))])         # 10.2k plain edit
    for refs in ([crop, sheet], [crop, sheet, sheet]):
        with pytest.raises(ValueError):
            app.check_flux_token_budget(912, 1104, refs)
    app.check_flux_token_budget(512, 768, [Image.new("RGB", (512, 768)), Image.new("RGB", (512, 768))])  # ~4.5k method


def test_base_only_job_is_told_to_lower_the_size_not_to_drop_references():
    import app
    with pytest.raises(ValueError) as e:
        app.check_flux_token_budget(2048, 1365, [Image.new("RGB", (2048, 1365))])
    msg = str(e.value)
    assert "lower the output size" in msg.lower() and "one reference at a time" not in msg
