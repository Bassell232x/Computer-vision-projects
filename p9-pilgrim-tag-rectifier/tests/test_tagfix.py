import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from make_tags import draw_card, make_fields, render  # noqa: E402
from tagfix import ocr  # noqa: E402
from tagfix.detect import detect_card  # noqa: E402
from tagfix.geometry import KINDS, corner_error, estimate_aspect, order_corners, pick_kind, rectify  # noqa: E402
from tagfix.light import flatten, white_balance  # noqa: E402
from tagfix.pipeline import landscape, process  # noqa: E402


def _project(w_mm, h_mm, rng, size=(1600, 1200)):
    """Corners of a w x h rectangle seen by a random tilted pinhole camera."""
    W, H = size
    f = 1.1 * W
    R = cv2.Rodrigues(np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0, 6.3)]))[0]
    P = np.array([[-w_mm / 2, -h_mm / 2, 0], [w_mm / 2, -h_mm / 2, 0], [w_mm / 2, h_mm / 2, 0], [-w_mm / 2, h_mm / 2, 0]])
    X = P @ R.T + [rng.uniform(-10, 10), rng.uniform(-10, 10), 260]
    return np.c_[f * X[:, 0] / X[:, 2] + W / 2, f * X[:, 1] / X[:, 2] + H / 2]


def test_order_corners_any_rotation():
    sq = np.array([[0, 0], [100, 0], [100, 60], [0, 60]], float)
    for ang in range(0, 360, 30):
        c = np.cos(np.radians(ang)); s = np.sin(np.radians(ang))
        q = (sq - [50, 30]) @ np.array([[c, -s], [s, c]]).T + [300, 300]
        o = order_corners(q[np.random.default_rng(ang).permutation(4)])
        assert cv2.contourArea(o.astype(np.float32)) > 0               # clockwise on screen, no crossing
        assert np.allclose(sorted(map(tuple, o.round(6))), sorted(map(tuple, q.round(6))))


@pytest.mark.parametrize("kind", ["id", "tag"])
def test_real_shape_from_one_photo(kind):
    """Zhang & He: the width/height ratio is recovered from the perspective alone."""
    w, h = KINDS[kind]
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(20):
        q = order_corners(_project(w, h, rng))
        q, a = landscape(q, (1200, 1600))
        errs.append(abs(a / (w / h) - 1))
        assert pick_kind(a) == kind
    assert np.median(errs) < 0.02


def test_rolling_the_corners_gives_the_reciprocal_aspect():
    q = order_corners(_project(85.6, 54, np.random.default_rng(3)))
    a0, _ = estimate_aspect(q, (1200, 1600))
    a1, _ = estimate_aspect(np.roll(q, -1, axis=0), (1200, 1600))
    assert abs(a0 * a1 - 1) < 1e-6


def test_rectify_keeps_the_corner_order():
    """rectify must not re-sort the corners: the caller decides which side is the top
    (an earlier version re-sorted them and every portrait-oriented card came out sideways)."""
    img = np.zeros((400, 400, 3), np.uint8)
    q = np.array([[100, 50], [150, 50], [150, 350], [100, 350]], float)    # a tall card
    img[50:350, 100:150] = 255
    img[50:60, 100:150] = (0, 0, 255)                                      # red stripe on the short top side
    tl, asp = landscape(q, img.shape)
    out, _ = rectify(img, tl, asp, width=600)
    assert out.shape[1] > out.shape[0]                                     # landscape
    left, right = out[:, :20].reshape(-1, 3).mean(0), out[:, -20:].reshape(-1, 3).mean(0)
    assert max(left[2] - left[0], right[2] - right[0]) > 100               # the stripe is now a short side


def test_paper_white_balance_removes_a_warm_cast():
    rng = np.random.default_rng(0)
    card, _ = draw_card("id", make_fields("id", rng), rng)
    warm = np.clip(card.astype(np.float32) * [0.72, 0.9, 1.0], 0, 255).astype(np.uint8)   # warm sun, nothing clipped
    lab0 = cv2.cvtColor(warm, cv2.COLOR_BGR2LAB).astype(np.float32)[200:260, 900:1000]
    assert np.hypot(lab0[..., 1] - 128, lab0[..., 2] - 128).mean() > 15                    # clearly yellow before
    out = white_balance(warm, "paper")
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    paper = lab[200:260, 900:1000]                                        # a plain paper patch
    assert np.hypot(paper[..., 1] - 128, paper[..., 2] - 128).mean() < 6


def test_flattening_removes_a_hard_blue_shadow():
    rng = np.random.default_rng(1)
    card, _ = draw_card("tag", make_fields("tag", rng), rng)
    shaded = card.astype(np.float32)
    shaded[:, card.shape[1] // 2:] *= np.array([1.16, 1.0, 0.84]) * 0.2    # right half: 5x darker, blue
    shaded = np.clip(shaded, 0, 255).astype(np.uint8)
    out = flatten(shaded)
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    left, right = np.percentile(g[:, 200:600], 90), np.percentile(g[:, 800:1200], 90)  # paper level each side
    assert abs(left - right) < 15
    lab = cv2.cvtColor(out[160:, 800:1200], cv2.COLOR_BGR2LAB).astype(np.float32)   # paper below the header band
    bright = lab[..., 0] > 200
    assert np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)[bright].mean() < 6   # and neutral, not blue


@pytest.mark.parametrize("kind,cond,seed", [("id", "even", 5), ("tag", "shadow", 6), ("id", "mixed", 7)])
def test_detects_the_card(kind, cond, seed):
    img, gt = render(kind, cond, np.random.default_rng(seed))
    det = detect_card(img)
    q = np.array(gt["corners"])
    assert det.found
    assert corner_error(det.quad, q) < 0.01 * np.linalg.norm(q[0] - q[2])


def test_substring_distance():
    assert ocr.substring_distance("GRP 0412", "NAME AHMED\nGRP 0412  CAMP") == 0
    assert ocr.substring_distance("GRP 0412", "GRP 04I2") == 1
    assert ocr.substring_distance("A12345678", "xx A1234567B yy") == 1
    assert ocr.score_fields({"a": "SV 3421"}, "flight sv  3421")["a"]["exact"]


def test_cli_writes_the_outputs_and_skips_bad_files(tmp_path):
    img, gt = render("id", "shadow", np.random.default_rng(11))
    cv2.imwrite(str(tmp_path / "card.jpg"), img)
    (tmp_path / "broken.jpg").write_bytes(b"not a jpeg")
    r = subprocess.run([sys.executable, str(ROOT / "rectify_tags.py"), "--folder", str(tmp_path), "-o",
                        str(tmp_path / "out")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cannot read" in r.stdout
    cards = json.loads((tmp_path / "out" / "cards.json").read_text())
    assert [c["photo"] for c in cards] == ["card.jpg"] and cards[0]["kind"] == "id"
    assert sorted(q.name for q in (tmp_path / "out").iterdir()) == ["card_natural.jpg", "card_readable.png", "cards.json"]


@pytest.mark.skipif(not ocr.available(), reason="Tesseract not installed")
def test_reads_the_fields_through_a_shadow():
    img, gt = render("tag", "shadow", np.random.default_rng(6))
    r = process(img, read_text=True)
    sc = ocr.score_fields(gt["fields"], r.text)
    assert sum(v["exact"] for v in sc.values()) >= 4, (gt["fields"], r.text)
