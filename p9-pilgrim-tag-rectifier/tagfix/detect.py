"""Find the card / tag outline in a photo, even with a shadow edge across it.

A hard shadow is the main enemy: its edge is as strong and straight as the card's
own edges, and an outline-following method then finds two quads (the sunlit part
and the shadowed part) instead of one card. So quads come from two sources:

  contours  closed outlines in several edge maps (grey, colour) -> 4-gon approximations
  lines     straight lines (Hough), grouped into near-parallel pairs; two pairs that
            cross give a quad. The card's own four sides are always among the lines,
            whatever crosses the card in between.

Every candidate is scored on a separate edge map: the fraction of each side that
lies on an edge (the weakest side counts), whether the corners are plausible, and
whether its real shape (estimated from the perspective, see geometry.estimate_aspect)
matches a known card. Among equally well-supported quads the largest wins: a quad cut
off by a shadow edge is always smaller than the whole card that contains it.
Finally each side is re-fitted to the edge pixels at full resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import KINDS, estimate_aspect, order_corners

WORK = 1000          # proposals on a copy with this longer side
MIN_SUPPORT = 0.5    # weakest side must be at least this much on edges


@dataclass
class Detection:
    quad: np.ndarray            # 4 x 2, TL TR BR BL, full-resolution pixels
    found: bool
    support: float = 0.0        # weakest-side edge support, 0..1 (the confidence)
    aspect: float = 0.0         # estimated real width / height
    method: str = ""
    debug: dict = field(default_factory=dict)


def _auto_canny(g, sigma=0.33):
    v = float(np.median(g))
    return cv2.Canny(g, int(max(10, (1 - sigma) * v)), int(min(255, max(30, (1 + sigma) * v))))


def edge_maps(small):
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB)
    chroma = cv2.normalize(np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128),
                           None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return [_auto_canny(g), cv2.Canny(g, 20, 60), cv2.Canny(chroma, 20, 60), cv2.Canny(g, 8, 24)]


def _plausible(q, shape, min_frac=0.02, max_frac=0.97):
    q = order_corners(q)
    if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
        return False
    a = cv2.contourArea(q.astype(np.float32))
    if not min_frac * shape[0] * shape[1] < a < max_frac * shape[0] * shape[1]:
        return False
    for i in range(4):
        v1, v2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        c = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if not 35 <= np.degrees(np.arccos(np.clip(c, -1, 1))) <= 145:
            return False
    s = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    return s.min() > 0.02 * max(shape[:2])


def _contour_quads(maps, shape):
    out = []
    for e in maps:
        cnts, _ = cv2.findContours(cv2.dilate(e, np.ones((3, 3), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:15]:
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.015, 0.025, 0.04, 0.06):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4:
                    if _plausible(ap.reshape(4, 2), shape):
                        out.append(order_corners(ap.reshape(4, 2)))
                    break
    return out


_LSD = None


def _segments(gray):
    """Line segments (x1, y1, x2, y2) from OpenCV's LSD detector (Grompone von Gioi et al.):
    it validates every segment against chance, so fine texture (asphalt, fabric weave)
    gives few false segments while a card side, even a faint one, comes out whole."""
    global _LSD
    if _LSD is None:
        _LSD = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = _LSD.detect(gray)[0]
    return np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float64)


def _lines(segs, shape, max_lines=26, min_seg=0.03, min_len=0.1):
    """Merge collinear segments into infinite lines; keep the longest (total length).
    Only lines at least `min_len` of the image side long are kept: a card side is long,
    barcode bars and print are short."""
    h, w = shape[:2]
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = L >= min_seg * max(h, w)
    segs, L = segs[keep], L[keep]
    lines = []
    for i in np.argsort(-L):
        x1, y1, x2, y2 = segs[i]
        d = np.array([x2 - x1, y2 - y1]) / L[i]
        n = np.array([-d[1], d[0]])
        for ln in lines:                          # same line as one already kept?
            if abs(ln["d"] @ d) > np.cos(np.radians(3)) and abs(ln["n"] @ [x1, y1] - ln["c"]) < 4 \
                    and abs(ln["n"] @ [x2, y2] - ln["c"]) < 4:
                ln["len"] += L[i]
                break
        else:
            lines.append({"d": d, "n": n, "c": n @ [x1, y1], "len": L[i], "p": np.array([x1, y1])})
    lines = [ln for ln in lines if ln["len"] >= min_len * max(h, w)]
    lines.sort(key=lambda l: -l["len"])
    return lines[:max_lines]


def _intersect(a, b):
    A = np.array([a["n"], b["n"]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [a["c"], b["c"]])


def _line_quads(segs, shape, max_par=25):
    L = _lines(segs, shape)
    pairs = []
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            if abs(L[i]["d"] @ L[j]["d"]) > np.cos(np.radians(max_par)) and abs(L[i]["c"] - L[j]["c"] * np.sign(L[i]["n"] @ L[j]["n"])) > 0.04 * max(shape[:2]):
                pairs.append((i, j))
    out = []
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            i, j = pairs[a]
            k, m = pairs[b]
            if len({i, j, k, m}) < 4 or abs(L[i]["d"] @ L[k]["d"]) > np.cos(np.radians(40)):
                continue
            pts = [_intersect(L[i], L[k]), _intersect(L[i], L[m]), _intersect(L[j], L[m]), _intersect(L[j], L[k])]
            if any(p is None for p in pts):
                continue
            q = np.array(pts)
            if _plausible(q, shape):
                out.append(order_corners(q))
    return out


def side_support(edges, q, n=80):
    """Per-side fraction of sample points (10-90% along the side) that lie on an edge pixel."""
    h, w = edges.shape
    q = order_corners(q)
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = np.linspace(0.1, 0.9, n)[:, None]
        p = np.round(a + t * (b - a)).astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        hit = np.zeros(n, bool)
        hit[ok] = edges[p[ok, 1], p[ok, 0]] > 0
        out.append(hit.mean())
    return np.array(out)


def oriented_support(gx, gy, q, n=80, thresh=24.0, search=2):
    """Per-side fraction of sample points with a clear brightness step ACROSS the side,
    all in the same direction (the card is brighter, or darker, than what is around it
    along the whole side). Random texture gives steps in both directions and loses."""
    h, w = gx.shape
    q = order_corners(q)
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        nrm = np.array([-d[1], d[0]])
        t = np.linspace(0.1, 0.9, n)[:, None]
        base = a + t * (b - a)
        best = np.zeros(n)
        for o in range(-search, search + 1):
            p = np.round(base + o * nrm).astype(int)
            ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
            v = np.zeros(n)
            v[ok] = gx[p[ok, 1], p[ok, 0]] * nrm[0] + gy[p[ok, 1], p[ok, 0]] * nrm[1]
            best = np.where(np.abs(v) > np.abs(best), v, best)
        strong = np.abs(best) > thresh
        if not strong.any():
            out.append(0.0)
            continue
        sign = np.sign(np.median(best[strong]))
        out.append(float((strong & (np.sign(best) == sign)).mean()))
    return np.array(out)


def _shape_prior(q, shape, any_shape=False):
    """1 when the real width/height matches a known card within 6%, falling to 0.4 at 20% off."""
    if any_shape:
        return 1.0
    asp, _ = estimate_aspect(order_corners(q), shape)
    asp = max(asp, 1 / asp)
    err = min(abs(asp - KINDS[k][0] / KINDS[k][1]) / (KINDS[k][0] / KINDS[k][1]) for k in KINDS)
    return float(np.clip(1.0 - 4.3 * max(0.0, err - 0.06), 0.4, 1.0))


def _refine(img, q, tol_px=6.0, n=60):
    """Re-fit each side at full resolution. The coarse quad is already within a few pixels,
    so the search runs only +-tol_px across each side: wide enough for the true edge,
    narrow enough to miss the header band or photo box a few millimetres inside the card
    (a wider search locked onto those, 20 px in). The strongest step there gets a robust
    (Huber) line fit, and neighbouring lines are intersected."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    h, w = g.shape
    q = order_corners(q)
    tol = float(tol_px)
    offs = np.arange(-tol, tol + 0.25, 0.25)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]])
        pts, signs = [], []
        for t in np.linspace(0.12, 0.88, n):
            c = a + t * (b - a)
            P = c[None, :] + offs[:, None] * nrm[None, :]
            ok = (P[:, 0] >= 0) & (P[:, 0] < w - 1) & (P[:, 1] >= 0) & (P[:, 1] < h - 1)
            if ok.sum() < 5:
                continue
            ix, iy = P[ok, 0].round().astype(int), P[ok, 1].round().astype(int)
            v = gx[iy, ix] * nrm[0] + gy[iy, ix] * nrm[1]
            k = int(np.argmax(np.abs(v)))
            if abs(v[k]) < 16:
                continue
            pts.append(P[ok][k])
            signs.append(np.sign(v[k]))
        if len(pts) < 12:
            return q, False
        pts, signs = np.array(pts), np.array(signs)
        pts = pts[signs == np.sign(np.median(signs))]            # the side's consistent step only
        if len(pts) < 10:
            return q, False
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        nn = np.array([-vy, vx])
        lines.append({"n": nn, "c": nn @ [x0, y0], "d": np.array([vx, vy])})
    out = []
    for i in range(4):
        p = _intersect(lines[i - 1], lines[i])
        if p is None:
            return q, False
        out.append(p)
    out = order_corners(np.array(out))
    if np.abs(out - q).max() > 3 * tol:
        return q, False
    return out, True


def _outer(scored, win, min_worst=0.6, min_prior=0.85):
    """The photo box, the header band or the sunlit part of a shadowed card are quads in
    their own right, sometimes with cleaner edges than the card. The card contains them.
    So: a clearly larger, card-shaped, well-supported quad that contains the winner wins."""
    poly = win["q"].reshape(-1, 1, 2).astype(np.float32)
    tol = 0.03 * np.sqrt(win["area"])
    best = win
    for c in scored:
        if c["area"] < 1.4 * best["area"] or c["worst"] < min_worst or c["prior"] < min_prior:
            continue
        cp = c["q"].reshape(-1, 1, 2).astype(np.float32)
        if all(cv2.pointPolygonTest(cp, (float(x), float(y)), True) > -tol for x, y in poly.reshape(-1, 2)):
            best = c
    return best


def detect_card(img, refine=True, any_shape=False) -> Detection:
    """Find the card. `any_shape` turns off the preference for ID-1 / tag proportions."""
    h, w = img.shape[:2]
    s = min(1.0, WORK / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    maps = edge_maps(small)
    cands = [(q, "contour") for q in _contour_quads(maps, small.shape)]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.5), cv2.COLOR_BGR2LAB)
    segs = np.vstack([_segments(gray), _segments(lab[..., 1]), _segments(lab[..., 2])])
    cands += [(q, "lines") for q in _line_quads(segs, small.shape)]
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    scored = []
    for q, how in cands:
        sup = oriented_support(gx, gy, q)
        prior = _shape_prior(q, small.shape, any_shape)
        scored.append(dict(q=q, how=how, worst=float(sup.min()), mean=float(sup.mean()), prior=prior,
                           score=float(sup.min()) * prior, area=float(cv2.contourArea(q.astype(np.float32)))))
    full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    if not scored:
        return Detection(full, False, debug={"n_candidates": 0})
    best = max(scored, key=lambda c: (c["score"], c["mean"]))
    # among (nearly) equally good quads, the largest: a quad cut off by a shadow edge, or the
    # photo box, always sits inside the whole card
    near = [c for c in scored if c["score"] >= best["score"] - 0.1 and c["worst"] >= MIN_SUPPORT]
    win = max(near, key=lambda c: c["area"]) if near else best
    win = _outer(scored, win)
    dbg = {"n_candidates": len(scored), "worst": round(win["worst"], 3), "prior": round(win["prior"], 3)}
    if win["worst"] < MIN_SUPPORT:
        return Detection(full, False, win["worst"], debug=dbg)
    if not any_shape and win["prior"] < 0.5:
        # well-supported, but its real shape is nothing like an ID-1 card or a tag (e.g. a fold
        # of cloth, a strip between two edges): report "not found" rather than flatten the wrong thing
        dbg["rejected"] = "shape"
        return Detection(full, False, win["worst"], debug=dbg)
    q = win["q"] / s
    refined = False
    if refine:
        q, refined = _refine(img, q, tol_px=max(4.0, 3.0 / s))
    asp, _ = estimate_aspect(order_corners(q), img.shape)
    return Detection(order_corners(q), True, win["worst"], asp, win["how"] + ("+refined" if refined else ""), dbg)


def draw_detection(img, det: Detection):
    vis = img.copy()
    q = det.quad.astype(np.int32)
    col = (0, 220, 0) if det.found else (0, 0, 255)
    cv2.polylines(vis, [q.reshape(-1, 1, 2)], True, col, max(2, img.shape[1] // 400), cv2.LINE_AA)
    for k, (x, y) in enumerate(q):
        cv2.circle(vis, (int(x), int(y)), max(5, img.shape[1] // 200), (0, 165, 255), -1, cv2.LINE_AA)
    txt = f"{det.method} support {det.support:.2f} aspect {det.aspect:.2f}" if det.found else "card not found"
    cv2.putText(vis, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(vis, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return vis
