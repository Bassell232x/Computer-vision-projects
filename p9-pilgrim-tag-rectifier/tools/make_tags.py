"""Render phone photos of pilgrim ID cards and luggage tags under harsh outdoor light.

Every photo has exact ground truth: the card's four corners in the photo, the
printed field values (name, passport / flight number, group ...) and the lighting
condition. All names and numbers are random and made up.

  python tools/make_tags.py --n 40 --seed 1 --out data/dev
  python tools/make_tags.py --n 80 --seed 2 --out data/heldout --conditions shadow mixed

Card:   ID-1 pilgrim card (85.6 x 54 mm) or luggage tag (110 x 64 mm), drawn at 12 px/mm
        with a coloured header, labels, bold values, a photo box or a barcode.
Scene:  pavement / sand / tiles / suitcase fabric / pale marble, card at a random 3D pose
        (any rotation, up to ~35 degrees of tilt), soft contact shadow.
Light:  even   - mild gradient, neutral
        sun    - overexposed (white paper clips), warm cast
        shadow - a hard-edged cast shadow (a pole, a person, a wall edge) across the card,
                 4-8x darker and blue (lit by the sky only), the rest in warm sun
        glare  - a specular reflection from the laminate, clipped white, often over print
        mixed  - sun + shadow + glare
Camera: gamma, noise, slight blur, JPEG.
Writes photos/*.jpg and gt/*.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PX_MM = 12
CONDITIONS = ["even", "sun", "shadow", "glare", "mixed"]
FIRST = ["AHMED", "MOHAMED", "MAHMOUD", "OMAR", "YOUSSEF", "KHALED", "HASSAN", "IBRAHIM", "MOSTAFA", "TAREK",
         "FATMA", "MARIAM", "NOUR", "SALMA", "AYA", "HABIBA", "ZEINAB", "AMIRA", "RANIA", "HODA"]
LAST = ["HASSAN", "ABDELRAHMAN", "ELSAYED", "MANSOUR", "SHALABY", "FAWZY", "RAMADAN", "GABER", "NASSAR", "HELMY",
        "ELNAGGAR", "SOLIMAN", "BAKR", "ZAKI", "SHEHATA", "AWAD", "FARAG", "KAMEL", "ATTIA", "OSMAN"]
NATION = ["EGYPT", "JORDAN", "SUDAN", "MOROCCO", "TUNISIA", "LIBYA", "PAKISTAN", "INDONESIA", "MALAYSIA", "NIGERIA"]
ROUTES = ["CAI - JED", "CAI - MED", "HBE - JED", "ASW - JED", "SSH - MED", "LXR - JED", "HRG - MED"]
AIRLINES = ["MS", "SV", "XY", "NE", "F3"]

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "C:/Windows/Fonts", "/Library/Fonts",
             "/System/Library/Fonts/Supplemental"]
FONT_FILES = {"sans": ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf"],
              "bold": ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"],
              "mono": ["DejaVuSansMono.ttf", "consola.ttf", "cour.ttf", "Courier New.ttf"]}


def font(kind, size_px):
    for d in FONT_DIRS:
        for f in FONT_FILES[kind]:
            p = Path(d) / f
            if p.exists():
                return ImageFont.truetype(str(p), int(size_px))
    return ImageFont.load_default(size=int(size_px))


def mm(v):
    return int(round(v * PX_MM))


# ------------------------------------------------------------------ cards

def make_fields(kind, rng):
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    group = f"GRP {rng.integers(0, 10000):04d}"
    if kind == "id":
        return {"name": name, "nationality": str(rng.choice(NATION)),
                "passport": f"{chr(65 + rng.integers(0, 26))}{rng.integers(0, 10 ** 8):08d}",
                "group": group, "camp": f"MINA {rng.integers(1, 80):02d}{chr(65 + rng.integers(0, 6))}"}
    return {"name": name, "flight": f"{rng.choice(AIRLINES)} {rng.integers(100, 10000)}",
            "route": str(rng.choice(ROUTES)), "group": group, "tag": f"TAG {rng.integers(0, 10 ** 6):06d}"}


def draw_card(kind, fields, rng):
    """Flat card as RGBA (alpha = rounded-rectangle outline)."""
    wmm, hmm = (85.6, 54.0) if kind == "id" else (110.0, 64.0)
    W, H = mm(wmm), mm(hmm)
    paper = [(250, 250, 247), (246, 241, 226), (234, 245, 237), (235, 241, 250), (252, 247, 214)][rng.integers(0, 5)]
    band = [(0, 112, 72), (22, 62, 126), (128, 32, 44), (196, 110, 0)][rng.integers(0, 4)]
    im = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, mm(11)], fill=band)
    title = (["HAJJ PILGRIM CARD", "UMRAH VISITOR CARD", "PILGRIM IDENTITY CARD"] if kind == "id"
             else ["HAJJ GROUP BAGGAGE", "PILGRIM LUGGAGE TAG"])[rng.integers(0, 3 if kind == "id" else 2)]
    d.text((mm(4), mm(2.2)), title, fill=(255, 255, 255), font=font("bold", mm(5.2)))
    lab_f, val_f = font("sans", mm(2.3)), font("bold", mm(3.9))
    if kind == "id":
        x0 = mm(31)
        d.rectangle([mm(4), mm(15), mm(27), mm(45)], fill=(205, 208, 212), outline=(120, 120, 120))
        d.ellipse([mm(10), mm(19), mm(21), mm(31)], fill=(150, 154, 160))            # a silhouette, not a face
        d.rounded_rectangle([mm(7), mm(32), mm(24), mm(46)], radius=mm(5), fill=(150, 154, 160))
        d.rectangle([mm(4), mm(45), mm(27), mm(46)], fill=(205, 208, 212))
        rows = [("NAME", "name", x0, 14), ("NATIONALITY", "nationality", x0, 22.5), ("PASSPORT NO", "passport", x0, 31),
                ("GROUP", "group", x0, 39.5), ("CAMP", "camp", x0 + mm(26), 39.5)]
        mrz = f"PILGRIM<{fields['nationality'][:3]}<{fields['passport']}<<{fields['group'][-4:]}".ljust(30, "<")
        d.text((mm(4), mm(49)), mrz, fill=(60, 60, 60), font=font("mono", mm(2.8)))
    else:
        x0 = mm(19)
        d.ellipse([mm(5), mm(29), mm(13), mm(37)], fill=(170, 170, 170))             # eyelet
        d.ellipse([mm(7), mm(31), mm(11), mm(35)], fill=(90, 90, 90))
        rows = [("NAME", "name", x0, 14), ("FLIGHT", "flight", x0, 23), ("ROUTE", "route", x0 + mm(36), 23),
                ("GROUP", "group", x0, 32), ("TAG NO", "tag", x0 + mm(36), 32)]
        x = mm(19)
        while x < mm(104):                                                            # barcode stripes
            bw = int(rng.integers(2, 9))
            if rng.random() < 0.55:
                d.rectangle([x, mm(44), x + bw, mm(58)], fill=(25, 25, 25))
            x += bw + int(rng.integers(2, 6))
    for label, key, x, ymm in rows:
        d.text((x, mm(ymm)), label, fill=(105, 105, 105), font=lab_f)
        d.text((x, mm(ymm + 2.9)), fields[key], fill=(18, 18, 18), font=val_f)
    rgb = np.asarray(im)[:, :, ::-1].copy()
    alpha = np.zeros((H, W), np.uint8)
    r = mm(3.2)
    cv2.rectangle(alpha, (r, 0), (W - 1 - r, H - 1), 255, -1)
    cv2.rectangle(alpha, (0, r), (W - 1, H - 1 - r), 255, -1)
    for cx, cy in ((r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)):
        cv2.circle(alpha, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return rgb, alpha


# ------------------------------------------------------------------ scene

def background(h, w, rng):
    kind = rng.choice(["asphalt", "sand", "tiles", "fabric", "marble"])
    def noise(scale, amp):
        n = rng.normal(0, 1, (max(2, h // scale), max(2, w // scale))).astype(np.float32)
        return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp
    if kind == "asphalt":
        base, tex = np.array([95, 98, 100]), noise(2, 14) + noise(20, 8)
    elif kind == "sand":
        base, tex = np.array([135, 175, 205]), noise(3, 10) + noise(40, 14)
    elif kind == "tiles":
        base, tex = np.array([180, 196, 208]), noise(4, 6) + noise(60, 6)
    elif kind == "fabric":
        base, tex = np.array([70, 40, 30]) * rng.uniform(0.6, 1.4), noise(2, 10)
        tex += (np.sin(np.arange(w) / 2.2)[None, :] * 6 + np.sin(np.arange(h) / 2.2)[:, None] * 6)
    else:
        base, tex = np.array([214, 218, 220]), noise(6, 5) + noise(80, 8)
    img = np.clip(base[None, None, :] + tex[..., None], 0, 255)
    if kind == "tiles":
        step = int(rng.integers(140, 260))
        img[:, ::step] *= 0.6
        img[::step, :] *= 0.6
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img.astype(np.float32), str(kind)


def card_pose(card_w, card_h, W, H, rng):
    """Image positions of the card corners for a random 3D pose (pinhole camera)."""
    f = 1.1 * max(W, H)
    for _ in range(200):
        roll = rng.uniform(0, 2 * np.pi)
        tilt = np.radians(rng.uniform(0, 35))
        axis = rng.uniform(0, 2 * np.pi)
        Rz = cv2.Rodrigues(np.array([0, 0, roll]))[0]
        Rt = cv2.Rodrigues(np.array([np.cos(axis), np.sin(axis), 0]) * tilt)[0]
        R = Rt @ Rz
        frac = rng.uniform(0.45, 0.8)                     # card width as a fraction of the shorter image side
        Z = f * card_w / (frac * min(W, H))
        t = np.array([rng.uniform(-0.15, 0.15) * W * Z / f, rng.uniform(-0.15, 0.15) * H * Z / f, Z])
        P = np.array([[-card_w / 2, -card_h / 2, 0], [card_w / 2, -card_h / 2, 0], [card_w / 2, card_h / 2, 0],
                      [-card_w / 2, card_h / 2, 0]])
        X = P @ R.T + t
        if np.any(X[:, 2] <= 0):
            continue
        uv = np.c_[f * X[:, 0] / X[:, 2] + W / 2, f * X[:, 1] / X[:, 2] + H / 2]
        m = 0.04 * min(W, H)
        if uv[:, 0].min() > m and uv[:, 1].min() > m and uv[:, 0].max() < W - m and uv[:, 1].max() < H - m:
            return uv.astype(np.float32), float(np.degrees(tilt))
    raise RuntimeError("no pose found")


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def lighting(H, W, quad, condition, rng):
    """Multiplicative light field (H, W, 3) in linear units, plus an additive glare field."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)])
    grad = 1 + 0.12 * ((xx / W - 0.5) * g[0] + (yy / H - 0.5) * g[1])
    sun_tint = np.array([0.88, 1.0, 1.08])                   # BGR: warm
    sky_tint = np.array([1.16, 1.0, 0.84])                   # BGR: blue
    expo = {"even": rng.uniform(0.75, 0.95), "sun": rng.uniform(1.35, 1.9), "shadow": rng.uniform(1.0, 1.45),
            "glare": rng.uniform(0.85, 1.2), "mixed": rng.uniform(1.25, 1.7)}[condition]
    L = (grad * expo)[..., None] * (sun_tint if condition != "even" else np.ones(3))
    glare = np.zeros((H, W), np.float32)
    if condition in ("shadow", "mixed"):
        c = quad.mean(axis=0) + rng.uniform(-0.25, 0.25, 2) * (quad.max(axis=0) - quad.min(axis=0))
        ang = rng.uniform(0, np.pi)
        n = np.array([np.cos(ang), np.sin(ang)])
        d = (xx - c[0]) * n[0] + (yy - c[1]) * n[1]
        soft = rng.uniform(0.7, 4.0)
        if rng.random() < 0.5:                               # a wall / half-plane shadow
            inside = _sigmoid(d / soft)
        else:                                                # a pole / person: a band
            half = rng.uniform(0.08, 0.22) * np.linalg.norm(quad[0] - quad[2])
            inside = _sigmoid((half - np.abs(d)) / soft)
        shade = rng.uniform(0.12, 0.28)
        S = 1 - inside[..., None] * (1 - shade * sky_tint / sun_tint)
        L = L * S
    if condition in ("glare", "mixed"):
        for _ in range(int(rng.integers(1, 3))):
            c = quad.mean(axis=0) + rng.uniform(-0.3, 0.3, 2) * (quad.max(axis=0) - quad.min(axis=0))
            s = rng.uniform(0.04, 0.09) * np.linalg.norm(quad[0] - quad[2])
            glare += rng.uniform(0.9, 2.2) * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * s * s))
    return L.astype(np.float32), glare


def render(kind, condition, rng, size=None):
    fields = make_fields(kind, rng)
    card, alpha = draw_card(kind, fields, rng)
    W, H = size or ((1600, 1200) if rng.random() < 0.5 else (1200, 1600))
    bg, bg_kind = background(H, W, rng)
    quad, tilt = card_pose(card.shape[1], card.shape[0], W, H, rng)
    ch, cw = card.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]), quad)
    warped = cv2.warpPerspective(card.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA)
    a = cv2.warpPerspective(alpha, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
    drop = cv2.GaussianBlur(a[..., 0], (0, 0), 6)[..., None]
    scene = bg * (1 - 0.35 * drop) * (1 - a) + warped * a
    lin = (scene / 255.0) ** 2.2
    L, glare = lighting(H, W, quad, condition, rng)
    lin = lin * L + (glare * a[..., 0])[..., None] * 0.9
    img = np.clip(lin, 0, 1) ** (1 / 2.2) * 255
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.3))
    img = img + rng.normal(0, rng.uniform(1.5, 4.5), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = int(rng.integers(55, 92))
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    gt = {"kind": kind, "condition": condition, "fields": fields, "corners": quad.round(2).tolist(),
          "background": bg_kind, "tilt_deg": round(tilt, 1), "jpeg_quality": q}
    return img, gt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="+", default=["id", "tag"], choices=["id", "tag"])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    (a.out / "photos").mkdir(parents=True, exist_ok=True)
    (a.out / "gt").mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        kind = a.kinds[i % len(a.kinds)]
        cond = a.conditions[(i // len(a.kinds)) % len(a.conditions)]
        img, gt = render(kind, cond, rng)
        name = f"{kind}_{i:03d}"
        cv2.imwrite(str(a.out / "photos" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (a.out / "gt" / f"{name}.json").write_text(json.dumps(gt, indent=1))
    print(f"{a.n} photos -> {a.out}/photos (+ gt/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
