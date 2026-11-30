"""E007 synthetic overlaps with typeset-text interference (research data generator, not a product path).

E006 labelled almost all typeset text on real scans as PEN because its synthetic interference had
no letterforms: stamp "text" was dashes and printed "text" was rectangle outlines, so the only
glyph-like ink the model ever saw was handwriting. E007 keeps the E006 supervision contract
(latent multilabel masks pen / stamp / print plus ``hidden``; no layer is relabelled; compositing is
:func:`osv.datasets.e006_synth.composite`) and replaces the interference layers with elements that
contain real letterforms:

* ``text_stamp``  borderless block: one large bold line plus 0-2 small lines, optional underline swoosh
* ``framed``      rectangular / rounded / double / broken frame around 2-4 text lines
* ``round_text``  ring(s) with glyphs set tangentially along them and a centre word or emblem
* ``logo``        filled geometric mark (triangle, parallelograms, stripes, hatching) beside a bold word
* ``printed``     form labels followed by a rule, solid/dotted lines, normal-weight text lines
                  (some through the signature), occasional box/table lines

Stamp-like elements go into the ``stamp`` alpha, printed elements into the ``print`` alpha. Content
is generic and machine-made (pseudo-words, digit groups); no company name or address is used.

Fonts (only these sources; no system fonts, nothing downloaded): Pillow's bundled default font
(Aileron Regular; bold by stroke width) and the OpenCV Hershey fonts SIMPLEX, DUPLEX, COMPLEX, PLAIN,
TRIPLEX. The Hershey SCRIPT fonts are never used (they resemble handwriting and would teach
"handwriting = interference"). ``hershey_triplex`` is withheld from training and used only by the
diagnostic role as a held-out typeface.

Known limitation: no handwriting is added as interference (there is no permitted source of
incidental handwriting), so "other handwriting" in real documents is not represented.

Acquisition effects (halftone dots, phone-photo look, down/up-scale blur, JPEG) are applied after
compositing, with parameters drawn from a separate rng seeded only by the case seed, so a clean
counterpart gets bit-identical acquisition parameters.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from osv.datasets.e006_synth import (  # noqa: F401  (re-exported for callers)
    MASK_T, MIXTURES, PEN_COLOURS, PRINT_COLOURS, SIZE, STAMP_COLOURS, Example, allowed_writers, composite,
    instances, load_pen_source, pen_alpha_from_scan, place_pen,
)
from osv.datasets.synthetic_fixtures import _SS, _downsample, _jitter_colour, _smooth_noise

GENERATOR_VERSION = "e007-0.1.0"

TYPEFACES = ("aileron", "hershey_simplex", "hershey_duplex", "hershey_complex", "hershey_plain", "hershey_triplex")
HELDOUT_TYPEFACE = "hershey_triplex"
TRAIN_TYPEFACES = tuple(t for t in TYPEFACES if t != HELDOUT_TYPEFACE)
_HERSHEY = {"hershey_simplex": cv2.FONT_HERSHEY_SIMPLEX, "hershey_duplex": cv2.FONT_HERSHEY_DUPLEX,
            "hershey_complex": cv2.FONT_HERSHEY_COMPLEX, "hershey_plain": cv2.FONT_HERSHEY_PLAIN,
            "hershey_triplex": cv2.FONT_HERSHEY_TRIPLEX}

STAMP_KINDS = ("text", "framed", "round_text", "logo")
ACQ_KINDS = ("halftone", "photo", "blur", "jpeg")
PRINT_BLUE = (40, 62, 150)
SEED_BASE = {"train": 5_000_000, "selection": 6_000_000, "diagnostic": 7_000_000}

E007_SCENARIOS: dict[str, dict] = {
    "txt_black_stamp_black_pen": dict(pen="black", stamp="black", element="text", group="same_colour"),
    "txt_blue_stamp_blue_pen": dict(pen="blue", stamp="blue", element="text", group="same_colour"),
    "txt_blue_stamp_black_pen": dict(pen="black", stamp="blue", element="text", group="different_colour"),
    "txt_black_stamp_blue_pen": dict(pen="blue", stamp="black", element="text", group="role_reversed"),
    "framed_red_stamp_blue_pen": dict(pen="blue", stamp="red", element="framed", group="different_colour"),
    "framed_gray_stamp_black_pen": dict(pen="black", stamp="gray", element="framed", group="role_reversed"),
    "round_text_cyan_stamp_blue_pen": dict(pen="blue", stamp="cyan_blue", element="round_text",
                                           group="similar_colour"),
    "round_text_black_stamp_black_pen": dict(pen="black", stamp="black", element="round_text",
                                             group="same_colour"),
    "logo_blue_stamp_black_pen": dict(pen="black", stamp="blue", element="logo", group="different_colour"),
    "logo_black_stamp_black_pen": dict(pen="black", stamp="black", element="logo", group="same_colour"),
    "print_form_black_pen": dict(pen="black", stamp=None, element=None, printed=True, print_style="form",
                                 group="printed_only"),
    "print_form_blue_pen": dict(pen="blue", stamp=None, element=None, printed=True, print_style="form",
                                group="printed_only"),
    "txt_gray_stamp_black_pen_printed_halftone": dict(pen="black", stamp="gray", element="text", printed=True,
                                                      acq=("halftone",), group="acquisition"),
    "txt_blue_stamp_blue_pen_photo": dict(pen="blue", stamp="blue", element="text", acq=("photo",),
                                          group="acquisition"),
    "un_blue_pen": dict(pen="blue", stamp=None, element=None, group="unstamped"),
    "un_black_pen": dict(pen="black", stamp=None, element=None, group="unstamped"),
}


# ------------------------------------------------------------------------------------- glyph rendering

@lru_cache(maxsize=256)
def _pil_font(size: int):
    return ImageFont.load_default(size)


@lru_cache(maxsize=256)
def _pil_cap(size: int) -> float:
    bb = _pil_font(size).getbbox("H")
    return float(bb[3] - bb[1])


@lru_cache(maxsize=16)
def _hershey_cap(face: int) -> float:
    return float(cv2.getTextSize("H", face, 1.0, 1)[0][1])


def _crop(m: np.ndarray) -> np.ndarray:
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if rows.size == 0:
        return np.zeros((1, 1), np.uint8)
    return np.ascontiguousarray(m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1])


def _render(text: str, typeface: str, cap: float, weight: float, minpx: float, italic: bool = False) -> np.ndarray:
    """Tight uint8 glyph mask at supersampled scale. ``cap`` is the capital height in canvas pixels."""
    capss = max(cap * _SS, 6.0)
    if typeface == "aileron":
        size = max(8, int(round(capss / 0.70)))
        c = _pil_cap(size)
        size = max(8, int(round(size * capss / c)))
        stem = 0.13 * capss
        sw = max(int(round(0.08 * capss * weight)), int(np.ceil(max(0.0, minpx * _SS - stem) / 2)))
        font = _pil_font(size)
        bb = font.getbbox(text, stroke_width=sw)
        pad = 2
        img = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
        ImageDraw.Draw(img).text((pad - bb[0], pad - bb[1]), text, font=font, fill=255, stroke_width=sw)
        return _crop(np.asarray(img))
    face = _HERSHEY[typeface]
    if italic and typeface != "hershey_plain":
        face |= cv2.FONT_ITALIC
    scale = capss / _hershey_cap(face & ~cv2.FONT_ITALIC)
    thick = max(int(round(minpx * _SS)), int(round(capss * (0.05 + 0.10 * weight))), 1)
    (tw, th), base = cv2.getTextSize(text, face, scale, thick)
    pad = thick + 2
    m = np.zeros((th + base + 2 * pad, tw + 2 * pad), np.uint8)
    cv2.putText(m, text, (pad, pad + th), face, scale, 255, thick, cv2.LINE_AA)
    return _crop(m)


def text_mask(text: str, typeface: str, cap: float, weight: float = 0.5, minpx: float = 1.6, max_w: float | None = None,
              italic: bool = False) -> np.ndarray:
    """Glyph mask for ``text``; if wider than ``max_w`` (canvas px) the cap height is reduced to fit."""
    if typeface not in TYPEFACES:
        raise ValueError(typeface)
    m = _render(text, typeface, cap, weight, minpx, italic)
    if max_w is not None and m.shape[1] > max_w * _SS:
        m = _render(text, typeface, cap * max_w * _SS / m.shape[1] * 0.98, weight, minpx, italic)
    return m


# ------------------------------------------------------------------------------------- text content

_CONS, _VOW = "bcdfghjklmnprstvz", "aeiou"


def _pw(rng, lo=3, hi=8) -> str:
    n = int(rng.integers(lo, hi + 1))
    c = rng.random() < 0.7
    out = []
    for _ in range(n):
        out.append((_CONS if c else _VOW)[int(rng.integers(0, len(_CONS if c else _VOW)))])
        c = not c if rng.random() < 0.85 else c
    return "".join(out)


def _digits(rng, n) -> str:
    return "".join(str(int(d)) for d in rng.integers(0, 10, n))


def _text(rng, kind: str) -> str:
    if kind == "title":
        w = _pw(rng, 4, 9).upper()
        return w if rng.random() < 0.7 else f"{w} {_pw(rng, 2, 4).upper()}"
    if kind == "name":
        return " ".join(_pw(rng, 3, 8).capitalize() for _ in range(int(rng.integers(1, 3))))
    if kind == "addr":
        r = rng.random()
        if r < 0.4:
            return f"{_pw(rng, 4, 8).capitalize()} {int(rng.integers(1, 99))}, {_digits(rng, 4)} {_pw(rng, 4, 8).capitalize()}"
        if r < 0.7:
            return f"{_pw(rng, 4, 9).capitalize()} {_pw(rng, 3, 7)} {int(rng.integers(1, 120))}"
        return f"{_digits(rng, 4)} {_pw(rng, 5, 9).capitalize()}"
    if kind == "num":
        r = rng.random()
        if r < 0.4:
            return f"{_pw(rng, 2, 3).upper()}-{_digits(rng, int(rng.integers(5, 9)))}"
        if r < 0.7:
            return f"{_digits(rng, 2)}.{_digits(rng, 2)}.{_digits(rng, 4)}"
        return _digits(rng, int(rng.integers(4, 10)))
    # "tok": short tokens with dots, commas and colons
    r = rng.random()
    if r < 0.4:
        return f"{_pw(rng, 2, 4).capitalize()}.: {_digits(rng, 3)} {_digits(rng, 3)} {_digits(rng, 3)}"
    if r < 0.7:
        return f"{_pw(rng, 3, 6).capitalize()}, {_pw(rng, 3, 6)}."
    return f"{_pw(rng, 3, 7).capitalize()}: {_digits(rng, 5)}"


def _sentence(rng, n_words: int) -> str:
    return " ".join((_pw(rng, 2, 8) if rng.random() < 0.85 else _digits(rng, 3)) for _ in range(n_words)).capitalize()


# ------------------------------------------------------------------------------------- layout helpers

class _Layer:
    """Supersampled uint8 canvas with max-compositing of masks placed by centre (canvas px)."""

    def __init__(self, h: int, w: int):
        self.h, self.w = h, w
        self.c = np.zeros((h * _SS, w * _SS), np.uint8)

    def put(self, m: np.ndarray, cx: float, cy: float) -> None:
        mh, mw = m.shape
        x0, y0 = int(round(cx * _SS - mw / 2)), int(round(cy * _SS - mh / 2))
        H, W = self.c.shape
        sx, sy = max(0, -x0), max(0, -y0)
        ex, ey = min(mw, W - x0), min(mh, H - y0)
        if ex <= sx or ey <= sy:
            return
        dst = self.c[y0 + sy:y0 + ey, x0 + sx:x0 + ex]
        np.maximum(dst, m[sy:ey, sx:ex], out=dst)

    def alpha(self) -> np.ndarray:
        return _downsample(self.c, self.h, self.w)


def _rot(m: np.ndarray, deg: float) -> np.ndarray:
    """Rotate a mask counter-clockwise by ``deg`` on an expanded canvas."""
    if abs(deg) < 0.05:
        return m
    h, w = m.shape
    a = np.deg2rad(deg)
    nw, nh = int(abs(w * np.cos(a)) + abs(h * np.sin(a))) + 2, int(abs(w * np.sin(a)) + abs(h * np.cos(a))) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(m, M, (nw, nh), flags=cv2.INTER_LINEAR)


def _stack(masks: list[np.ndarray], align: str, gap: int) -> np.ndarray:
    W = max(m.shape[1] for m in masks)
    H = sum(m.shape[0] for m in masks) + gap * (len(masks) - 1)
    out = np.zeros((H, W), np.uint8)
    y = 0
    for m in masks:
        x = 0 if align == "left" else (W - m.shape[1]) // 2 if align == "centre" else W - m.shape[1]
        out[y:y + m.shape[0], x:x + m.shape[1]] = np.maximum(out[y:y + m.shape[0], x:x + m.shape[1]], m)
        y += m.shape[0] + gap
    return out


def _limit(m: np.ndarray, h: int, w: int, frac: float = 0.92) -> np.ndarray:
    s = min(frac * h * _SS / m.shape[0], frac * w * _SS / m.shape[1], 1.0)
    if s >= 1.0:
        return m
    return cv2.resize(m, (max(1, int(m.shape[1] * s)), max(1, int(m.shape[0] * s))), interpolation=cv2.INTER_AREA)


def _anchor(rng, pen_alpha: np.ndarray, h: int, w: int, bw: float, bh: float, p_beside: float = 0.2):
    """Block centre (canvas px): usually over a random pen pixel, sometimes touching or beside the pen."""
    pix = np.flatnonzero(pen_alpha >= MASK_T)
    if pix.size == 0:
        cx, cy, beside = w / 2, h / 2, False
    else:
        ay, ax = divmod(int(rng.choice(pix)), w)
        if rng.random() < p_beside:
            ys, xs = pix // w, pix % w
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            side = int(rng.integers(0, 4))
            gap = rng.uniform(-0.05, 0.08) * bw
            cx, cy = (ax, ay)
            if side == 0:
                cx = x0 - bw / 2 - gap
            elif side == 1:
                cx = x1 + bw / 2 + gap
            elif side == 2:
                cy = y0 - bh / 2 - gap
            else:
                cy = y1 + bh / 2 + gap
        else:
            cx = ax + rng.uniform(-0.3, 0.3) * bw
            cy = ay + rng.uniform(-0.3, 0.3) * bh
    cx = float(np.clip(cx, bw / 2, w - bw / 2)) if bw < w else w / 2
    cy = float(np.clip(cy, bh / 2, h - bh / 2)) if bh < h else h / 2
    return cx, cy


def _ink(rng, alpha: np.ndarray, h: int, w: int, dropout: bool = True) -> np.ndarray:
    """Uneven stamp inking and pin-hole dropouts."""
    tex = 0.68 + 0.32 * _smooth_noise(rng, h, w, 6)
    if dropout:
        alpha = alpha * (_smooth_noise(rng, h, w, 3) > 0.12)
    return np.clip(alpha * tex, 0.0, 1.0).astype(np.float32)


def _swoosh(rng, width: int, cap_ss: float) -> np.ndarray:
    hgt = int(cap_ss * 0.45) + 8
    m = np.zeros((hgt, width), np.uint8)
    amp = rng.uniform(0.05, 0.18) * cap_ss
    ph = rng.uniform(0, np.pi)
    tmax = max(1.6 * _SS, cap_ss * rng.uniform(0.05, 0.1))
    n = 28
    pts = [(i / (n - 1) * (width - 6) + 3, hgt / 2 + amp * np.sin(np.pi * 0.9 * i / (n - 1) + ph)) for i in range(n)]
    for i in range(n - 1):
        t = max(1.6 * _SS * 0.6, tmax * np.sin(np.pi * (i + 0.5) / (n - 1)) ** 0.7)
        cv2.line(m, (int(pts[i][0]), int(pts[i][1])), (int(pts[i + 1][0]), int(pts[i + 1][1])), 255, int(round(t)),
                 cv2.LINE_AA)
    return m


# ------------------------------------------------------------------------------------- stamp elements

def text_stamp_alpha(rng, h, w, pen_alpha, typeface) -> np.ndarray:
    big_cap = rng.uniform(0.12, 0.25) * h
    big = text_mask(_text(rng, "title" if rng.random() < 0.65 else "name"), typeface, big_cap,
                    rng.uniform(0.6, 1.0), 1.8, 0.88 * w, italic=rng.random() < 0.1)
    masks = [big]
    for _ in range(int(rng.integers(0, 3))):
        cap = max(big_cap * rng.uniform(0.2, 0.35), 6.5)
        m = text_mask(_text(rng, "addr" if rng.random() < 0.6 else "tok"), typeface, cap, rng.uniform(0.0, 0.4), 1.5,
                      big.shape[1] / _SS * rng.uniform(0.8, 1.15))
        masks.append(m)
    align = ("left", "centre", "right")[int(rng.integers(0, 3))]
    block = _stack(masks, align, int(big_cap * 0.3 * _SS))
    if rng.random() < 0.35:
        block = _stack([block, _swoosh(rng, int(block.shape[1] * rng.uniform(0.5, 1.0)), big_cap * _SS)], align,
                       int(big_cap * 0.05 * _SS))
    block = _limit(_rot(block, rng.uniform(-8, 8)), h, w)
    layer = _Layer(h, w)
    layer.put(block, *_anchor(rng, pen_alpha, h, w, block.shape[1] / _SS, block.shape[0] / _SS))
    return _ink(rng, layer.alpha(), h, w)


def _rounded_rect(m, x0, y0, x1, y1, r, t):
    cv2.line(m, (x0 + r, y0), (x1 - r, y0), 255, t, cv2.LINE_AA)
    cv2.line(m, (x0 + r, y1), (x1 - r, y1), 255, t, cv2.LINE_AA)
    cv2.line(m, (x0, y0 + r), (x0, y1 - r), 255, t, cv2.LINE_AA)
    cv2.line(m, (x1, y0 + r), (x1, y1 - r), 255, t, cv2.LINE_AA)
    for (cx, cy, a) in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        cv2.ellipse(m, (cx, cy), (r, r), 0, a, a + 90, 255, t, cv2.LINE_AA)


def framed_stamp_alpha(rng, h, w, pen_alpha, typeface) -> np.ndarray:
    n = int(rng.integers(2, 5))
    cap0 = rng.uniform(0.07, 0.13) * h
    lines = []
    for i in range(n):
        cap = max(cap0 * (1.0 if i == 0 else rng.uniform(0.45, 0.8)), 6.5)
        kind = ("title", "name", "addr", "num", "tok")[int(rng.integers(0, 5))] if i else "title"
        lines.append(text_mask(_text(rng, kind), typeface, cap, rng.uniform(0.3, 1.0) if i == 0 else rng.uniform(0, .5),
                               1.5, 0.55 * w))
    content = _stack(lines, "centre", int(cap0 * 0.35 * _SS))
    t = max(int(round(rng.uniform(1.7, 3.4) * _SS)), 2)
    pad = int(cap0 * rng.uniform(0.5, 0.9) * _SS) + t * 2
    bh, bw = content.shape[0] + 2 * pad, content.shape[1] + 2 * pad
    block = np.zeros((bh + 4 * t, bw + 4 * t), np.uint8)
    o = 2 * t
    block[o + pad:o + pad + content.shape[0], o + pad:o + pad + content.shape[1]] = content
    frame = np.zeros_like(block)
    x0, y0, x1, y1 = o, o, o + bw - 1, o + bh - 1
    rounded = rng.random() < 0.45
    r = int(rng.uniform(0.12, 0.35) * min(bw, bh)) if rounded else 0
    if rounded:
        _rounded_rect(frame, x0, y0, x1, y1, r, t)
    else:
        cv2.rectangle(frame, (x0, y0), (x1, y1), 255, t, cv2.LINE_AA)
    if rng.random() < 0.3:  # double frame
        d = int(t * rng.uniform(2.5, 4.0))
        if rounded:
            _rounded_rect(frame, x0 + d, y0 + d, x1 - d, y1 - d, max(2, r - d), max(1, t // 2 + 1))
        else:
            cv2.rectangle(frame, (x0 + d, y0 + d), (x1 - d, y1 - d), 255, max(1, t // 2 + 1), cv2.LINE_AA)
    if rng.random() < 0.25:  # broken frame
        for _ in range(int(rng.integers(1, 4))):
            if rng.random() < 0.5:  # gap in the top or bottom edge
                gx = int(rng.integers(x0, max(x0 + 1, x1 - 20)))
                gl = int(rng.uniform(0.06, 0.2) * bw)
                if rng.random() < 0.5:
                    frame[:y0 + 3 * t, gx:gx + gl] = 0
                else:
                    frame[y1 - 3 * t:, gx:gx + gl] = 0
            else:  # gap in the left or right edge
                gy = int(rng.integers(y0, max(y0 + 1, y1 - 20)))
                gl = int(rng.uniform(0.06, 0.2) * bh)
                if rng.random() < 0.5:
                    frame[gy:gy + gl, :x0 + 3 * t] = 0
                else:
                    frame[gy:gy + gl, x1 - 3 * t:] = 0
    block = np.maximum(block, frame)
    block = _limit(_rot(block, rng.uniform(-5, 5)), h, w)
    layer = _Layer(h, w)
    layer.put(block, *_anchor(rng, pen_alpha, h, w, block.shape[1] / _SS, block.shape[0] / _SS))
    return _ink(rng, layer.alpha(), h, w)


def _star(m, cx, cy, r, rot=0.0):
    pts = []
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.42
        a = rot + np.pi * k / 5 - np.pi / 2
        pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 255, cv2.LINE_AA)


def round_text_stamp_alpha(rng, h, w, pen_alpha, typeface) -> np.ndarray:
    R = rng.uniform(0.22, 0.35) * h
    rx, ry = R * rng.uniform(1.0, 1.2), R
    cx, cy = _anchor(rng, pen_alpha, h, w, 2 * rx, 2 * ry, 0.15)
    layer = _Layer(h, w)
    c = layer.c
    ctr = (int(round(cx * _SS)), int(round(cy * _SS)))
    t_out = rng.uniform(2.2, 3.8)
    cv2.ellipse(c, ctr, (int(rx * _SS), int(ry * _SS)), 0, 0, 360, 255, int(round(t_out * _SS)), cv2.LINE_AA)
    band = max(rng.uniform(0.2, 0.28) * R, 11.0)
    cv2.ellipse(c, ctr, (int((rx - band) * _SS), int((ry - band) * _SS)), 0, 0, 360, 255,
                int(round(rng.uniform(1.6, 2.6) * _SS)), cv2.LINE_AA)
    if rng.random() < 0.3:
        cv2.ellipse(c, ctr, (int((rx - band * 1.35) * _SS), int((ry - band * 1.35) * _SS)), 0, 0, 360, 255,
                    int(round(1.5 * _SS)), cv2.LINE_AA)
    cap = band * 0.52
    cache: dict = {}
    wt = rng.uniform(0.3, 0.8)

    def glyph(ch):
        if ch not in cache:
            cache[ch] = text_mask(ch, typeface, cap, wt, 1.5)
        return cache[ch]

    def arc(text, theta0, step, bottom):
        for k, ch in enumerate(text):
            if ch == " ":
                continue
            th = theta0 + step * (k + 0.5)
            ang = np.deg2rad(th)
            px, py = cx + rxm * np.sin(ang), cy - rym * np.cos(ang)
            g = _rot(glyph(ch), (180.0 - th) if bottom else -th)
            layer.put(g, px, py)

    def ring_text(n):
        words = []
        while sum(len(x) + 1 for x in words) < n + 1:
            words.append(_pw(rng, 3, 8).upper())
        return " ".join(words)[:n].strip()

    rxm, rym = rx - band * 0.52, ry - band * 0.52
    rm = 0.5 * (rxm + rym)
    sp = rng.uniform(150, 240)
    n1 = max(5, int(np.deg2rad(sp) * rm / (cap * 1.05)))
    arc(ring_text(n1), -sp / 2, sp / n1, False)
    if rng.random() < 0.65:
        sp2 = rng.uniform(100, 150)
        n2 = max(4, int(np.deg2rad(sp2) * rm / (cap * 1.05)))
        arc(ring_text(n2), 180 + sp2 / 2, -sp2 / n2, True)
        for th in (90, 270):  # separators between the two arcs
            a = np.deg2rad(th)
            _star(c, (cx + rxm * np.sin(a)) * _SS, (cy - rym * np.cos(a)) * _SS, cap * 0.35 * _SS)
    inner = min(rx, ry) - band - 4
    if rng.random() < 0.75:
        word = text_mask(_text(rng, "title"), typeface, inner * rng.uniform(0.28, 0.4), rng.uniform(0.5, 1.0), 1.8,
                         inner * 1.55)
        parts = [word]
        if rng.random() < 0.4:
            parts.append(text_mask(_text(rng, "num"), typeface, max(inner * 0.14, 6.0), 0.3, 1.5, inner * 1.3))
        layer.put(_rot(_stack(parts, "centre", int(inner * 0.1 * _SS)), rng.uniform(-10, 10)), cx, cy)
    else:  # emblem
        _star(c, ctr[0], ctr[1], inner * rng.uniform(0.35, 0.6) * _SS, rng.uniform(0, 1.2))
        if rng.random() < 0.5:
            cv2.circle(c, ctr, int(inner * 0.7 * _SS), 255, int(1.6 * _SS), cv2.LINE_AA)
    return _ink(rng, layer.alpha(), h, w)


def _mark(rng, hm: int) -> np.ndarray:
    kind = ("triangle", "parallelograms", "stripes", "hatched", "disc_bar")[int(rng.integers(0, 5))]
    wm = int(hm * rng.uniform(0.9, 1.6))
    m = np.zeros((hm, wm), np.uint8)
    if kind == "triangle":
        for k in range(int(rng.integers(1, 3))):
            ox = int(k * wm * 0.5)
            pts = [(ox, hm - 1), (ox + wm * 0.5, 0), (ox + wm * (0.5 if k else 1.0), hm - 1)]
            cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 255, cv2.LINE_AA)
    elif kind == "parallelograms":
        n = int(rng.integers(2, 4))
        bw_, sk = wm / (n * 1.4), hm * rng.uniform(0.25, 0.5)
        for k in range(n):
            x = k * bw_ * 1.4
            pts = [(x + sk, 0), (x + sk + bw_, 0), (x + bw_, hm - 1), (x, hm - 1)]
            cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 255, cv2.LINE_AA)
    elif kind == "stripes":
        n = int(rng.integers(3, 6))
        th = max(int(hm * 0.5 / n), 3 * _SS)
        sk = int(hm * rng.uniform(0, 0.4))
        for k in range(n):
            y = int(k * (hm - th) / max(n - 1, 1))
            cv2.fillPoly(m, [np.array([(sk, y), (wm - 1, y), (wm - 1 - sk, y + th), (0, y + th)], np.int32)], 255,
                         cv2.LINE_AA)
    elif kind == "hatched":
        cv2.rectangle(m, (0, 0), (wm - 1, hm - 1), 255, int(2 * _SS), cv2.LINE_AA)
        hatch = np.zeros_like(m)
        step = int(rng.uniform(3.2, 5.5) * _SS)
        for x in range(-hm, wm, step):
            cv2.line(hatch, (x, hm), (x + hm, 0), 255, int(1.5 * _SS), cv2.LINE_AA)
        m = np.maximum(m, hatch)
    else:
        cv2.circle(m, (hm // 2, hm // 2), hm // 2 - 1, 255, -1, cv2.LINE_AA)
        cv2.rectangle(m, (hm + 4 * _SS, hm // 2 - hm // 6), (wm + hm // 2, hm // 2 + hm // 6), 255, -1)
        m = m[:, :wm + hm // 2]
    return m


def logo_alpha(rng, h, w, pen_alpha, typeface) -> np.ndarray:
    hm = int(rng.uniform(0.10, 0.2) * h * _SS)
    mark = _mark(rng, hm)
    word = text_mask(_text(rng, "title" if rng.random() < 0.7 else "name"), typeface, hm / _SS * rng.uniform(0.5, 0.75),
                     rng.uniform(0.7, 1.0), 1.8, 0.55 * w)
    parts = [mark, word]
    if rng.random() < 0.3:
        parts.append(text_mask(_text(rng, "tok"), typeface, max(hm / _SS * 0.17, 6.5), 0.1, 1.5, word.shape[1] / _SS))
        word_col = _stack([word, parts[2]], "left", int(hm * 0.08))
        parts = [mark, word_col]
    if rng.random() < 0.4:
        parts = parts[::-1]
    gap = int(hm * rng.uniform(0.15, 0.35))
    H = max(p.shape[0] for p in parts)
    block = np.zeros((H, sum(p.shape[1] for p in parts) + gap), np.uint8)
    x = 0
    for p in parts:
        y = (H - p.shape[0]) // 2
        block[y:y + p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    block = _limit(_rot(block, rng.uniform(-4, 4)), h, w)
    layer = _Layer(h, w)
    layer.put(block, *_anchor(rng, pen_alpha, h, w, block.shape[1] / _SS, block.shape[0] / _SS))
    return _ink(rng, layer.alpha(), h, w)


STAMP_ELEMENTS = {"text": text_stamp_alpha, "framed": framed_stamp_alpha, "round_text": round_text_stamp_alpha,
                  "logo": logo_alpha}


# ------------------------------------------------------------------------------------- printed elements

def _hrule(layer: _Layer, x0, x1, y, t_px, dotted: bool, rng) -> None:
    c = layer.c
    t = max(int(round(t_px * _SS)), 3)
    if dotted:
        step = rng.uniform(3.5, 6.5) * _SS
        x = x0 * _SS
        while x < x1 * _SS:
            cv2.circle(c, (int(x), int(y * _SS)), max(t // 2 + 1, 2), 255, -1, cv2.LINE_AA)
            x += step
    else:
        cv2.line(c, (int(x0 * _SS), int(y * _SS)), (int(x1 * _SS), int(y * _SS)), 255, t, cv2.LINE_AA)


def printed_alpha(rng, h, w, pen_alpha, typeface, style: str | None = None) -> np.ndarray:
    pix = np.flatnonzero(pen_alpha >= MASK_T)
    ay, ax = divmod(int(rng.choice(pix)), w) if pix.size else (h // 2, w // 2)
    if pix.size:
        ys = pix // w
        ytop, ybot = float(ys.min()), float(ys.max())
    else:
        ytop, ybot = h * 0.3, h * 0.7
    layer = _Layer(h, w)
    use = {"form": rng.random() < 0.55, "sigline": rng.random() < 0.4, "lines": rng.random() < 0.55,
           "box": rng.random() < 0.18}
    if style == "form":
        use.update(form=True, lines=bool(rng.random() < 0.5), sigline=False)
    elif not any(use.values()):
        use["form"] = True
    if use["form"]:
        cap = rng.uniform(0.045, 0.07) * h
        for _ in range(int(rng.integers(1, 3))):
            lab = text_mask(f"{_pw(rng, 3, 9).capitalize()}:", typeface, cap, rng.uniform(0, 0.35), 1.4, 0.4 * w)
            y = float(np.clip(ay + rng.uniform(-0.12, 0.12) * h, cap + 2, h - 4))
            x = float(np.clip(ax - rng.uniform(0.05, 0.4) * w, 4, w * 0.5))
            layer.put(lab, x + lab.shape[1] / _SS / 2, y - cap / 2)
            _hrule(layer, x + lab.shape[1] / _SS + 3, min(w - 4, x + lab.shape[1] / _SS + rng.uniform(0.25, 0.6) * w), y,
                   rng.uniform(1.2, 2.0), rng.random() < 0.35, rng)
            ay = ay + int(rng.uniform(0.1, 0.2) * h)
            ay = min(ay, h - 6)
    if use["sigline"]:
        y = float(np.clip(rng.uniform(ybot - 0.35 * (ybot - ytop), ybot + 0.08 * h), 6, h - 6))
        x0 = float(np.clip(ax - rng.uniform(0.2, 0.5) * w, 4, w * 0.5))
        _hrule(layer, x0, min(w - 4, x0 + rng.uniform(0.35, 0.7) * w), y, rng.uniform(1.2, 2.0), rng.random() < 0.5, rng)
        if rng.random() < 0.5:
            layer.put(text_mask("x", typeface, 0.05 * h, 0.2, 1.4), x0 + 6, y - 0.03 * h)
    if use["lines"]:
        n = int(rng.integers(1, 4))
        cap = rng.uniform(0.04, 0.06) * h
        y = float(np.clip(ytop + rng.uniform(0.0, 1.0) * (ybot - ytop), cap + 2, h - 3 * cap))
        x = float(np.clip(rng.uniform(0.02, 0.35) * w, 3, w))
        for _ in range(n):
            s = text_mask(_sentence(rng, int(rng.integers(3, 8))), typeface, cap, rng.uniform(0, 0.25), 1.3,
                          min(0.95 * w - x, 0.9 * w))
            layer.put(s, x + s.shape[1] / _SS / 2, y)
            y += cap * rng.uniform(1.6, 2.1)
            if y > h - cap:
                break
    if use["box"]:
        t = max(int(rng.uniform(1.2, 1.8) * _SS), 3)
        x0, x1 = int(rng.uniform(0.02, 0.2) * w * _SS), int(rng.uniform(0.6, 0.98) * w * _SS)
        y0, y1 = int(rng.uniform(0.05, 0.3) * h * _SS), int(rng.uniform(0.6, 0.95) * h * _SS)
        cv2.rectangle(layer.c, (x0, y0), (x1, y1), 255, t, cv2.LINE_AA)
        if rng.random() < 0.6:
            yy = int(rng.uniform(0.35, 0.65) * (y0 + y1))
            cv2.line(layer.c, (x0, yy), (x1, yy), 255, t, cv2.LINE_AA)
        if rng.random() < 0.5:
            xx = int(rng.uniform(0.3, 0.7) * (x0 + x1))
            cv2.line(layer.c, (xx, y0), (xx, y1), 255, t, cv2.LINE_AA)
    a = layer.alpha()
    return np.clip(a * (0.9 + 0.1 * _smooth_noise(rng, h, w, 8)), 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------------------------- acquisition

def draw_acquisition(rng, kinds=None) -> dict:
    """All parameters are drawn in a fixed order; ``kinds`` (or a random subset) only selects which apply."""
    p = {
        "halftone": dict(period=float(rng.uniform(2.6, 4.0)), theta=float(rng.uniform(0, np.pi / 2)),
                         softness=float(rng.uniform(3.0, 6.0)), keep_colour=float(rng.uniform(0.0, 0.6))),
        "photo": dict(gains=[float(rng.uniform(0.94, 1.0)), float(rng.uniform(0.88, 0.97)), float(rng.uniform(0.74, 0.92))],
                      grad_angle=float(rng.uniform(0, 2 * np.pi)), grad=float(rng.uniform(0.1, 0.3)),
                      blur=float(rng.uniform(0.5, 1.1)), vignette=float(rng.uniform(0.0, 0.2))),
        "blur": dict(factor=float(rng.uniform(0.42, 0.75))),
        "jpeg": dict(quality=int(rng.integers(35, 80))),
    }
    pick = rng.random(len(ACQ_KINDS))
    n = int(rng.integers(1, 3))
    if kinds is None:
        kinds = [ACQ_KINDS[i] for i in np.argsort(pick)[:n]]
    p["kinds"] = [k for k in ACQ_KINDS if k in set(kinds)]
    return p


def acquisition(img: np.ndarray, params: dict) -> np.ndarray:
    """Photocopy / phone-photo / resampling / JPEG effects on an RGB uint8 image."""
    kinds = params["kinds"]
    if not kinds:
        return img
    h, w = img.shape[:2]
    x = img.astype(np.float32)
    if "photo" in kinds:
        q = params["photo"]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = ((xx / w - 0.5) * np.cos(q["grad_angle"]) + (yy / h - 0.5) * np.sin(q["grad_angle"]))
        r2 = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) * 2
        illum = 1.0 - q["grad"] * (u + 0.5) - q["vignette"] * r2
        x = x * np.array(q["gains"], np.float32)[None, None, :] * illum[..., None]
        x = cv2.GaussianBlur(x, (0, 0), q["blur"])
    if "halftone" in kinds:
        q = params["halftone"]
        lum = x @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
        paper = float(np.percentile(lum[::4, ::4], 95))
        ln = np.clip(lum / max(paper, 0.3), 0.0, 1.0)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        k = 2 * np.pi / q["period"]
        u = (xx * np.cos(q["theta"]) + yy * np.sin(q["theta"])) * k
        v = (-xx * np.sin(q["theta"]) + yy * np.cos(q["theta"])) * k
        thr = 0.04 + 0.92 * (0.5 + 0.25 * (np.cos(u) + np.cos(v)))
        ht = np.clip((ln - thr) * q["softness"] + 0.5, 0.0, 1.0)
        scale = (ht / np.maximum(ln, 0.05))[..., None]
        x = q["keep_colour"] * np.clip(x * scale, 0, 255) + (1 - q["keep_colour"]) * (ht[..., None] * 255.0)
    if "blur" in kinds:
        f = params["blur"]["factor"]
        small = cv2.resize(x, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.clip(np.round(x), 0, 255).astype(np.uint8)
    if "jpeg" in kinds:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, params["jpeg"]["quality"]])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(out)


# ------------------------------------------------------------------------------------- cases

def _build(pen_src, scenario, mixture, seed, typeface, size, clean) -> Example:
    if typeface not in TYPEFACES:
        raise ValueError(typeface)
    spec = E007_SCENARIOS[scenario]
    h, w = size
    pen_a = place_pen(pen_src, np.random.default_rng([seed, 7919]), size)
    st = pr = None
    if spec["element"]:
        kid = STAMP_KINDS.index(spec["element"])
        st = STAMP_ELEMENTS[spec["element"]](np.random.default_rng([seed, kid, 7920]), h, w, pen_a, typeface)
    if spec.get("printed"):
        pr = printed_alpha(np.random.default_rng([seed, 271828]), h, w, pen_a, typeface, spec.get("print_style"))
    look = np.random.default_rng([seed, list(E007_SCENARIOS).index(scenario), MIXTURES.index(mixture), 104723])
    colours = {"pen": _jitter_colour(look, PEN_COLOURS[spec["pen"]]),
               "stamp": _jitter_colour(look, STAMP_COLOURS[spec["stamp"]]) if spec["stamp"] else (0, 0, 0),
               "print": _jitter_colour(look, PRINT_COLOURS["black"], 3)}
    if clean:
        st = pr = None
    ex = composite(pen_a, st, pr, colours, mixture, look)
    params = draw_acquisition(np.random.default_rng([seed, 4242]), spec.get("acq", ()))
    ex.image = acquisition(ex.image, params)
    ex.meta.update(scenario=scenario, group=spec["group"], seed=seed, typeface=typeface, generator_version=GENERATOR_VERSION,
                   elements=[] if clean else ([spec["element"]] if spec["element"] else []) + (["printed"] if spec.get("printed") else []),
                   acquisition=params["kinds"], clean_counterpart=clean)
    return ex


def eval_case(pen_src: np.ndarray, scenario: str, mixture: str, seed: int, typeface: str, size=SIZE) -> Example:
    """Deterministic evaluation case. Pen placement depends on ``seed`` only; the stamp shape on
    (seed, element kind), so scenarios that differ only in colour share geometry."""
    return _build(pen_src, scenario, mixture, seed, typeface, size, False)


def clean_counterpart(pen_src: np.ndarray, scenario: str, mixture: str, seed: int, typeface: str, size=SIZE) -> Example:
    """The same render with stamp and print alphas zeroed (identical rng consumption and acquisition)."""
    return _build(pen_src, scenario, mixture, seed, typeface, size, True)


def train_example(pen_src: np.ndarray, seed: int, size=SIZE) -> Example:
    rng = np.random.default_rng([seed, 70077])
    h, w = size
    pen_a = place_pen(pen_src, rng, size)
    elements, typefaces = [], []
    stamped = printed = False
    if rng.random() < 0.85:
        stamped = bool(rng.random() < 0.75)
        printed = bool(rng.random() < 0.5)
        if not stamped and not printed:
            printed = True
    st = pr = None
    if stamped:
        first = str(rng.choice(STAMP_KINDS, p=[0.3, 0.25, 0.25, 0.2]))
        kinds = [first]
        if rng.random() < 0.2:
            kinds.append(str(rng.choice([k for k in STAMP_KINDS if k != first])))
        st = np.zeros((h, w), np.float32)
        for k in kinds:
            tf = str(rng.choice(TRAIN_TYPEFACES))
            st = np.maximum(st, STAMP_ELEMENTS[k](rng, h, w, pen_a, tf))
            elements.append(k)
            typefaces.append(tf)
    if printed:
        tf = str(rng.choice(TRAIN_TYPEFACES))
        pr = printed_alpha(rng, h, w, pen_a, tf)
        elements.append("printed")
        typefaces.append(tf)
    pen_name = str(rng.choice(list(PEN_COLOURS)))
    names = list(STAMP_COLOURS)
    p = {"red": .12, "blue": .12, "violet": .08, "green": .08, "cyan_blue": .12, "black": .28, "gray": .20}
    stamp_name = str(rng.choice(names, p=[p[n] for n in names]))
    same = bool(stamped and rng.random() < 0.22)
    stamp_rgb = PEN_COLOURS[pen_name] if same else STAMP_COLOURS[stamp_name]
    if same:
        stamp_name = pen_name if pen_name in STAMP_COLOURS else f"pen:{pen_name}"
    if rng.random() < 0.15:
        print_name, print_rgb = "blue", PRINT_BLUE
    else:
        print_name = str(rng.choice(list(PRINT_COLOURS)))
        print_rgb = PRINT_COLOURS[print_name]
    colours = {"pen": _jitter_colour(rng, PEN_COLOURS[pen_name], 10), "stamp": _jitter_colour(rng, stamp_rgb, 10),
               "print": _jitter_colour(rng, print_rgb, 4)}
    strength = float(rng.uniform(0.35, 0.8)) if (stamped and rng.random() < 0.22) else 1.0
    ex = composite(pen_a, st, pr, colours, str(rng.choice(MIXTURES)), rng, strength=strength,
                   grayscale=bool(rng.random() < 0.05))
    acq = draw_acquisition(np.random.default_rng([seed, 4243]), None if rng.random() < 0.35 else ())
    ex.image = acquisition(ex.image, acq)
    ex.meta.update(seed=seed, generator_version=GENERATOR_VERSION, elements=elements, typefaces=typefaces,
                   stamped=stamped, printed=printed, clean_control=not (stamped or printed), pen_colour=pen_name,
                   stamp_colour=stamp_name if stamped else None, stamp_same_as_pen=same,
                   print_colour=print_name if printed else None, acquisition=acq["kinds"])
    return ex


def eval_plan(insts: list[dict], role: str) -> list[dict]:
    """(instance, scenario, mixture, typeface, seed) cases for the 'selection' or 'diagnostic' role.

    One mixture per instance (alternating by instance index); typeface per instance: selection cycles
    TRAIN_TYPEFACES; diagnostic uses HELDOUT_TYPEFACE for odd instance indices and cycles
    TRAIN_TYPEFACES for even ones. seed = SEED_BASE[role] + 10*i + mixture_index, shared by all
    scenarios of the instance (so colour variants share geometry)."""
    if role not in ("selection", "diagnostic"):
        raise ValueError(role)
    plan = []
    for i, inst in enumerate(insts):
        mi = i % len(MIXTURES)
        if role == "selection":
            tf = TRAIN_TYPEFACES[i % len(TRAIN_TYPEFACES)]
        else:
            tf = HELDOUT_TYPEFACE if i % 2 else TRAIN_TYPEFACES[(i // 2) % len(TRAIN_TYPEFACES)]
        seed = SEED_BASE[role] + i * 10 + mi
        for scen in E007_SCENARIOS:
            plan.append({"instance": i, "writer": inst["writer"], "path": inst["path"], "sha256": inst["sha256"],
                         "scenario": scen, "mixture": MIXTURES[mi], "typeface": tf, "seed": seed})
    return plan
