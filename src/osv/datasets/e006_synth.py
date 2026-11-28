"""E006 synthetic overlaps: real handwriting strokes (Mendeley v1) + procedural stamps/print.

Research data generator for experiment E006 (role-aware ink segmentation). Not a product path.

Supervision (fixed in the E006 protocol before training):

* Layers are rendered separately, so every pixel carries **latent layer masks** (``pen``,
  ``stamp``, ``print``: the layer's drawn coverage >= 0.5, as in the M1b matrix). Several masks
  can be true at the same pixel; a true rendered overlap is ``pen & (stamp | print)``. No layer
  is relabelled as another because it was rendered last.
* **Visible contribution** of each layer is recorded separately. Under ``multiplicative``
  mixing every layer contributes (optical densities add). Under ``alpha_over_scan`` a later
  layer hides earlier ones; a latent pixel whose transmitted share is < 0.5 is **hidden**.
  ``hidden`` is the fourth target: "some ink is here but cannot be seen", i.e. where any model
  output is a guess and the estimator must stay ``ambiguous``.
* Handwriting alpha is **estimated** from a clean Mendeley scan (darkness relative to the
  scan's paper level). It is label noise, not human annotation: faint stroke edges and scanner
  noise are thresholded, and the original pen colour is replaced by an assigned colour.

Splits: only E004 development writers are used for training. E004 validation writers are split
deterministically (by ``sha256("E006:<writer>")``) into a *selection* and a *diagnostic* half
before any example is generated. E004 test writers are refused by :func:`allowed_writers`.
Stamp geometry family ``rect`` is withheld from training and selection.

Inputs to any estimator are the image only. Masks, scenario names and metadata are for
training targets and metrics.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from osv.datasets.synthetic_fixtures import _SS, _downsample, _jitter_colour, _smooth_noise, _stamp_alpha
from osv.datasets.synthetic_matrix import _printed_alpha, _rect_stamp_alpha, _shift
from osv.preprocessing.image_io import load_image

GENERATOR_VERSION = "e006-0.1.0"
SIZE = (256, 512)  # H, W working resolution (training crops)
MASK_T = 0.5
FAMILIES = ("round", "oval", "rect")
TRAIN_FAMILIES = ("round", "oval")
HELDOUT_FAMILY = "rect"
MIXTURES = ("multiplicative", "alpha_over_scan")
TARGETS = ("pen", "stamp", "print", "hidden")
SPLIT_SALT = "E006"

PEN_COLOURS = {"black": (32, 32, 38), "blue": (52, 72, 192), "dark_blue": (30, 48, 150),
               "navy": (34, 40, 118), "violet": (96, 40, 150)}
STAMP_COLOURS = {"red": (200, 42, 52), "blue": (52, 72, 192), "violet": (128, 60, 176), "green": (40, 140, 84),
                 "cyan_blue": (38, 112, 206), "black": (32, 32, 38), "gray": (118, 118, 122)}
PRINT_COLOURS = {"black": (24, 24, 28), "dark_gray": (70, 70, 74)}

# Evaluation scenarios (selection and diagnostic). Colours are fixed; group = reporting stratum.
SCENARIOS: dict[str, dict] = {
    "dc_red_stamp_black_pen": dict(pen="black", stamp="red", group="different_colour"),
    "dc_blue_stamp_black_pen": dict(pen="black", stamp="blue", group="different_colour"),
    "dc_blue_stamp_black_pen_printed": dict(pen="black", stamp="blue", printed=True, group="different_colour"),
    "rr_blue_pen_black_stamp": dict(pen="blue", stamp="black", group="role_reversed"),
    "rr_blue_pen_gray_stamp": dict(pen="blue", stamp="gray", group="role_reversed"),
    "rr_violet_pen_black_stamp": dict(pen="violet", stamp="black", group="role_reversed"),
    "rr_blue_pen_black_stamp_printed": dict(pen="blue", stamp="black", printed=True, group="role_reversed"),
    "sc_blue_pen_blue_stamp": dict(pen="blue", stamp="blue", group="same_colour"),
    "sc_black_pen_black_stamp": dict(pen="black", stamp="black", group="same_colour"),
    "sim_navy_pen_cyan_stamp": dict(pen="navy", stamp="cyan_blue", group="similar_colour"),
    "un_black_pen": dict(pen="black", stamp=None, group="unstamped"),
    "un_blue_pen": dict(pen="blue", stamp=None, group="unstamped"),
    "unp_black_pen_printed": dict(pen="black", stamp=None, printed=True, group="unstamped_printed"),
    "unp_blue_pen_printed": dict(pen="blue", stamp=None, printed=True, group="unstamped_printed"),
}
ROLE_SWAP_PAIRS = (("dc_blue_stamp_black_pen", "rr_blue_pen_black_stamp"),
                   ("dc_blue_stamp_black_pen_printed", "rr_blue_pen_black_stamp_printed"))

SEED_BASE = {"train": 1_000_000, "selection": 2_000_000, "diagnostic": 3_000_000}


# ------------------------------------------------------------------------------------- splits

def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def split_validation(validation_writers) -> dict[str, list[str]]:
    """Deterministic selection/diagnostic halves of the E004 validation writers."""
    order = sorted(validation_writers, key=lambda w: _h(f"{SPLIT_SALT}:{w}"))
    half = (len(order) + 1) // 2
    return {"selection": sorted(order[:half]), "diagnostic": sorted(order[half:])}


def allowed_writers(splits: dict) -> dict[str, list[str]]:
    """E006 writer roles from the frozen E004 splits. The E004 test partition is never returned."""
    parts = splits["partitions"]
    val = split_validation(parts["validation"])
    out = {"train": sorted(parts["development"]), **val}
    test = set(parts["test"])
    for role, ws in out.items():
        if test & set(ws):
            raise RuntimeError(f"E004 test writers leaked into E006 {role}")
    return out


def instances(manifest: dict, writers, per_writer: int | None, salt: str) -> list[dict]:
    """Eligible signing instances of the given writers, ordered by a salted content hash."""
    ws = set(writers)
    by_writer: dict[str, list[dict]] = {}
    for r in manifest["records"]:
        if r["excluded"] is None and r["writer"] in ws:
            by_writer.setdefault(r["writer"], []).append(r)
    out = []
    for w in sorted(by_writer):
        recs = sorted(by_writer[w], key=lambda r: _h(f"{salt}:{r['sha256']}"))
        out += [{"writer": w, "path": r["path"], "sha256": r["sha256"]} for r in recs[:per_writer]]
    return out


def allocation_record(manifest: dict, splits: dict) -> dict:
    """Exact E006 allocation: writers per role, instances, hashes. Written before training."""
    roles = allowed_writers(splits)
    sel = instances(manifest, roles["selection"], 1, "E006-selection")
    diag = instances(manifest, roles["diagnostic"], 2, "E006-diagnostic")
    train = instances(manifest, roles["train"], None, "E006-train")
    canon = lambda obj: _h(json.dumps(obj, sort_keys=True, separators=(",", ":")))  # noqa: E731
    return {
        "rule": "validation writers ordered by sha256('E006:<writer>'); first half selection, second half diagnostic",
        "writers": {k: len(v) for k, v in roles.items()},
        "writer_lists_sha256": {k: canon(v) for k, v in roles.items()},
        "instances": {"train": len(train), "selection": len(sel), "diagnostic": len(diag)},
        "instance_lists_sha256": {"train": canon(train), "selection": canon(sel), "diagnostic": canon(diag)},
        "selection_instances": sel, "diagnostic_instances": diag,
        "e004_test_writers_used": 0,
    }


# ------------------------------------------------------------------------------------- pen alpha

def pen_alpha_from_scan(rgb: np.ndarray) -> np.ndarray:
    """Estimated handwriting coverage from a clean scan (label noise, not annotation)."""
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    paper = float(np.percentile(luma, 95))
    dark_px = luma[luma < paper - 40]
    dark = float(np.percentile(dark_px, 2)) if dark_px.size > 50 else paper - 120
    alpha = np.clip((paper - luma) / max(paper - dark, 30.0), 0.0, 1.0)
    alpha[alpha < 0.1] = 0.0
    return alpha


def place_pen(alpha_src: np.ndarray, rng: np.random.Generator, size=SIZE) -> np.ndarray:
    """Crop the content box, rescale (stroke width varies) and place it on the working canvas."""
    h, w = size
    ys, xs = np.nonzero(alpha_src >= 0.3)
    out = np.zeros((h, w), np.float32)
    if ys.size == 0:
        return out
    y0, y1 = max(0, ys.min() - 4), min(alpha_src.shape[0], ys.max() + 5)
    x0, x1 = max(0, xs.min() - 4), min(alpha_src.shape[1], xs.max() + 5)
    crop = alpha_src[y0:y1, x0:x1]
    ch, cw = crop.shape
    target_w = rng.uniform(0.5, 0.92) * w
    s = min(target_w / cw, 0.88 * h / ch)
    s = float(np.clip(s * rng.uniform(0.85, 1.0), 0.3, 1.3))
    nh, nw = max(1, int(round(ch * s))), max(1, int(round(cw * s)))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    nh, nw = min(nh, h), min(nw, w)
    oy = int(rng.integers(0, h - nh + 1))
    ox = int(rng.integers(0, w - nw + 1))
    out[oy:oy + nh, ox:ox + nw] = small[:nh, :nw]
    return out


# ------------------------------------------------------------------------------------- stamps

def _oval_stamp_alpha(rng: np.random.Generator, h: int, w: int, pen_alpha: np.ndarray) -> np.ndarray:
    """Elliptical stamp: double border, dash text along the ring, a pictorial emblem and text rows."""
    pen_pixels = np.flatnonzero(pen_alpha >= MASK_T)
    anchor = int(rng.choice(pen_pixels)) if pen_pixels.size else (h // 2) * w + w // 2
    ay, ax = divmod(anchor, w)
    ry = rng.uniform(0.25, 0.36) * h
    rx = ry * rng.uniform(1.3, 1.8)
    ang = rng.uniform(0, 2 * np.pi)
    off = rng.uniform(0.1, 0.5) * ry
    cx, cy = ax + off * np.cos(ang), ay + off * np.sin(ang)
    rot = rng.uniform(-15, 15)
    canvas = np.zeros((h * _SS, w * _SS), np.uint8)
    c = (int(round(cx * _SS)), int(round(cy * _SS)))
    t_out = rng.uniform(2.5, 4.0)
    cv2.ellipse(canvas, c, (int(rx * _SS), int(ry * _SS)), rot, 0, 360, 255, int(round(t_out * _SS)), cv2.LINE_AA)
    inner = rng.uniform(11, 15)
    cv2.ellipse(canvas, c, (int((rx - inner) * _SS), int((ry - inner) * _SS)), rot, 0, 360, 255,
                int(round(1.5 * _SS)), cv2.LINE_AA)
    # dash "text" along the ring band
    n = int(rng.integers(22, 34))
    rr = np.deg2rad(rot)
    for k in range(n):
        th = 2 * np.pi * k / n
        bx, by = (rx - inner / 2) * np.cos(th), (ry - inner / 2) * np.sin(th)
        px, py = cx + bx * np.cos(rr) - by * np.sin(rr), cy + bx * np.sin(rr) + by * np.cos(rr)
        L = rng.uniform(2.0, 3.5)
        dx, dy = -np.sin(th + rr) * L, np.cos(th + rr) * L
        cv2.line(canvas, (int((px - dx) * _SS), int((py - dy) * _SS)), (int((px + dx) * _SS), int((py + dy) * _SS)),
                 255, int(round(1.3 * _SS)), cv2.LINE_AA)
    # pictorial emblem: an irregular filled blob with a star-like outline
    k = int(rng.integers(5, 9))
    angles = np.sort(rng.uniform(0, 2 * np.pi, k))
    er = rng.uniform(0.25, 0.4) * ry
    pts = np.stack([cx + er * rng.uniform(0.5, 1.0, k) * np.cos(angles),
                    cy - 0.25 * ry + er * rng.uniform(0.5, 1.0, k) * np.sin(angles)], 1)
    cv2.fillPoly(canvas, [np.round(pts * _SS).astype(np.int32)], 255, cv2.LINE_AA)
    # two text rows below the emblem
    for r in range(2):
        yy = cy + 0.25 * ry + r * 8
        x, xe = cx - 0.55 * rx, cx + 0.55 * rx
        while x < xe:
            d = rng.uniform(3, 7)
            cv2.rectangle(canvas, (int(x * _SS), int((yy - 2) * _SS)), (int(min(x + d, xe) * _SS), int((yy + 2) * _SS)),
                          255, -1)
            x += d + rng.uniform(1.5, 3.0)
    alpha = _downsample(canvas, h, w)
    texture = 0.65 + 0.35 * _smooth_noise(rng, h, w, 6)
    dropout = (_smooth_noise(rng, h, w, 3) > 0.12).astype(np.float32)
    return np.clip(alpha * texture * dropout, 0.0, 1.0)


def stamp_alpha(family: str, rng: np.random.Generator, h: int, w: int, pen_alpha: np.ndarray) -> np.ndarray:
    if family == "round":
        return _stamp_alpha(rng, h, w, pen_alpha)
    if family == "rect":
        return _rect_stamp_alpha(rng, h, w, pen_alpha)
    if family == "oval":
        return _oval_stamp_alpha(rng, h, w, pen_alpha)
    raise ValueError(family)


# ------------------------------------------------------------------------------------- compositing

@dataclass
class Example:
    image: np.ndarray  # RGB uint8
    targets: np.ndarray  # (4, H, W) bool: pen, stamp, print, hidden (multilabel)
    alphas: dict  # latent coverages per layer (float32)
    visible: dict  # visible contribution per layer (float32)
    meta: dict = field(default_factory=dict)

    @property
    def pen(self):
        return self.targets[0]

    @property
    def stamp(self):
        return self.targets[1]

    @property
    def print_(self):
        return self.targets[2]

    @property
    def hidden(self):
        return self.targets[3]


def composite(pen_a: np.ndarray, stamp_a: np.ndarray | None, print_a: np.ndarray | None, colours: dict,
              mixture: str, rng: np.random.Generator, strength: float = 1.0, jpeg_quality: int | None = None,
              grayscale: bool = False) -> Example:
    h, w = pen_a.shape
    zeros = np.zeros((h, w), np.float32)
    stamp_a = zeros if stamp_a is None else stamp_a
    print_a = zeros if print_a is None else print_a
    paper = np.array(_jitter_colour(rng, (243, 240, 232), 4), np.float32)
    illum = 1.0 + 0.025 * (_smooth_noise(rng, h, w, 60) - 0.5)
    meta = {"mixture": mixture, "paper_rgb": paper.tolist(), "strength": round(strength, 4), "colours": colours}
    eff = {"pen": pen_a, "stamp": stamp_a * strength, "print": print_a}
    visible = {}
    hidden = np.zeros((h, w), bool)
    if mixture == "multiplicative":
        img = paper[None, None, :] * illum[..., None]
        for name in ("print", "pen", "stamp"):
            t = np.clip(np.array(colours[name], np.float32) / 255.0, 0.02, 1.0)
            img = img * t[None, None, :] ** eff[name][..., None]
            visible[name] = eff[name].copy()
        img = cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0.0, 1.5, (h, w, 3)).astype(np.float32)
        meta["layer_order"] = "densities_add"
    else:
        fibre = 3.0 * (_smooth_noise(rng, h, w, 2) - 0.5)
        base = (paper[None, None, :] * illum[..., None] + fibre[..., None]) / 255.0
        order = ["print"] + (["pen", "stamp"] if rng.random() < 0.5 else ["stamp", "pen"])
        ops = {"pen": float(rng.uniform(0.92, 0.98)), "stamp": float(rng.uniform(0.70, 0.90)), "print": 0.95}
        cover = {n: eff[n] * ops[n] for n in order}
        for i, name in enumerate(order):
            col = np.array(colours[name], np.float32)[None, None, :] / 255.0
            base = base * (1.0 - cover[name][..., None]) + col * cover[name][..., None]
            above = np.ones((h, w), np.float32)
            for other in order[i + 1:]:
                above *= 1.0 - cover[other]
            visible[name] = cover[name] * above
            hidden |= ({"pen": pen_a, "stamp": stamp_a, "print": print_a}[name] >= MASK_T) & (above < 0.5)
        gamma, gain = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.97, 1.02))
        img = 255.0 * gain * np.clip(base, 0.0, 1.0) ** gamma
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.9)
        sh = float(rng.uniform(0.15, 0.4))
        img[..., 0] = _shift(img[..., 0], sh)
        img[..., 2] = _shift(img[..., 2], -sh)
        img = img + rng.normal(0.0, 2.0, img.shape).astype(np.float32)
        meta.update(layer_order="_over_".join(reversed(order)), opacities=ops)
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    if grayscale:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = np.repeat(g[..., None], 3, axis=2)
    if jpeg_quality is not None:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    meta.update(jpeg_quality=jpeg_quality, grayscale=grayscale)
    targets = np.stack([pen_a >= MASK_T, stamp_a >= MASK_T, print_a >= MASK_T, hidden])
    return Example(np.ascontiguousarray(img), targets, {"pen": pen_a, "stamp": stamp_a, "print": print_a},
                   visible, meta)


# ------------------------------------------------------------------------------------- cases

def load_pen_source(root: Path, inst: dict) -> np.ndarray:
    loaded = load_image(Path(root) / inst["path"])
    if loaded.sha256 != inst["sha256"]:
        raise RuntimeError(f"{inst['path']} changed after the manifest was frozen")
    return pen_alpha_from_scan(loaded.rgb)


def eval_case(pen_src: np.ndarray, scenario: str, mixture: str, family: str, seed: int, size=SIZE) -> Example:
    """A fixed evaluation case. Shapes depend on (seed, family) only, so role-swap pairs share
    the pen placement, the stamp shape and the printed layout."""
    spec = SCENARIOS[scenario]
    h, w = size
    fam_id = FAMILIES.index(family)
    shape_rng = np.random.default_rng([seed, fam_id, 7919])
    look_rng = np.random.default_rng([seed, list(SCENARIOS).index(scenario), MIXTURES.index(mixture), 104723])
    pen_a = place_pen(pen_src, shape_rng, size)
    st = stamp_alpha(family, shape_rng, h, w, pen_a) if spec["stamp"] else None
    pr = _printed_alpha(np.random.default_rng([seed, fam_id, 271828]), h, w, pen_a)[0] if spec.get("printed") else None
    colours = {"pen": _jitter_colour(look_rng, PEN_COLOURS[spec["pen"]]),
               "stamp": _jitter_colour(look_rng, STAMP_COLOURS[spec["stamp"]]) if spec["stamp"] else (0, 0, 0),
               "print": _jitter_colour(look_rng, PRINT_COLOURS["black"], 3)}
    ex = composite(pen_a, st, pr, colours, mixture, look_rng)
    ex.meta.update(scenario=scenario, group=spec["group"], family=family if spec["stamp"] else "none", seed=seed,
                   generator_version=GENERATOR_VERSION)
    return ex


def train_example(pen_src: np.ndarray, seed: int, size=SIZE) -> Example:
    """Random role/colour/mixture assignment, training families only."""
    rng = np.random.default_rng([seed, 31337])
    h, w = size
    pen_a = place_pen(pen_src, rng, size)
    stamped = rng.random() < 0.8
    printed = rng.random() < 0.4
    family = str(rng.choice(TRAIN_FAMILIES))
    st = stamp_alpha(family, rng, h, w, pen_a) if stamped else None
    pr = _printed_alpha(rng, h, w, pen_a)[0] if printed else None
    pen_name = str(rng.choice(list(PEN_COLOURS)))
    if stamped and rng.random() < 0.15:
        stamp_rgb = PEN_COLOURS[pen_name]  # same colour as the pen
    else:
        stamp_rgb = STAMP_COLOURS[str(rng.choice(list(STAMP_COLOURS)))]
    colours = {"pen": _jitter_colour(rng, PEN_COLOURS[pen_name], 10), "stamp": _jitter_colour(rng, stamp_rgb, 10),
               "print": _jitter_colour(rng, PRINT_COLOURS[str(rng.choice(list(PRINT_COLOURS)))], 4)}
    strength = float(rng.uniform(0.35, 0.8)) if (stamped and rng.random() < 0.2) else 1.0
    jpeg = int(rng.integers(55, 91)) if rng.random() < 0.2 else None
    ex = composite(pen_a, st, pr, colours, str(rng.choice(MIXTURES)), rng, strength=strength,
                   jpeg_quality=jpeg, grayscale=bool(rng.random() < 0.05))
    ex.meta.update(family=family if stamped else "none", seed=seed, stamped=stamped, printed=printed)
    return ex


def eval_plan(insts: list[dict], role: str) -> list[dict]:
    """All (instance, scenario, mixture, family, seed) cases for selection or diagnostic.

    Family per (instance, mixture) cycles through the allowed families, so each role-swap pair
    shares its family. Selection never uses the withheld family."""
    fams = TRAIN_FAMILIES if role == "selection" else FAMILIES
    plan = []
    for i, inst in enumerate(insts):
        for mi, mix in enumerate(MIXTURES):
            family = fams[(i * len(MIXTURES) + mi) % len(fams)]
            seed = SEED_BASE[role] + i * 10 + mi
            for scen in SCENARIOS:
                plan.append({"instance": i, "writer": inst["writer"], "path": inst["path"], "sha256": inst["sha256"],
                             "scenario": scen, "mixture": mix, "family": family, "seed": seed})
    return plan
