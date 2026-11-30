"""E007 synthetic evaluation: extraction policy and matched data-recipe arms (RESEARCH ONLY).

Arms (protocol ``docs/research/E007_PROTOCOL.md``):

* ``A``      frozen E006 checkpoint, original E006 deletion policy (frozen thresholds); kept = ink not deleted.
* ``B``      frozen E006 checkpoint, extraction policy.
* ``C_ctrl`` E006 fine-tuned on the E006 recipe, extraction policy.
* ``C``      E006 fine-tuned on the 50/50 E006 + E007 letterform recipe, extraction policy.
* ``oracle`` true pen mask (UNAVAILABLE IN REAL USE; shows the representation limit).

Every arm sees the identical case image; ground truth is read only after the arm has produced its keep mask.

    python -m osv.evaluation.e007 --config experiments/configs/E007-letterform-extraction.json \
        --out experiments/results/e007/synthetic
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from osv.datasets import e006_synth as E6
from osv.datasets import e007_synth as E7
from osv.evaluation.e007_metrics import extraction_metrics, oracle_keep, summarise, worst_cases

ARMS = ("A", "B", "C_ctrl", "C", "oracle")
MODEL_ARMS = {"A": "e006", "B": "e006", "C_ctrl": "c_ctrl", "C": "c"}


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_models(cfg: dict, device: str):
    """Frozen checkpoints for E006, C-ctrl and C, each verified by its recorded hash."""
    from osv.segmentation.learned_unet import load_checkpoint
    models = {}
    for key in ("e006", "c_ctrl", "c"):
        spec = cfg["frozen_checkpoints"][key]
        if sha256_file(spec["path"]) != spec["sha256"]:
            raise RuntimeError(f"{key}: checkpoint differs from the frozen record")
        models[key], _ = load_checkpoint(spec["path"], device)
    return models


def e006_params(cfg: dict):
    from osv.segmentation.learned_unet import LearnedParams
    sel = json.loads(Path(cfg["e006_selection"]).read_text())
    return LearnedParams(**sel["chosen"]["params"])


def predict_probs(models: dict, image: np.ndarray, device: str) -> dict:
    from osv.segmentation.learned_unet import predict
    return {k: predict(m, image, device) for k, m in models.items()}


def arm_outputs(image: np.ndarray, probs: dict, a_params) -> dict:
    """Per arm: (keep_mask, status, output image). No ground truth is used here."""
    from osv.evaluation.proposal_controls import apply_proposal_for_evaluation
    from osv.segmentation.extraction_policy import extract_signature, keep_from_deletion
    from osv.segmentation.learned_unet import estimate_from_probs
    from osv.segmentation.stamp_estimate import EstimatorParams, _paper_estimate

    paper = _paper_estimate(image.astype(np.float32), EstimatorParams())
    out = {}
    est = estimate_from_probs(image, probs["e006"], a_params, paper_rgb=paper)
    res = apply_proposal_for_evaluation(image, est)
    changed = res.change_map > 0
    out["A"] = (keep_from_deletion(image, changed, paper), "extracted" if changed.any() else f"unchanged:{est.action}",
                res.cleaned)
    for arm in ("B", "C_ctrl", "C"):
        r = extract_signature(image, probs[MODEL_ARMS[arm]], paper_rgb=paper)
        out[arm] = (r.keep_mask, r.status, r.output)
    return out


def e006_clean_counterpart(pen_src, scenario, mixture, family, seed, size=E6.SIZE):
    """Same rendering as ``e006_synth.eval_case`` with stamp and print set to zero (identical RNG order)."""
    from osv.datasets.synthetic_fixtures import _jitter_colour
    spec = E6.SCENARIOS[scenario]
    shape_rng = np.random.default_rng([seed, E6.FAMILIES.index(family), 7919])
    look_rng = np.random.default_rng([seed, list(E6.SCENARIOS).index(scenario), E6.MIXTURES.index(mixture), 104723])
    pen_a = E6.place_pen(pen_src, shape_rng, size)
    colours = {"pen": _jitter_colour(look_rng, E6.PEN_COLOURS[spec["pen"]]),
               "stamp": _jitter_colour(look_rng, E6.STAMP_COLOURS[spec["stamp"]]) if spec["stamp"] else (0, 0, 0),
               "print": _jitter_colour(look_rng, E6.PRINT_COLOURS["black"], 3)}
    return E6.composite(pen_a, None, None, colours, mixture, look_rng)


def plans(inputs: dict, cfg: dict) -> list[dict]:
    diag = inputs["diagnostic_instances"]
    out = []
    full = E6.eval_plan(diag, "diagnostic")
    stride = cfg["evaluation"]["e006_diag_stride"]
    want = {(g["instance"], g["scenario"], g["mixture"]) for g in cfg["evaluation"]["gallery_cases"] if g["set"] == "e006"}
    for j, c in enumerate(full):
        counted = j % stride == 0
        if not counted and (c["instance"], c["scenario"], c["mixture"]) not in want:
            continue
        out.append({"set": "e006", **c, "counted": counted, "plan_family": c["family"], "group": E6.SCENARIOS[c["scenario"]]["group"],
                    "family": c["family"] if E6.SCENARIOS[c["scenario"]]["stamp"] else "none", "typeface": "none"})
    for c in E7.eval_plan(diag, "diagnostic"):
        out.append({"set": "e007", **c, "counted": True, "group": E7.E007_SCENARIOS[c["scenario"]]["group"], "family": "letterform",
                    "typeface_stratum": "heldout" if c["typeface"] == E7.HELDOUT_TYPEFACE else "trained"})
    return out


def build_case(case: dict, inputs: dict):
    inst = inputs["diagnostic_instances"][case["instance"]]
    assert inst["path"] == case["path"]
    src = E6.load_pen_source(inputs["root"], inst)
    if case["set"] == "e006":
        ex = E6.eval_case(src, case["scenario"], case["mixture"], case["plan_family"], case["seed"])
        clean = lambda: e006_clean_counterpart(src, case["scenario"], case["mixture"], case["plan_family"],  # noqa: E731
                                               case["seed"])
    else:
        ex = E7.eval_case(src, case["scenario"], case["mixture"], case["seed"], case["typeface"])
        clean = lambda: E7.clean_counterpart(src, case["scenario"], case["mixture"], case["seed"], case["typeface"])  # noqa: E731
    return ex, clean


def residual_map(ex, keep: np.ndarray) -> np.ndarray:
    """Ground-truth map: black pen kept, red pen lost, orange interference kept, light blue interference removed."""
    pen, stamp, prn, _ = ex.targets
    inter = (stamp | prn) & ~(ex.alphas["pen"] >= 0.25)
    m = np.full(pen.shape + (3,), 255, np.uint8)
    m[inter & ~keep] = (200, 222, 245)
    m[inter & keep] = (245, 150, 0)
    m[pen & keep] = (30, 30, 30)
    m[pen & ~keep] = (230, 0, 0)
    return m


def run_synthetic(cfg_path: str, out_dir: str, device: str = "cpu") -> dict:
    from PIL import Image

    from osv.evaluation.e006 import load_inputs
    cfg = json.loads(Path(cfg_path).read_text())
    inputs = load_inputs(json.loads(Path(cfg["e006_config"]).read_text()))
    models = load_models(cfg, device)
    a_params = e006_params(cfg)
    out = Path(out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    def in_gallery(case):  # predeclared in the config; None matches any value
        return any(all(g.get(k) is None or g[k] == case[k] for k in ("set", "instance", "scenario", "mixture"))
                   for g in cfg["evaluation"]["gallery_cases"])
    rows, gallery = [], []
    for case in plans(inputs, cfg):
        ex, clean = build_case(case, inputs)
        probs = predict_probs(models, ex.image, device)
        outs = arm_outputs(ex.image, probs, a_params)
        outs["oracle"] = (oracle_keep(ex), "extracted", None)
        cid = {k: case[k] for k in ("set", "instance", "writer", "scenario", "mixture", "family", "typeface", "seed", "group")}
        cid["typeface_stratum"] = case.get("typeface_stratum", "none")
        for arm in ARMS if case["counted"] else ():
            keep, status, _img = outs[arm]
            # Arm A never empties the image: an unchanged output keeps all ink, so its residuals (not an empty
            # status) decide whether it fails.
            m = extraction_metrics(ex, keep, status="extracted" if arm == "A" else status)
            rows.append({**cid, "arm": arm, "arm_status": status, **m})
        if in_gallery(case):
            tag = f"{case['set']}_{case['instance']}_{case['scenario']}_{case['mixture']}"
            gallery.append({**cid, "tag": tag, "counted": case["counted"],
                            "metrics": {a: extraction_metrics(ex, outs[a][0], status="extracted" if a == "A" else outs[a][1])
                                        for a in ARMS}})
            Image.fromarray(ex.image).save(out / "img" / f"{tag}_input.png")
            Image.fromarray(clean().image).save(out / "img" / f"{tag}_clean.png")
            for arm in ("A", "B", "C_ctrl", "C"):
                Image.fromarray(outs[arm][2]).save(out / "img" / f"{tag}_{arm}.png")
                Image.fromarray(residual_map(ex, outs[arm][0])).save(out / "img" / f"{tag}_{arm}_map.png")
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = {"by_set_arm_group": summarise(rows, by=("set", "arm", "group")),
            "by_set_arm": summarise(rows, by=("set", "arm")),
            "by_arm_typeface": summarise([r for r in rows if r["set"] == "e007"], by=("arm", "typeface_stratum")),
            "worst_C": worst_cases([r for r in rows if r["arm"] == "C" and r["set"] == "e007"], "pen_retained", 5),
            "worst_B": worst_cases([r for r in rows if r["arm"] == "B" and r["set"] == "e007"], "pen_retained", 5),
            "n_cases": {s: sum(1 for r in rows if r["set"] == s and r["arm"] == "A") for s in ("e006", "e007")},
            "checkpoints": {k: v["sha256"] for k, v in cfg["frozen_checkpoints"].items()}}
    summ["criteria"] = criteria(rows)
    (out / "gallery_cases.json").write_text(json.dumps(gallery, indent=1, default=str))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def _rate(rows, arm, pred):
    sel = [r for r in rows if r["arm"] == arm and pred(r)]
    return (sum(bool(r["isolated"]) for r in sel) / len(sel) if sel else None), len(sel)


def criteria(rows: list[dict]) -> dict:
    """Predeclared synthetic criteria S1-S4 (protocol section 6)."""
    interf = lambda r: r["set"] == "e007" and r["group"] not in ("unstamped",)  # noqa: E731
    rC, n = _rate(rows, "C", interf)
    rB, _ = _rate(rows, "B", interf)
    rX, _ = _rate(rows, "C_ctrl", interf)
    pr = [r["pen_retained"] for r in rows if r["arm"] == "C" and interf(r) and r["pen_retained"] is not None]
    med = float(np.median(pr)) if pr else None
    low = float(np.mean([p < 0.90 for p in pr])) if pr else None

    def mean_pen(arm):
        v = [r["pen_retained"] for r in rows if r["arm"] == arm and r["set"] == "e006" and r["pen_retained"] is not None]
        return float(np.mean(v)) if v else None
    held = lambda r: interf(r) and r.get("typeface_stratum") == "heldout"  # noqa: E731
    hC, nh = _rate(rows, "C", held)
    hB, _ = _rate(rows, "B", held)
    mC, mB = mean_pen("C"), mean_pen("B")
    return {
        "n_e007_interference_cases": n, "isolated_rate": {"A": _rate(rows, "A", interf)[0], "B": rB, "C_ctrl": rX, "C": rC},
        "S1": {"pass": None if None in (rC, rB, rX) else (rC >= rB + 0.20 and rC >= rX + 0.10)},
        "S2": {"median_pen_retained_C": med, "share_below_0_90": low,
               "pass": None if med is None else (med >= 0.97 and low <= 0.05)},
        "S3": {"e006_mean_pen_retained_C": mC, "B": mB, "pass": None if None in (mC, mB) else mC >= mB - 0.02},
        "S4": {"heldout_n": nh, "C": hC, "B": hB, "pass": None if None in (hC, hB) else hC >= hB + 0.10},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    s = run_synthetic(a.config, a.out, a.device)
    print(json.dumps({"n_cases": s["n_cases"], "criteria": s["criteria"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
