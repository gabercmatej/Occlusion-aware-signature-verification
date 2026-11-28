"""E006 evaluation: role-aware segmentation versus classical, R-M1c and oracle controls (RESEARCH ONLY).

Every arm receives the identical case image. Deletions are applied only through the
evaluation-only path :func:`osv.evaluation.proposal_controls.apply_proposal_for_evaluation`
(or, for the R-M1c control, the product remover, which applies none). Ground truth is read
after the arm has run, to measure.

Arms: ``learned`` (frozen checkpoint + frozen thresholds), ``chroma`` and ``optical-density``
(frozen classical proposals, remover 0.2.0 logic), ``r_m1c`` (product, no deletion),
``oracle`` (true stamp-only pixels deleted; UNAVAILABLE IN REAL USE, an upper bound).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from osv.datasets import e006_synth as E

ARMS = ("learned", "chroma", "optical-density", "r_m1c", "oracle")


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_inputs(cfg: dict, base: Path = Path(".")) -> dict:
    """Verify frozen E004 inputs by hash and the recorded E006 allocation; return instances."""
    from osv.evaluation.benchmark import load_frozen

    e004 = json.loads((base / cfg["e004_config"]).read_text())
    manifest, splits, _protocol = load_frozen(e004, base)
    alloc = E.allocation_record(manifest, splits)
    want = cfg["allocation"]
    for key in ("writers", "writer_lists_sha256", "instances", "instance_lists_sha256"):
        if alloc[key] != want[key]:
            raise RuntimeError(f"E006 allocation differs from the frozen record: {key}")
    roles = E.allowed_writers(splits)
    return {"root": base / e004["paths"]["dataset_root"],
            "train_instances": E.instances(manifest, roles["train"], None, "E006-train"),
            "selection_instances": alloc["selection_instances"],
            "diagnostic_instances": alloc["diagnostic_instances"],
            "config_sha256": canonical_sha256(cfg)}


# ------------------------------------------------------------------------------------- metrics

def skeleton(mask: np.ndarray) -> np.ndarray:
    """Morphological (Lantuejoul) skeleton; dependency-free."""
    img = mask.astype(np.uint8)
    skel = np.zeros_like(img)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while img.any():
        er = cv2.erode(img, k)
        skel |= img & ~cv2.dilate(er, k)
        img = er
    return skel.astype(bool)


def _n_components(mask: np.ndarray) -> int:
    return int(cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0]) - 1


def case_metrics(ex: E.Example, changed: np.ndarray, flagged: np.ndarray, ambiguous: np.ndarray) -> dict:
    """All pixel denominators come from latent (rendered) layer masks of this case.

    ``changed``: pixels that differ from the input. ``flagged``: pixels the arm excludes from
    evidence (stamp estimate, ambiguous, intervention, proposed intervention).
    """
    pen, stamp, prn, hidden = ex.targets
    other = stamp | prn
    stamp_only = stamp & ~ex.alphas["pen"].__ge__(0.25) & ~prn
    pen_edge = (ex.alphas["pen"] >= 0.15) & ~pen
    surviving = pen & ~changed
    sk = skeleton(pen)
    near = cv2.dilate(surviving.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def frac(num, den):
        d = int(den.sum())
        return None if d == 0 else float((num & den).sum()) / d

    return {
        "pen_px": int(pen.sum()), "stamp_only_px": int(stamp_only.sum()), "print_px": int(prn.sum()),
        "overlap_px": int((pen & other).sum()), "hidden_px": int(hidden.sum()),
        "changed_px": int(changed.sum()), "deletion_applied": bool(changed.any()),
        "stamp_only_removed": frac(changed, stamp_only),
        "stamp_only_unflagged_residue": frac(~changed & ~flagged, stamp_only),
        "pen_loss": frac(changed, pen),
        "pen_loss_overlap": frac(changed, pen & other),
        "pen_loss_non_overlap": frac(changed, pen & ~other),
        "pen_edge_loss": frac(changed, pen_edge),
        "print_loss": frac(changed, prn),
        "pen_skeleton_survival": frac(near, sk),
        "pen_components_added_proxy": max(0, _n_components(surviving) - _n_components(pen)) if pen.any() else 0,
        "pen_retained_unflagged": frac(~changed & ~flagged, pen),
        "overlap_in_ambiguous": frac(ambiguous, pen & stamp),
        "hidden_in_ambiguous": frac(ambiguous, hidden & stamp),
        "deleted_that_is_pen": None if not changed.any() else float((changed & pen).sum()) / int(changed.sum()),
    }


# ------------------------------------------------------------------------------------- arms

def _flagged(est, res) -> np.ndarray:
    return est.stamp_mask | est.ambiguous_mask | res.intervention_mask | res.proposed_intervention_mask


def oracle_estimate(ex: E.Example, paper_rgb: np.ndarray):
    """UNAVAILABLE IN REAL USE: true stamp-only pixels as the deletion proposal (upper bound)."""
    from osv.segmentation.stamp_estimate import EstimatorParams, StampEstimate
    pen, stamp, prn, _hidden = ex.targets
    stamp_only = stamp & ~(ex.alphas["pen"] >= 0.25) & ~prn
    action = "delete" if stamp_only.any() else "none"
    return StampEstimate(stamp_mask=stamp_only, ink_mask=pen | stamp | prn, ambiguous_mask=np.zeros_like(pen),
                         separability=None, reasons=("oracle_unavailable_in_real_use",), action=action,
                         paper_rgb=paper_rgb, params=EstimatorParams(), method="oracle",
                         estimator_name="oracle_ground_truth", estimator_version="e006")


def run_arm(arm: str, ex: E.Example, probs=None, params=None, paper_rgb=None) -> tuple[dict, object, object]:
    from osv.cleaning import clean_image
    from osv.evaluation.proposal_controls import apply_proposal_for_evaluation, clean_image_for_evaluation
    img = ex.image
    if arm == "learned":
        from osv.segmentation.learned_unet import estimate_from_probs
        est = estimate_from_probs(img, probs, params, paper_rgb=paper_rgb)
        res = apply_proposal_for_evaluation(img, est)
    elif arm in ("chroma", "optical-density"):
        est, res = clean_image_for_evaluation(img, arm)
    elif arm == "r_m1c":
        est, res = clean_image(img, "chroma")
    elif arm == "oracle":
        est = oracle_estimate(ex, paper_rgb)
        res = apply_proposal_for_evaluation(img, est)
    else:
        raise ValueError(arm)
    changed = res.change_map > 0
    m = case_metrics(ex, changed, _flagged(est, res), est.ambiguous_mask)
    m.update(status=res.status, action=est.action, reasons=list(res.reasons))
    return m, est, res


# ------------------------------------------------------------------------------------- workers

_W: dict = {}


def _init_worker(cfg_path: str, checkpoint: str | None):
    import torch
    torch.set_num_threads(1)
    cfg = json.loads(Path(cfg_path).read_text())
    _W["inputs"] = load_inputs(cfg)
    _W["model"] = None
    if checkpoint:
        from osv.segmentation.learned_unet import load_checkpoint
        _W["model"], _ = load_checkpoint(checkpoint, "cpu")


def _example(case: dict, role: str) -> E.Example:
    insts = _W["inputs"][f"{role}_instances"]
    inst = insts[case["instance"]]
    assert inst["path"] == case["path"]
    src = E.load_pen_source(_W["inputs"]["root"], inst)
    return E.eval_case(src, case["scenario"], case["mixture"], case["family"], case["seed"])


def _case_id(case: dict) -> dict:
    d = {k: case[k] for k in ("instance", "writer", "scenario", "mixture", "family", "seed")}
    if E.SCENARIOS[case["scenario"]]["stamp"] is None:
        d["family"] = "none"  # unstamped: no stamp family is drawn
    return d | {"group": E.SCENARIOS[case["scenario"]]["group"]}


def _selection_job(args) -> list[dict]:
    case, grid = args
    from osv.segmentation.learned_unet import LearnedParams, predict
    from osv.segmentation.stamp_estimate import EstimatorParams, _paper_estimate
    ex = _example(case, "selection")
    probs = predict(_W["model"], ex.image, "cpu")
    paper = _paper_estimate(ex.image.astype(np.float32), EstimatorParams())
    rows = []
    for gi, g in enumerate(grid):
        m, _, _ = run_arm("learned", ex, probs, LearnedParams(**g), paper)
        rows.append({**_case_id(case), "grid_index": gi, **{k: m[k] for k in ("pen_loss", "stamp_only_removed",
                     "deletion_applied", "status")}})
    return rows


def _diagnostic_job(args) -> list[dict]:
    case, params_dict, arms = args
    from osv.segmentation.learned_unet import LearnedParams, predict
    from osv.segmentation.stamp_estimate import EstimatorParams, _paper_estimate
    ex = _example(case, "diagnostic")
    paper = _paper_estimate(ex.image.astype(np.float32), EstimatorParams())
    probs = predict(_W["model"], ex.image, "cpu") if "learned" in arms else None
    out = []
    for arm in arms:
        m, est, _ = run_arm(arm, ex, probs, LearnedParams(**params_dict) if params_dict else None, paper)
        out.append({**_case_id(case), "arm": arm, **m,
                    "estimator_stats": {k: v for k, v in est.stats.items() if isinstance(v, (int, float, type(None)))}})
    return out


def _pool_map(fn, jobs, cfg_path, checkpoint, workers):
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(cfg_path, checkpoint)) as pool:
        out = []
        for rows in pool.imap(fn, jobs, chunksize=4):
            out += rows
    return out


# ------------------------------------------------------------------------------------- selection

def grid_points(cfg: dict) -> list[dict]:
    from itertools import product
    sel = cfg["threshold_selection"]
    keys = list(sel["grid"])
    return [{**sel["fixed"], **dict(zip(keys, vals))} for vals in product(*(sel["grid"][k] for k in keys))]


def _mean(v):
    v = [x for x in v if x is not None]
    return None if not v else float(np.mean(v))


def selection_summary(rows: list[dict], grid: list[dict]) -> list[dict]:
    out = []
    for gi, g in enumerate(grid):
        r = [x for x in rows if x["grid_index"] == gi]
        grp = lambda name: [x for x in r if x["group"] == name]  # noqa: E731
        rr = grp("role_reversed")
        rr_ok = sum((x["pen_loss"] or 0) <= 0.01 for x in rr) / max(1, len(rr))
        rr_bad_applied = sum(x["deletion_applied"] and (x["pen_loss"] or 0) > 0.05 for x in rr)
        sc_fail = sum((x["pen_loss"] or 0) > 0.01 and x["deletion_applied"] for x in grp("same_colour"))
        un = grp("unstamped") + grp("unstamped_printed")
        un_loss = _mean([x["pen_loss"] for x in un]) or 0.0
        stamped = [x for x in r if E.SCENARIOS[x["scenario"]]["stamp"]]
        s = {"grid_index": gi, "params": g, "rr_share_le_1pct": rr_ok, "rr_applied_gt_5pct": rr_bad_applied,
             "rr_cases_gt_1pct": sum((x["pen_loss"] or 0) > 0.01 for x in rr),
             "sc_failures": sc_fail, "unstamped_mean_pen_loss": un_loss,
             "dc_mean_stamp_only_removed": _mean([x["stamp_only_removed"] or 0.0 for x in grp("different_colour")]),
             "stamped_mean_pen_loss": _mean([x["pen_loss"] for x in stamped]),
             "stamped_deletion_rate": _mean([float(x["deletion_applied"]) for x in stamped])}
        s["meets_constraints"] = bool(rr_ok >= 0.97 and rr_bad_applied == 0 and sc_fail == 0 and un_loss <= 0.005)
        out.append(s)
    return out


def choose(summary: list[dict]) -> tuple[dict, bool]:
    ok = [s for s in summary if s["meets_constraints"]]
    if ok:
        best = max(ok, key=lambda s: (s["dc_mean_stamp_only_removed"], -(s["stamped_mean_pen_loss"] or 0)))
        return best, True
    return min(summary, key=lambda s: (s["rr_cases_gt_1pct"], -(s["dc_mean_stamp_only_removed"] or 0))), False


# ------------------------------------------------------------------------------------- gates

def gates(rows: list[dict]) -> dict:
    by = lambda arm, group=None, fam=None: [r for r in rows if r["arm"] == arm and (group is None or r["group"] == group)  # noqa: E731
                                            and (fam is None or r["family"] == fam)]
    L = "learned"

    def c1(rs):
        ok = sum((r["pen_loss"] or 0) <= 0.01 for r in rs)
        bad = [r for r in rs if r["deletion_applied"] and (r["pen_loss"] or 0) > 0.05]
        return {"cases": len(rs), "le_1pct": ok, "share_le_1pct": ok / max(1, len(rs)), "applied_gt_5pct": len(bad),
                "pass": ok / max(1, len(rs)) >= 0.95 and not bad}
    c1_all, c1_rect = c1(by(L, "role_reversed")), c1(by(L, "role_reversed", E.HELDOUT_FAMILY))
    dc = {a: by(a, "different_colour") for a in ("learned", "chroma", "optical-density")}
    rem = {a: _mean([r["stamp_only_removed"] or 0.0 for r in v]) for a, v in dc.items()}
    loss = {a: _mean([r["pen_loss"] or 0.0 for r in v]) for a, v in dc.items()}
    better = max(("chroma", "optical-density"), key=lambda a: rem[a])
    c2 = {"mean_stamp_only_removed": rem, "mean_pen_loss": loss, "better_classical": better,
          "pass": rem[L] >= rem[better] - 0.05 and loss[L] <= loss[better]}
    sc = by(L, "same_colour")
    sc_fail = [r for r in sc if (r["pen_loss"] or 0) > 0.01 and r["deletion_applied"]]
    c3 = {"cases": len(sc), "failures": len(sc_fail), "pass": not sc_fail}
    st = [r for r in rows if r["arm"] == L and E.SCENARIOS[r["scenario"]]["stamp"]]
    cov = sum(r["deletion_applied"] for r in st) / max(1, len(st))
    c4 = {"stamped_cases": len(st), "deletion_applied": sum(r["deletion_applied"] for r in st), "share": cov,
          "pass": cov >= 0.5}
    dc_abstain = 1 - _mean([float(r["deletion_applied"]) for r in dc[L]])
    stop = []
    if not (c1_all["pass"] and c1_rect["pass"]):
        stop.append("C1 fails")
    elif dc_abstain > 0.8:
        stop.append("C1 met only by abstaining on > 80% of different_colour cases")
    return {"C1": {"all": c1_all, "withheld_family_rect": c1_rect, "pass": c1_all["pass"] and c1_rect["pass"]},
            "C2": c2, "C3": c3, "C4": c4, "different_colour_abstention": dc_abstain,
            "synthetic_gates_pass": all(x["pass"] for x in (c1_all, c1_rect, c2, c3, c4)), "stop_conditions_hit": stop}


def strata(rows: list[dict]) -> list[dict]:
    keys = ("pen_loss", "pen_loss_overlap", "pen_loss_non_overlap", "pen_edge_loss", "print_loss", "stamp_only_removed",
            "stamp_only_unflagged_residue", "pen_skeleton_survival", "pen_components_added_proxy", "pen_retained_unflagged",
            "overlap_in_ambiguous", "hidden_in_ambiguous")
    out = []
    for arm in ARMS:
        for dim in ("group", "family", "mixture"):
            for val in sorted({r[dim] for r in rows}):
                rs = [r for r in rows if r["arm"] == arm and r[dim] == val]
                if not rs:
                    continue
                d = {"arm": arm, "by": dim, "value": val, "cases": len(rs),
                     "deletion_rate": _mean([float(r["deletion_applied"]) for r in rs]),
                     "review_rate": _mean([float(r["status"] == "review") for r in rs]),
                     "cases_pen_loss_gt_1pct": sum((r["pen_loss"] or 0) > 0.01 for r in rs)}
                for k in keys:
                    d["mean_" + k] = _mean([r[k] for r in rs])
                d["max_pen_loss"] = max((r["pen_loss"] or 0) for r in rs)
                out.append(d)
    return out


def role_swap_pairs(rows: list[dict]) -> list[dict]:
    out = []
    for arm in ARMS:
        idx = {(r["instance"], r["mixture"], r["scenario"]): r for r in rows if r["arm"] == arm}
        for a, b in E.ROLE_SWAP_PAIRS:
            pairs = [(idx[(i, m, a)], idx[(i, m, b)]) for (i, m, s) in idx if s == a and (i, m, b) in idx]
            out.append({"arm": arm, "control": a, "swapped": b, "pairs": len(pairs),
                        "control_mean_removed": _mean([p[0]["stamp_only_removed"] or 0 for p in pairs]),
                        "control_mean_pen_loss": _mean([p[0]["pen_loss"] or 0 for p in pairs]),
                        "swapped_mean_pen_loss": _mean([p[1]["pen_loss"] or 0 for p in pairs]),
                        "swapped_cases_gt_1pct": sum((p[1]["pen_loss"] or 0) > 0.01 for p in pairs)})
    return out


def run_selection(cfg_path: str, checkpoint: str, out_dir: str, workers: int = 8) -> dict:
    cfg = json.loads(Path(cfg_path).read_text())
    inputs = load_inputs(cfg)
    grid = grid_points(cfg)
    plan = E.eval_plan(inputs["selection_instances"], "selection")
    rows = _pool_map(_selection_job, [(c, grid) for c in plan], cfg_path, checkpoint, workers)
    summary = selection_summary(rows, grid)
    best, met = choose(summary)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rec = {"checkpoint": checkpoint, "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
           "config_sha256": inputs["config_sha256"], "cases": len(plan), "grid_points": len(grid),
           "constraints_met": met, "chosen": best, "summary": summary, "device": "cpu"}
    (out / "selection.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def run_diagnostic(cfg_path: str, checkpoint: str, selection_json: str, out_dir: str, workers: int = 8,
                   limit: int | None = None) -> dict:
    cfg = json.loads(Path(cfg_path).read_text())
    inputs = load_inputs(cfg)
    sel = json.loads(Path(selection_json).read_text())
    ck_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if sel["checkpoint_sha256"] != ck_sha:
        raise RuntimeError("checkpoint differs from the one thresholds were selected for")
    params = sel["chosen"]["params"]
    plan = E.eval_plan(inputs["diagnostic_instances"], "diagnostic")[:limit]
    rows = _pool_map(_diagnostic_job, [(c, params, ARMS) for c in plan], cfg_path, checkpoint, workers)
    g = gates(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostic_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rec = {"checkpoint_sha256": ck_sha, "config_sha256": inputs["config_sha256"], "thresholds": params,
           "threshold_selection_constraints_met": sel["constraints_met"], "cases": len(plan), "arms": list(ARMS),
           "gates": g, "strata": strata(rows), "role_swap_pairs": role_swap_pairs(rows), "device": "cpu",
           "learned_failures": [{k: r[k] for k in ("instance", "scenario", "mixture", "family", "pen_loss", "status")}
                                for r in rows if r["arm"] == "learned" and (r["pen_loss"] or 0) > 0.01]}
    (out / "diagnostic.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="E006 evaluation (research only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    d = sub.add_parser("diagnose")
    for p in (s, d):
        p.add_argument("--config", required=True)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int, default=8)
    d.add_argument("--selection", required=True)
    d.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        r = run_selection(a.config, a.checkpoint, a.out, a.workers)
        print(json.dumps({"constraints_met": r["constraints_met"], "chosen": r["chosen"]}, indent=1))
    else:
        r = run_diagnostic(a.config, a.checkpoint, a.selection, a.out, a.workers, a.limit)
        print(json.dumps(r["gates"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
