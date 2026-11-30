"""E007 matched fine-tuning (RESEARCH ONLY; needs PyTorch).

Two arms that differ ONLY in the training-data recipe:

* ``control``   -- E006 recipe (``e006_synth.train_example``), unchanged.
* ``candidate`` -- per sample index, a fixed coin decides E006 recipe or the E007 letterform
  recipe (``e007_synth.train_example``: typeset text stamps, framed/round text stamps, logos,
  printed form text and lines, acquisition effects). Same pen source per index as the control.

Identical for both arms: initialisation (frozen E006 ``best.pt``), architecture, loss
(``e006_train.loss_fn``), optimiser, schedule, batch size, torch seed, number of steps and
the output policy used later. Checkpoint rule: the final step (no checkpoint selection).

    python -m osv.evaluation.e007_train --config experiments/configs/E007-letterform-extraction.json \
        --recipe candidate --run-dir experiments/results/e007/candidate [--resume]

Stops cleanly at the step count, the time cap, or SIGINT/SIGTERM (checkpoint saved, resumable).
Training uses E004 development writers only; E004 test writers are refused by the E006 allocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from osv.datasets import e006_synth as E6
from osv.evaluation.e006_train import POS_WEIGHT, collate, loss_fn, train_targets
from osv.segmentation.learned_unet import UNet, n_parameters, to_input

RECIPES = ("control", "candidate")
CANDIDATE_E007_SHARE = 0.5


def recipe_example(recipe: str, pen_src: np.ndarray, seed: int):
    """One training example. The coin and the pen source depend on the sample index only."""
    if recipe == "control":
        return E6.train_example(pen_src, seed)
    if recipe == "candidate":
        from osv.datasets import e007_synth as E7
        if np.random.default_rng([seed, 4242]).random() < CANDIDATE_E007_SHARE:
            return E7.train_example(pen_src, seed)
        return E6.train_example(pen_src, seed)
    raise ValueError(recipe)


class RecipeSet(Dataset):
    def __init__(self, root, insts, seed_base: int, recipe: str):
        self.root, self.insts, self.seed_base, self.recipe = Path(root), insts, seed_base, recipe

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, idx):
        seed = self.seed_base + int(idx)
        inst = self.insts[int(np.random.default_rng([seed, 17]).integers(len(self.insts)))]
        ex = recipe_example(self.recipe, E6.load_pen_source(self.root, inst), seed)
        return ex.image, train_targets(ex)


class CaseSet(Dataset):
    """Fixed evaluation cases from a list of ready Examples' builders (selection-side only)."""

    def __init__(self, builders):
        self.builders = builders

    def __len__(self):
        return len(self.builders)

    def __getitem__(self, i):
        ex = self.builders[i]()
        return ex.image, train_targets(ex)


def selection_builders(root, sel_insts, e006_stride: int, e007_stride: int):
    """Fixed selection subsets (validation selection half only; diagnostic writers never loaded)."""
    from osv.datasets import e007_synth as E7
    out = {"e006": [], "e007": []}
    for c in E6.eval_plan(sel_insts, "selection")[::e006_stride]:
        inst = sel_insts[c["instance"]]
        out["e006"].append(lambda c=c, inst=inst: E6.eval_case(E6.load_pen_source(root, inst), c["scenario"],
                                                               c["mixture"], c["family"], c["seed"]))
    for c in E7.eval_plan(sel_insts, "selection")[::e007_stride]:
        inst = sel_insts[c["instance"]]
        out["e007"].append(lambda c=c, inst=inst: E7.eval_case(E6.load_pen_source(root, inst), c["scenario"],
                                                               c["mixture"], c["seed"], c["typeface"]))
    return out


@torch.no_grad()
def selection_loss(model, loader, device, pos_weight) -> dict:
    model.eval()
    tot, n = 0.0, 0
    tp = np.zeros(4)
    fp = np.zeros(4)
    fn = np.zeros(4)
    for x, t in loader:
        x, t = x.to(device), t.to(device)
        lg = model(x)
        tot += float(loss_fn(lg, t, pos_weight)) * x.shape[0]
        n += x.shape[0]
        pr = (torch.sigmoid(lg) >= 0.5).float()
        tp += (pr * t).sum((0, 2, 3)).cpu().numpy()
        fp += (pr * (1 - t)).sum((0, 2, 3)).cpu().numpy()
        fn += ((1 - pr) * t).sum((0, 2, 3)).cpu().numpy()
    model.train()
    iou = tp / np.maximum(tp + fp + fn, 1)
    return {"loss": round(tot / max(n, 1), 5), "iou": dict(zip(E6.TARGETS, np.round(iou, 4).tolist()))}


@torch.no_grad()
def preview_panel(model, builders, device, path: Path) -> None:
    """Fixed panel: input | p_pen | extracted (p_pen >= 0.5 kept on white). Synthetic selection cases only."""
    model.eval()
    rows = []
    for b in builders:
        ex = b()
        probs = torch.sigmoid(model(to_input(ex.image).to(device))).float().cpu().numpy()[0]
        pen = (np.clip(probs[0], 0, 1) * 255).astype(np.uint8)
        pen_rgb = np.repeat(255 - pen[..., None], 3, 2)
        out = np.full_like(ex.image, 255)
        keep = probs[0] >= 0.5
        out[keep] = ex.image[keep]
        sep = np.full((ex.image.shape[0], 6, 3), 160, np.uint8)
        rows.append(np.concatenate([ex.image, sep, pen_rgb, sep, out], 1))
        rows.append(np.full((6, rows[-1].shape[1], 3), 160, np.uint8))
    model.train()
    img = np.concatenate(rows, 0)
    img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--recipe", required=True, choices=RECIPES)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    tr = cfg["training"]
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(tr["torch_seed"])

    from osv.evaluation.e006 import load_inputs  # verifies frozen E004 hashes and the E006 allocation
    e006_cfg = json.loads(Path(cfg["e006_config"]).read_text())
    inputs = load_inputs(e006_cfg)
    root, train_insts, sel_insts = inputs["root"], inputs["train_instances"], inputs["selection_instances"]

    init = Path(cfg["init_checkpoint"])
    if file_sha256(init) != cfg["init_checkpoint_sha256"]:
        raise RuntimeError("initial checkpoint differs from the frozen E006 best.pt")
    model = UNet(tuple(tr["channels"])).to(device)
    model.load_state_dict(torch.load(init, map_location=device, weights_only=False)["model"])
    max_steps = min(tr["max_steps"], args.max_steps or tr["max_steps"])
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    warm = max(1, int(tr["warmup_fraction"] * tr["max_steps"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, tr["max_steps"]) / tr["max_steps"])))
    pos_weight = torch.tensor(POS_WEIGHT, device=device)
    step, elapsed_before, previewed = 0, 0.0, False
    ck_path = run / "last.pt"
    if args.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, elapsed_before, previewed = ck["step"], ck["elapsed_s"], ck.get("previewed", False)
    budget_s = 60 * (args.max_minutes if args.max_minutes is not None else tr["max_minutes"])

    builders = selection_builders(root, sel_insts, tr["sel_stride_e006"], tr["sel_stride_e007"])
    bs = tr["batch_size"]
    sel_loaders = {k: DataLoader(CaseSet(v), batch_size=bs, num_workers=0, collate_fn=collate)
                   for k, v in builders.items()}
    preview_cases = builders["e007"][:: max(1, len(builders["e007"]) // 6)][:6] + builders["e006"][:: max(1, len(builders["e006"]) // 3)][:3]

    meta = {"command": " ".join([sys.executable, "-m", "osv.evaluation.e007_train", *(argv or sys.argv[1:])]),
            "recipe": args.recipe, "device": device, "torch": torch.__version__, "python": platform.python_version(),
            "machine": platform.machine(), "parameters": n_parameters(model), "init_checkpoint_sha256": cfg["init_checkpoint_sha256"],
            "train_instances": len(train_insts), "selection_cases": {k: len(v) for k, v in builders.items()},
            "resumed_from_step": step, "max_steps": max_steps, "budget_minutes": budget_s / 60, "workers": tr["workers"]}
    with open(run / "run_meta.jsonl", "a") as f:
        f.write(json.dumps(meta) + "\n")
    print(json.dumps(meta), flush=True)

    stop = {"flag": False}

    def _graceful(signum, _frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _graceful)
    signal.signal(signal.SIGTERM, _graceful)

    loader = DataLoader(RecipeSet(root, train_insts, tr["seed_base"], args.recipe), batch_size=bs,
                        num_workers=tr["workers"], sampler=range(step * bs, 10 ** 9), collate_fn=collate,
                        persistent_workers=False, prefetch_factor=2)

    t0 = time.time()

    def elapsed():
        return elapsed_before + time.time() - t0

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "elapsed_s": elapsed(), "previewed": previewed, "channels": list(tr["channels"]),
                    "recipe": args.recipe, "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest()},
                   path)

    model.train()
    log = open(run / "train_log.jsonl", "a")
    if step == 0:
        rec = {"step": 0, "elapsed_s": 0.0, **{f"sel_{k}": selection_loss(model, l, device, pos_weight)
                                               for k, l in sel_loaders.items()}}
        log.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if not args.no_preview:
            preview_panel(model, preview_cases, device, run / "preview_step0.png")
    run_loss, run_n = 0.0, 0
    stop_reason = "max_steps"
    for x, t in loader:
        if step >= max_steps:
            break
        if elapsed() >= budget_s:
            stop_reason = "time_budget"
            break
        if stop["flag"]:
            stop_reason = "signal"
            break
        x, t = x.to(device), t.to(device)
        loss = loss_fn(model(x), t, pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        run_loss += loss.item()
        run_n += 1
        if step % tr["log_every"] == 0:
            rec = {"step": step, "train_loss": round(run_loss / run_n, 5), "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(elapsed(), 1)}
            if device == "mps":
                rec["mps_driver_alloc_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 3)
            run_loss, run_n = 0.0, 0
            if step % tr["eval_every"] == 0:
                for k, l in sel_loaders.items():
                    rec[f"sel_{k}"] = selection_loss(model, l, device, pos_weight)
                save(ck_path)
            if not previewed and not args.no_preview and elapsed() >= 60 * tr["preview_after_minutes"]:
                preview_panel(model, preview_cases, device, run / f"preview_step{step}.png")
                previewed = True
                rec["preview"] = f"preview_step{step}.png"
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    rec = {"step": step, "stopped": stop_reason, "elapsed_s": round(elapsed(), 1),
           **{f"sel_{k}": selection_loss(model, l, device, pos_weight) for k, l in sel_loaders.items()}}
    save(ck_path)
    if stop_reason in ("max_steps", "time_budget"):
        torch.save({"model": model.state_dict(), "channels": list(tr["channels"]), "step": step, "recipe": args.recipe},
                   run / "final.pt")
        (run / "final.pt.sha256").write_text(file_sha256(run / "final.pt") + "\n")
        if not args.no_preview:
            preview_panel(model, preview_cases, device, run / f"preview_final_step{step}.png")
    log.write(json.dumps(rec) + "\n")
    log.close()
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
