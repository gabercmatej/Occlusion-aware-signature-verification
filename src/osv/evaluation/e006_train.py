"""E006 training: small U-Net from scratch on synthetic overlaps (RESEARCH ONLY; needs PyTorch).

    python -m osv.evaluation.e006_train --config experiments/configs/E006-role-aware-segmentation.json \
        --run-dir experiments/results/e006/run1 [--max-minutes 180] [--resume]

* Training examples: E004 development writers only, training stamp families only, random
  role/colour/mixture assignment, one deterministic example per global sample index.
* Model selection signal: loss on a fixed subset of the *selection* cases (E004 validation,
  selection half, families round/oval). Diagnostic writers and the withheld family are never
  loaded here. E004 test writers are refused by :func:`osv.datasets.e006_synth.allowed_writers`.
* Stops cleanly at the time budget; checkpoints are resumable (model, optimiser, scheduler,
  step, elapsed time). Every log line is appended to ``train_log.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from osv.datasets import e006_synth as E
from osv.segmentation.learned_unet import CHANNELS, UNet, n_parameters, to_input

PEN_TRAIN_ALPHA = 0.25  # protective pen target: stroke edges count as handwriting during training
POS_WEIGHT = (3.0, 2.0, 2.0, 5.0)


def train_targets(ex: E.Example) -> np.ndarray:
    t = ex.targets.copy()
    t[0] = ex.alphas["pen"] >= PEN_TRAIN_ALPHA
    return t.astype(np.float32)


class TrainSet(Dataset):
    def __init__(self, root, insts, seed_base: int):
        self.root, self.insts, self.seed_base = Path(root), insts, seed_base

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, idx):
        seed = self.seed_base + int(idx)
        inst = self.insts[int(np.random.default_rng([seed, 17]).integers(len(self.insts)))]
        ex = E.train_example(E.load_pen_source(self.root, inst), seed)
        return ex.image, train_targets(ex)


class FixedSet(Dataset):
    def __init__(self, root, plan, insts):
        self.root, self.plan, self.insts = Path(root), plan, insts

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, i):
        c = self.plan[i]
        inst = self.insts[c["instance"]]
        ex = E.eval_case(E.load_pen_source(self.root, inst), c["scenario"], c["mixture"], c["family"], c["seed"])
        return ex.image, train_targets(ex)


def collate(batch):
    imgs = np.stack([b[0] for b in batch])
    tg = np.stack([b[1] for b in batch])
    return to_input(imgs), torch.from_numpy(tg)


def loss_fn(logits, target, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight[None, :, None, None])
    p = torch.sigmoid(logits[:, :2])
    t = target[:, :2]
    inter = (p * t).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
    return bce + 0.5 * dice.mean()


@torch.no_grad()
def evaluate(model, loader, device, pos_weight) -> dict:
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
    return {"selection_loss": tot / max(n, 1), "selection_iou": dict(zip(E.TARGETS, np.round(iou, 4).tolist()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    tr = cfg["training"]
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(tr["torch_seed"])

    from osv.evaluation.e006 import load_inputs  # verifies frozen E004 hashes and the allocation
    inputs = load_inputs(cfg)
    root = inputs["root"]
    train_insts = inputs["train_instances"]
    sel_plan = [c for c in E.eval_plan(inputs["selection_instances"], "selection")][:: tr["selection_stride"]]

    model = UNet(tuple(tr["channels"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tr["lr"], total_steps=tr["max_steps"], pct_start=0.05)
    pos_weight = torch.tensor(POS_WEIGHT, device=device)
    step, elapsed_before, best = 0, 0.0, None
    ck_path = run / "last.pt"
    if args.resume and ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, elapsed_before, best = ck["step"], ck["elapsed_s"], ck.get("best")
    budget_s = 60 * (args.max_minutes if args.max_minutes is not None else tr["max_minutes"])
    max_steps = min(tr["max_steps"], args.max_steps or tr["max_steps"])

    meta = {"command": " ".join([sys.executable, "-m", "osv.evaluation.e006_train", *(argv or sys.argv[1:])]),
            "device": device, "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "machine": platform.machine(), "parameters": n_parameters(model), "channels": list(tr["channels"]),
            "train_instances": len(train_insts), "selection_cases_for_loss": len(sel_plan),
            "resumed_from_step": step, "budget_minutes": budget_s / 60}
    with open(run / "run_meta.jsonl", "a") as f:
        f.write(json.dumps(meta) + "\n")
    print(json.dumps(meta), flush=True)

    bs = tr["batch_size"]
    loader = DataLoader(TrainSet(root, train_insts, E.SEED_BASE["train"]), batch_size=bs, num_workers=tr["workers"],
                        sampler=range(step * bs, 10 ** 9), collate_fn=collate, persistent_workers=False, prefetch_factor=4)
    sel_loader = DataLoader(FixedSet(root, sel_plan, inputs["selection_instances"]), batch_size=bs,
                            num_workers=tr["workers"], collate_fn=collate)

    def save(path, extra=None):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "elapsed_s": elapsed_before + (time.time() - t0), "best": best, "channels": list(tr["channels"]),
                    "config_sha256": inputs["config_sha256"], **(extra or {})}, path)

    t0 = time.time()
    model.train()
    log = open(run / "train_log.jsonl", "a")
    run_loss, run_n = 0.0, 0
    stop_reason = "max_steps"
    for x, t in loader:
        if step >= max_steps:
            break
        if elapsed_before + time.time() - t0 >= budget_s:
            stop_reason = "time_budget"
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
            rec = {"step": step, "train_loss": run_loss / run_n, "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(elapsed_before + time.time() - t0, 1)}
            if device == "mps":
                rec["mps_driver_alloc_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 3)
            run_loss, run_n = 0.0, 0
            if step % tr["eval_every"] == 0:
                rec.update(evaluate(model, sel_loader, device, pos_weight))
                if best is None or rec["selection_loss"] < best["selection_loss"]:
                    best = {"step": step, "selection_loss": rec["selection_loss"]}
                    save(run / "best.pt")
                save(ck_path)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    else:
        stop_reason = "loader_exhausted"
    rec = {"step": step, "stopped": stop_reason, "elapsed_s": round(elapsed_before + time.time() - t0, 1)}
    rec.update(evaluate(model, sel_loader, device, pos_weight))
    if best is None or rec["selection_loss"] < best["selection_loss"]:
        best = {"step": step, "selection_loss": rec["selection_loss"]}
        save(run / "best.pt")
    save(ck_path)
    log.write(json.dumps(rec) + "\n")
    log.close()
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
