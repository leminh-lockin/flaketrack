"""Train the prompted flake segmenter on synthetic flakes over real backgrounds.

    python -m flaketrack.learned.train --out runs/learned/v1 --iters 20000
    python -m flaketrack.learned.train --out runs/learned/v2 --extra data/translated  # + diffusion data

Samples are generated on the fly by DataLoader workers (render.train_sample),
so the model never sees the same flake twice. Validation is a fixed set
rendered on the HELD-OUT background videos and is reported per size bucket
(area < 100, 100-500, 500-2000, > 2000 px, native) and contrast band, because
an average hides exactly the small/faint failures this project is about.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from . import backgrounds, render
from .model import FlakeUNet

BUCKETS = [(0, 100, "<100"), (100, 500, "100-500"), (500, 2000, "500-2k"), (2000, 10**9, ">2k")]


def bucket(area: float) -> str:
    return next(name for lo, hi, name in BUCKETS if lo <= area < hi)


class Synth(IterableDataset):
    def __init__(self, bgs, seed: int, extra: list[Path] | None = None, p_extra: float = 0.0):
        self.bgs, self.seed, self.extra, self.p_extra = bgs, seed, extra or [], p_extra

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid, int(time.time())])
        while True:
            if self.extra and rng.random() < self.p_extra:
                s = load_extra(self.extra[rng.integers(len(self.extra))], rng)
            else:
                s = render.train_sample(rng, self.bgs)
            yield to_tensors(s)


def load_extra(path: Path, rng) -> dict:
    """A pre-rendered (e.g. diffusion-translated) sample: image.png + mask.png + meta.json."""
    img = cv2.imread(str(path / "image.png"))
    mask = (cv2.imread(str(path / "mask.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    k = int(rng.integers(4))
    img, mask = np.rot90(img, k).copy(), np.rot90(mask, k).copy()
    prompt = render.click_prompt(rng, mask) if rng.random() < 0.35 else render.mask_prompt(rng, mask)
    return {"image": img, "mask": mask, "prompt": prompt}


def to_tensors(s: dict):
    return (torch.from_numpy(np.ascontiguousarray(s["image"].transpose(2, 0, 1))),
            torch.from_numpy(s["prompt"][None].astype(np.float32)),
            torch.from_numpy(s["mask"][None].astype(np.float32)))


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def make_val(bg_root: Path, n: int, seed: int = 1234) -> list[dict]:
    bgs = backgrounds.load(bg_root, "test")
    rng = np.random.default_rng(seed)
    return [render.train_sample(rng, bgs) for _ in range(n)]


@torch.no_grad()
def validate(model, val: list[dict], device) -> dict:
    model.eval()
    rows = []
    for i in range(0, len(val), 32):
        chunk = val[i:i + 32]
        img, pr, gt = (torch.stack(t).to(device) for t in zip(*[to_tensors(s) for s in chunk]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(img, pr) > 0
        inter = (pred & (gt > 0)).sum((1, 2, 3)).float()
        union = (pred | (gt > 0)).sum((1, 2, 3)).float()
        for s, iou in zip(chunk, (inter / union.clamp_min(1)).tolist()):
            rows.append({"bucket": bucket(s["area"]), "faint": s["contrast"] < 0.06, "iou": iou,
                         "click": float(s["prompt"].max()) < 0.999 or s["prompt"].sum() < s["mask"].sum() * 0.5})
    model.train()
    out = {"all": float(np.mean([r["iou"] for r in rows]))}
    for _, _, b in BUCKETS:
        sel = [r["iou"] for r in rows if r["bucket"] == b]
        out[b] = round(float(np.mean(sel)), 4) if sel else None
    for f in (True, False):
        sel = [r["iou"] for r in rows if r["faint"] == f]
        out["faint" if f else "clear"] = round(float(np.mean(sel)), 4) if sel else None
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bg", default="data/bg")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--extra", help="dir of pre-rendered samples (each a subdir) mixed into training")
    ap.add_argument("--p-extra", type=float, default=0.5)
    ap.add_argument("--init", help="checkpoint to fine-tune from")
    ap.add_argument("--resume", action="store_true",
                    help="continue OUT/last.pt: weights, optimizer, schedule position and best score")
    ap.add_argument("--val", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    bgs = backgrounds.load(a.bg, "train")
    extra = sorted(p for p in Path(a.extra).iterdir() if p.is_dir()) if a.extra else []
    print(f"{len(bgs)} train backgrounds, {len(extra)} extra samples")
    val = make_val(a.bg, a.val)
    loader = DataLoader(Synth(bgs, a.seed, extra, a.p_extra), batch_size=a.batch, num_workers=a.workers,
                        pin_memory=True, persistent_workers=True, prefetch_factor=4)
    model = FlakeUNet().to(device).to(memory_format=torch.channels_last)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device, weights_only=False)["model"])
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters)))
    log = open(out / "log.jsonl", "a")
    best, t0, run, start = -1.0, time.time(), 0.0, 0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start = ck["iter"]
        for _ in range(start):
            sched.step()  # LR schedule back to where it stopped
        if (out / "best.pt").exists():
            best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)["val"]["all"]
        print(f"resumed at iter {start}, best val {best:.4f}")
    for it, (img, pr, gt) in enumerate(loader, start=start):
        if it >= a.iters:
            break
        img, pr, gt = img.to(device, non_blocking=True), pr.to(device, non_blocking=True), gt.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img, pr)
        loss = loss_fn(logits.float(), gt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if it > start else loss.item()
        if (it + 1) % 1000 == 0 or it + 1 == a.iters:
            v = validate(model, val, device)
            rec = {"iter": it + 1, "loss": round(run, 4), "val": v, "min": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "iter": it + 1, "val": v, "args": vars(a)}
            torch.save(ck, out / "last.pt")
            if v["all"] > best:
                best = v["all"]
                torch.save(ck, out / "best.pt")
    json.dump({"best_val_iou": best, "args": vars(a)}, open(out / "train_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
