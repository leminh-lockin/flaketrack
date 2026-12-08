"""Step 3: make synthetic crops look more like the real microscope with diffusion.

    python -m flaketrack.learned.diffusion lora      --out data/models/lora_micro
    python -m flaketrack.learned.diffusion translate --lora data/models/lora_micro \
        --out data/translated --n 6000

1. `lora`: teach Stable Diffusion 1.5 what OUR footage looks like. A LoRA
   (small trainable add-on, the base model stays frozen) is fitted on random
   crops of real TRAIN-split frames - no labels needed, it only learns style.
2. `translate`: render a labelled synthetic crop (render.train_sample), run
   img2img at LOW strength (0.15-0.4: keep the content, change the texture),
   and keep the result only if the flake still matches its label:
     * colour: the inside-vs-outside colour difference keeps its direction
       (cosine > 0.7) and at least 50 % of its size;
     * edge: the gradient on the label boundary, relative to the gradient
       in the surrounding ring, keeps at least 60 % of its original value.
   Rejections are counted per size bucket - that IS a result: it measures
   where diffusion destroys the signal.

Everything runs in fp16 on an 8 GB GPU.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import backgrounds, render

SD = "data/models/sd15"
PROMPT = "brightfield optical microscope photo of exfoliated 2D material flakes on a silicon wafer"


# ---------------------------------------------------------------- LoRA fine-tune

def real_crop(rng, bgs, size: int = 512) -> np.ndarray:
    im = bgs[rng.integers(len(bgs))]
    H, W = im.shape[:2]
    win = int(rng.uniform(size, min(H, W, 4 * size)))
    x0, y0 = rng.integers(0, W - win + 1), rng.integers(0, H - win + 1)
    c = cv2.resize(im[y0:y0 + win, x0:x0 + win], (size, size), interpolation=cv2.INTER_AREA)
    c = np.rot90(c, int(rng.integers(4)))
    return np.ascontiguousarray(c[:, ::-1] if rng.random() < 0.5 else c)


def to_latent_input(bgr: np.ndarray, device) -> torch.Tensor:
    rgb = bgr[..., ::-1].astype(np.float32) / 127.5 - 1
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None].to(device, torch.float16)


def lora(out: Path, steps: int = 2500, rank: int = 16, lr: float = 1e-4, batch: int = 2, seed: int = 0) -> None:
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig
    from transformers import CLIPTextModel, CLIPTokenizer

    dev = torch.device("cuda")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = CLIPTokenizer.from_pretrained(SD, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(SD, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16).to(dev)
    with torch.no_grad():
        ids = tok([PROMPT], padding="max_length", max_length=tok.model_max_length, return_tensors="pt").input_ids
        cond = te(ids.to(dev))[0]
    del te
    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae", variant="fp16", torch_dtype=torch.float16).to(dev)
    unet = UNet2DConditionModel.from_pretrained(SD, subfolder="unet", variant="fp16", torch_dtype=torch.float16).to(dev)
    sched = DDPMScheduler.from_pretrained(SD, subfolder="scheduler")
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    unet.enable_gradient_checkpointing()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    bgs = backgrounds.load("data/bg", "train")
    rng = np.random.default_rng(seed)
    log = open(out / "log.jsonl", "w")
    t0, run = time.time(), 0.0
    for step in range(steps):
        x = torch.cat([to_latent_input(real_crop(rng, bgs), dev) for _ in range(batch)])
        with torch.no_grad():
            lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
        noise = torch.randn_like(lat)
        t = torch.randint(0, sched.config.num_train_timesteps, (batch,), device=dev)
        noisy = sched.add_noise(lat, noise, t)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(noisy, t, cond.expand(batch, -1, -1)).sample
        loss = F.mse_loss(pred.float(), noise.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "loss": round(run, 4), "min": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
    from peft.utils import get_peft_model_state_dict
    from diffusers.utils import convert_state_dict_to_diffusers
    from diffusers import StableDiffusionPipeline
    sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(out, unet_lora_layers=sd, safe_serialization=True)
    print("saved", out)


# ---------------------------------------------------------------- translation + filter

def fidelity(img: np.ndarray, mask: np.ndarray) -> dict:
    """Inside-vs-ring colour difference and boundary-vs-ring edge ratio."""
    m = mask.astype(bool)
    ys, xs = np.nonzero(m)
    ext = max(np.ptp(xs), np.ptp(ys)) + 1
    r = max(3, int(0.3 * ext))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    ring = (cv2.dilate(m.astype(np.uint8), k) > 0) & ~m
    f = img.astype(np.float32)
    inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    inner = inner if inner.sum() >= 2 else m
    d = f[inner].mean(0) - f[ring].mean(0)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    far = ring & ~(cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    e = mag[edge].mean() / (mag[far].mean() + 1.0) if far.any() else mag[edge].mean()
    return {"delta": d, "edge": float(e)}


def accept(orig: dict, new: dict) -> tuple[bool, dict]:
    a, b = orig["delta"], new["delta"]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cos = float(a @ b / (na * nb + 1e-6))
    mag = float(nb / (na + 1e-6))
    edge = float(new["edge"] / (orig["edge"] + 1e-6))
    ok = cos > 0.7 and mag > 0.5 and edge > 0.6
    return ok, {"cos": round(cos, 3), "mag": round(mag, 3), "edge": round(edge, 3)}


def translate(lora_dir: str | None, out: Path, n: int, seed: int = 0, batch: int = 8,
              strength: tuple[float, float] = (0.15, 0.4), steps: int = 25) -> dict:
    from diffusers import StableDiffusionImg2ImgPipeline
    from .train import bucket

    dev = "cuda"
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        SD, variant="fp16", torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to(dev)
    if lora_dir:
        pipe.load_lora_weights(lora_dir)
    pipe.set_progress_bar_config(disable=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bgs = backgrounds.load("data/bg", "train")
    rng = np.random.default_rng(seed)
    gen = torch.Generator(dev).manual_seed(seed)
    stats: dict = {}
    kept = 0
    t0 = time.time()
    i = 0
    while i < n:
        samples = [render.train_sample(rng, bgs) for _ in range(batch)]
        s = float(rng.uniform(*strength))
        imgs = [cv2.resize(x["image"], (512, 512), interpolation=cv2.INTER_CUBIC)[..., ::-1] for x in samples]
        from PIL import Image
        res = pipe(prompt=[PROMPT] * batch, image=[Image.fromarray(np.ascontiguousarray(x)) for x in imgs],
                   strength=s, num_inference_steps=steps, guidance_scale=1.0, generator=gen).images
        for smp, r in zip(samples, res):
            new = cv2.resize(np.asarray(r)[..., ::-1], (render.OUT, render.OUT), interpolation=cv2.INTER_AREA)
            ok, q = accept(fidelity(smp["image"], smp["mask"]), fidelity(new, smp["mask"]))
            b = bucket(smp["area"])
            st = stats.setdefault(b, {"tried": 0, "kept": 0})
            st["tried"] += 1
            if ok:
                st["kept"] += 1
                d = out / f"{seed:02d}_{i:06d}"
                d.mkdir(exist_ok=True)
                cv2.imwrite(str(d / "image.png"), new)
                cv2.imwrite(str(d / "orig.png"), smp["image"])
                cv2.imwrite(str(d / "mask.png"), smp["mask"] * 255)
                json.dump({"area": smp["area"], "contrast": smp["contrast"], "strength": round(s, 3), **q},
                          open(d / "meta.json", "w"))
                kept += 1
            i += 1
        if i % (batch * 25) == 0:
            print(f"{i}/{n} kept {kept} ({(time.time() - t0) / i:.2f} s/img) {json.dumps(stats)}", flush=True)
    summary = {"tried": i, "kept": kept, "by_bucket": stats, "lora": lora_dir, "strength": strength}
    json.dump(summary, open(out / f"summary_{seed}.json", "w"), indent=1)
    print(json.dumps(summary))
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("lora")
    lo.add_argument("--out", default="data/models/lora_micro")
    lo.add_argument("--steps", type=int, default=2500)
    tr = sub.add_parser("translate")
    tr.add_argument("--lora", default="data/models/lora_micro")
    tr.add_argument("--out", default="data/translated")
    tr.add_argument("--n", type=int, default=6000)
    tr.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "lora":
        lora(Path(a.out), a.steps)
    else:
        translate(a.lora or None, Path(a.out), a.n, a.seed)


if __name__ == "__main__":
    main()
