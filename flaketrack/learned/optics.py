"""Thin-film optics: the colour of a 2D flake relative to what is around it.

A flake on oxidised silicon is visible because light reflected from the top
of the stack interferes with light reflected from the buried Si/SiO2
interface; a flake a few nanometres thick shifts that interference a little.
This module computes that shift with the standard transfer-matrix method at
normal incidence, integrates it over a halogen lamp spectrum and three
Gaussian camera-channel sensitivities, and returns the per-channel reflectance
RATIO  R(with flake) / R(without flake).

The ratio is what the renderer needs: a real background pixel multiplied by
it looks like the same spot with a flake on it, whatever the white balance.

Refractive indices are coarse literature values (interpolated tables), good
to perhaps 5-10%. That is plenty for training data - the generator
randomises thicknesses and stacks far more than that - but these numbers are
not a substitute for a proper optical-contrast calculation for a paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WL = np.arange(400.0, 701.0, 5.0)  # nm

# (wavelength nm, n, k) tables, complex index n + ik.
_TABLES = {
    "Si": [(400, 5.57, 0.39), (450, 4.67, 0.14), (500, 4.30, 0.07), (550, 4.08, 0.04),
           (600, 3.94, 0.02), (650, 3.85, 0.016), (700, 3.78, 0.01)],
    "SiO2": [(400, 1.470, 0), (550, 1.460, 0), (700, 1.455, 0)],
    "hBN": [(400, 2.25, 0), (450, 2.21, 0), (550, 2.16, 0), (700, 2.13, 0)],
    # Graphene: roughly flat over the visible for this purpose.
    "graphene": [(400, 2.6, 1.3), (700, 2.75, 1.4)],
    # Generic semiconducting TMD (MoS2-like): C exciton in the blue, A/B in the red.
    "TMD": [(400, 3.0, 2.6), (450, 3.6, 2.4), (500, 4.3, 1.3), (550, 4.6, 1.0),
            (600, 5.0, 1.2), (650, 5.2, 1.3), (700, 4.8, 0.5)],
    "air": [(400, 1.0, 0), (700, 1.0, 0)],
    "PDMS": [(400, 1.42, 0), (700, 1.40, 0)],
    "PC": [(400, 1.61, 0), (700, 1.57, 0)],
}

LAYER_NM = {"graphene": 0.335, "TMD": 0.65, "hBN": 0.333}


def index(material: str) -> np.ndarray:
    t = np.array(_TABLES[material], float)
    return np.interp(WL, t[:, 0], t[:, 1]) + 1j * np.interp(WL, t[:, 0], t[:, 2])


_N = {m: index(m) for m in _TABLES}


def reflectance(ambient: str, layers: list[tuple[str, float]], substrate: str) -> np.ndarray:
    """Normal-incidence reflectance spectrum of ambient / layers... / substrate.

    layers: [(material, thickness_nm)] from top to bottom.
    """
    n = [_N[ambient]] + [_N[m] for m, _ in layers] + [_N[substrate]]
    d = [0.0] + [t for _, t in layers] + [0.0]
    # Recursive Airy formula: start at the deepest interface, then fold in
    # each layer above it (its round-trip phase 2*delta, delta = 2 pi n d / lambda).
    r = (n[-2] - n[-1]) / (n[-2] + n[-1])
    for j in range(len(n) - 3, -1, -1):
        rj = (n[j] - n[j + 1]) / (n[j] + n[j + 1])
        ph = np.exp(2j * 2 * np.pi * n[j + 1] * d[j + 1] / WL)
        r = (rj + r * ph) / (1 + rj * r * ph)
    return np.abs(r) ** 2


def _planck(t_k: float) -> np.ndarray:
    lam = WL * 1e-9
    return 1 / (lam ** 5 * (np.exp(1.4388e-2 / (lam * t_k)) - 1))


def _gauss(mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((WL - mu) / sigma) ** 2)


@dataclass
class Camera:
    lamp_k: float = 3200.0                    # halogen illuminator
    centres: tuple = (465.0, 540.0, 610.0)    # B, G, R peak wavelengths (OpenCV order)
    widths: tuple = (30.0, 40.0, 40.0)
    weights: np.ndarray = field(init=False)

    def __post_init__(self):
        lamp = _planck(self.lamp_k)
        self.weights = np.stack([lamp * _gauss(c, w) for c, w in zip(self.centres, self.widths)])

    def rgb(self, spectrum: np.ndarray) -> np.ndarray:
        return self.weights @ spectrum / self.weights.sum(1)


@dataclass
class Stack:
    """Where the flake sits. `above` is the medium light arrives through
    (air before contact, PDMS/PC once the stamp touches), `gap_nm` an air gap
    between the flake and the chip (a flake already on the stamp)."""
    oxide_nm: float = 285.0
    above: str = "air"
    gap_nm: float = 0.0

    def below(self) -> list[tuple[str, float]]:
        return ([("air", self.gap_nm)] if self.gap_nm > 0 else []) + [("SiO2", self.oxide_nm)]


def flake_ratio(material: str, thickness_nm: float, stack: Stack, cam: Camera | None = None) -> np.ndarray:
    """Per-channel (B, G, R) ratio R_flake / R_background."""
    cam = cam or Camera()
    bg = reflectance(stack.above, stack.below(), "Si")
    fl = reflectance(stack.above, [(material, thickness_nm)] + stack.below(), "Si")
    return cam.rgb(fl) / np.maximum(cam.rgb(bg), 1e-6)


def random_flake_optics(rng: np.random.Generator, faint: bool | None = None) -> dict:
    """Draw a material and thickness. faint=True biases to few-layer flakes,
    False to thick ones, None mixes (half the draws are few-layer)."""
    if faint is None:
        faint = rng.random() < 0.5
    material = rng.choice(["hBN", "hBN", "graphene", "TMD"])
    if faint:
        layers = {"hBN": (1, 30), "graphene": (1, 4), "TMD": (1, 3)}[material]
        thickness = int(rng.integers(layers[0], layers[1] + 1)) * LAYER_NM[material]
    else:
        lo, hi = {"hBN": (10.0, 300.0), "graphene": (2.0, 30.0), "TMD": (3.0, 120.0)}[material]
        thickness = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return {"material": str(material), "thickness_nm": float(thickness)}


def random_stack(rng: np.random.Generator) -> Stack:
    oxide = float(rng.choice([90.0, 285.0, 300.0]) + rng.normal(0, 5)) if rng.random() < 0.8 \
        else float(rng.uniform(60, 320))
    above = str(rng.choice(["air", "air", "PDMS", "PC"]))
    gap = float(rng.uniform(0, 1500)) if (above != "air" and rng.random() < 0.3) else 0.0
    return Stack(oxide, above, gap)


if __name__ == "__main__":
    # Sanity table: the classic result is that monolayer graphene on ~285 nm
    # SiO2 shows a few percent (darker) contrast in green; thick hBN is coloured.
    cam = Camera()
    for mat, d in [("graphene", 0.335), ("graphene", 1.0), ("hBN", 1.0), ("hBN", 5.0),
                   ("hBN", 30.0), ("hBN", 100.0), ("TMD", 0.65), ("TMD", 40.0)]:
        for ox in (90.0, 285.0):
            r = flake_ratio(mat, d, Stack(ox), cam)
            print(f"{mat:9s} {d:6.1f} nm on {ox:5.0f} nm SiO2: (B,G,R) contrast {np.round(r - 1, 3)}")
    print("hBN 5 nm, stamp touching (PDMS):", np.round(flake_ratio("hBN", 5, Stack(285, "PDMS")) - 1, 3))
