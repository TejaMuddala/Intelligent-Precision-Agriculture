"""Dataset discovery, grouped splits and synthetic smoke-test data."""
from pathlib import Path
import csv
import json
import re
import numpy as np
from PIL import Image, ImageDraw
from .labels import remap, IGNORE

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

def discover(root):
    root = Path(root)
    images = root / "images"
    masks = root / "labelIds"
    if (masks / "CropAndWeed").is_dir():
        masks = masks / "CropAndWeed"
    if not images.is_dir() or not masks.is_dir():
        raise ValueError("Expected root/images and root/labelIds directories")
    mask_index = {}
    for p in masks.rglob("*.png"):
        if p.stem in mask_index:
            raise ValueError(f"Duplicate mask stem: {p.stem}")
        mask_index[p.stem] = p
    pairs = []
    for p in sorted(images.rglob("*")):
        if p.suffix.lower() in EXTENSIONS and p.stem in mask_index:
            pairs.append((p, mask_index[p.stem]))
    if not pairs:
        raise ValueError("No matching image/mask stems found")
    return pairs

def recording_group(stem):
    match = re.match(r"^(ave|vwg)[-_](\d+)(?:[-_]|$)", stem, re.I)
    if not match:
        raise ValueError(f"Cannot infer recording group for {stem}. Supply a manifest with group IDs.")
    return f"{match[1].lower()}-{match[2]}"

def split_pairs(pairs, seed=42, manifest=None):
    groups = {}
    if manifest:
        with open(manifest, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        groups = {r["stem"]: r["group"] for r in rows}
    grouped = {}
    for pair in pairs:
        stem = pair[0].stem
        group = groups.get(stem) if manifest else recording_group(stem)
        if not group:
            raise ValueError(f"Missing group for {stem}")
        grouped.setdefault(group, []).append(pair)
    keys = sorted(grouped)
    if len(keys) < 3:
        raise ValueError("At least three independent recording groups are required")
    np.random.default_rng(seed).shuffle(keys)
    nval = max(1, round(len(keys) * .15))
    ntest = max(1, round(len(keys) * .15))
    parts = {"val": keys[:nval], "test": keys[nval:nval+ntest], "train": keys[nval+ntest:]}
    return {k: [p for g in gs for p in grouped[g]] for k, gs in parts.items()}

def read_pair(pair):
    with Image.open(pair[0]) as im:
        image = np.asarray(im.convert("RGB"))
    with Image.open(pair[1]) as im:
        raw = np.asarray(im)
    if image.shape[:2] != raw.shape:
        raise ValueError(f"Image and mask size mismatch: {pair[0]}")
    return image, remap(raw)

def make_demo(root, groups=12, per_group=3):
    """Artificial ellipses for pipeline checks only, never a field benchmark."""
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labelIds").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    for g in range(groups):
        for j in range(per_group):
            h, w = 240, 320
            light = .72 + .045 * g
            noise = rng.normal(0, 9, (h,w,1))
            soil = np.clip((np.array([113,78,48])[None,None,:] + noise) * light, 0, 255).astype("uint8")
            img = Image.fromarray(soil)
            mask = Image.new("L", (w,h), 0)
            d, m = ImageDraw.Draw(img), ImageDraw.Draw(mask)
            for _ in range(19):
                raw_id, color, size = [(1,(51,142,47),15), (7,(62,165,65),17),
                                      (79,(110,148,49),8), (32,(135,111,53),9)][int(rng.integers(4))]
                x, y = int(rng.integers(22,w-22)), int(rng.integers(22,h-22))
                col = tuple(int(np.clip(c*light,0,255)) for c in color)
                for angle in range(4):
                    dx, dy = [(size,3),(3,size),(size//2,size//2),(-size//2,size//2)][angle]
                    box = (x+dx-5, y+dy-5, x+dx+5, y+dy+5)
                    d.ellipse(box, fill=col)
                    m.ellipse(box, fill=raw_id)
            stem = f"vwg-{g:04d}-{j:03d}"
            img.save(root / "images" / (stem + ".png"))
            mask.save(root / "labelIds" / (stem + ".png"))
    return root

def write_split(path, splits):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({k: [str(p[0]) for p in v] for k,v in splits.items()}, indent=2), encoding="utf-8")

