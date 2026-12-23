"""Build read-only glyph, signed-distance and real crop banks. No torch imports."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from .common import ROOT, SEED, SPLITS, digest, dump, key, read

cv2.setNumThreads(1)
WIDTH = 192
VOLUMES = {"train": (8, 14, 15), "val": (2,), "test": (21,)}
FONT_GROUPS = {
    "train": ("simkai", "ZCOOLXiaoWei"),
    "val": ("MaShanZheng",),
    "test": ("KaiXinSongA",),
}


def page_split(stem, excluded):
    volume = int(stem.split("_")[1])
    if volume in excluded:
        return None
    return next((s for s in SPLITS if volume in VOLUMES[s]), None)


def crop(img, cx, cy, size):
    half = size // 2
    x, y = cx - half, cy - half
    cut = img[max(0, y) : y + size, max(0, x) : x + size]
    pad = (
        max(0, -y),
        max(0, y + size - img.shape[0]),
        max(0, -x),
        max(0, x + size - img.shape[1]),
    )
    full = cv2.copyMakeBorder(cut, *pad, cv2.BORDER_REFLECT_101)
    valid = cv2.copyMakeBorder(
        np.full(cut.shape, 255, np.uint8), *pad, cv2.BORDER_CONSTANT
    )
    return (
        cv2.resize(full, (256, 256), interpolation=cv2.INTER_CUBIC),
        cv2.resize(valid, (256, 256), interpolation=cv2.INTER_NEAREST),
        [x, y, size, size],
    )


def clean_mask(g):
    t, bw = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)
    if t < 52 or not 0.065 < bw.mean() / 255 < 0.49 or g.std() < 39:
        return None
    _n, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    keep = np.flatnonzero(stats[:, 4] >= max(4, g.size * 0.0015))
    keep = keep[keep != 0]
    if not 1 <= len(keep) <= 23 or stats[keep, 4].sum() < 0.91 * np.count_nonzero(bw):
        return None
    proxy = np.isin(labels, keep).astype("uint8") * 255
    if np.mean(np.r_[proxy[0], proxy[-1], proxy[:, 0], proxy[:, -1]]) > 65:
        return None
    return cv2.resize(proxy, (WIDTH, WIDTH), interpolation=cv2.INTER_LINEAR)


def font_masks(font_path, chars, limit):
    with TTFont(font_path, lazy=True) as tt:
        cmap = tt.getBestCmap()
    font = ImageFont.truetype(str(font_path), round(WIDTH * 1.8))
    count = 0
    for c in chars:
        if ord(c) not in cmap:
            continue
        im = Image.new("L", (WIDTH * 2,) * 2)
        d = ImageDraw.Draw(im)
        l, t, r, b = d.textbbox((0, 0), c, font=font, stroke_width=3)
        if max(r - l, b - t) > WIDTH * 2:
            continue
        d.text(
            (WIDTH - (l + r) // 2, WIDTH - (t + b) // 2),
            c,
            fill=255,
            font=font,
            stroke_width=3,
        )
        mask = np.asarray(im.resize((WIDTH,) * 2, Image.Resampling.LANCZOS))
        if 0.015 < mask.mean() / 255 < 0.72:
            yield c, mask
            count += 1
        if count == limit:
            break


def page_rows(folder, path, split, rng):
    a = read(path)
    stem = path.stem
    f = folder / "images" / (stem + ".jpg")
    img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape != (a["height"], a["width"]) or a["name"] != stem:
        raise ValueError(f"image metadata mismatch {f}")
    h, w = img.shape
    group = "_".join(stem.split("_")[:2])
    quota = {"intact": 18, "partial": 38, "severe": 19, "background": 4}
    if split != "train":
        quota = {"intact": 4, "partial": 5, "severe": 4, "background": 1}
    occupied = np.zeros_like(img)
    for c in a["chars"]:
        x, y, bw, bh = [round(c[k]) for k in ("x", "y", "w", "h")]
        occupied[max(y, 0) : y + bh, max(x, 0) : x + bw] = 1
    candidates = list(a["chars"])
    rng.shuffle(candidates)
    for c in candidates:
        x, y, bw, bh = [round(c[k]) for k in ("x", "y", "w", "h")]
        if (
            min(bw, bh) < 17
            or min(x, y) < 0
            or x + bw > w
            or y + bh > h
            or not 0.55 <= bw / bh <= 1.8
        ):
            continue
        grade = c.get("grade")
        kind = {
            None: "intact",
            "None": "intact",
            "light": "partial",
            "medium": "partial",
            "severe": "severe",
        }.get(grade)
        if not kind or not quota[kind]:
            continue
        cx, cy = x + bw // 2, y + bh // 2
        side = round(max(bw, bh) / 0.68)
        mask = None
        if kind == "intact":
            if not c.get("txt") or len(c["txt"]) != 1:
                continue
            mask = clean_mask(img[y : y + bh, x : x + bw])
            if mask is None:
                continue
        quota[kind] -= 1
        yield pack_real(img, stem, group, split, cx, cy, side, kind, grade, c, mask)
    # Blank margins must not intersect annotated character boxes.
    for _ in range(256):
        if not quota["background"]:
            break
        side = int(rng.integers(32, 58))
        x, y = int(rng.integers(w - side)), int(rng.integers(h - side))
        patch = img[y : y + side, x : x + side]
        if (
            occupied[y : y + side, x : x + side].any()
            or patch.mean() > 58
            or np.mean(patch > 128) > 0.05
        ):
            continue
        quota["background"] -= 1
        yield pack_real(
            img,
            stem,
            group,
            split,
            x + side // 2,
            y + side // 2,
            side,
            "background",
            None,
            {},
            None,
        )


def pack_real(img, stem, group, split, cx, cy, side, kind, grade, c, mask):
    roi, valid, transform = crop(img, cx, cy, side)
    context, _, _ = crop(img, cx, cy, 2 * side)
    info = {
        "page": stem,
        "source_group": group,
        "split": split,
        "cell": c.get("char_id"),
        "char": c.get("txt"),
        "crop_transform": transform,
        "kind": kind,
        "grade": grade,
        "Hd": None,
        "H0": None,
        "material_loss": None,
        "severity_2d": kind if kind != "background" else "unknown",
        "manual": None,
        "label_source": "FPHDR grade + CV proxy"
        if kind == "intact"
        else "FPHDR grade"
        if grade
        else "margin",
    }
    return info, np.stack([roi, valid, context]), mask


def select_pages(folder, exclude):
    blocked = {
        int(Path(s).stem.split("_")[1])
        for s in exclude.read_text(encoding="utf-8-sig").splitlines()
        if s
    }
    selected, fingerprints, duplicates = [], [], []
    # Conservative duplicate filter on whole-page luminance and low-frequency signs.
    for path in sorted((folder / "labels").glob("FS_*.json")):
        split = page_split(path.stem, blocked)
        if split is None:
            continue
        img = cv2.imread(
            str(folder / "images" / (path.stem + ".jpg")),
            cv2.IMREAD_REDUCED_GRAYSCALE_4,
        )
        small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        low = cv2.dct(small)[:12, :12].ravel()[1:]
        fp = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "little")
        dup = next(
            (name for other, name in fingerprints if (fp ^ other).bit_count() <= 8),
            None,
        )
        if dup:
            duplicates.append([dup, path.stem])
            continue
        selected.append((path, split))
        fingerprints.append((fp, path.stem))
    return selected, blocked, duplicates


def build(out, folder, exclude, dictionary, limit=768):
    from benchmarks.stele_joint_eval.degradation_sim.simulator_v3 import FONTS

    if out.exists():
        raise FileExistsError(out)
    tmp = out.with_name(out.name + ".building")
    tmp.mkdir(parents=True)
    selected, blocked, duplicates = select_pages(folder, exclude)
    if not selected or {s for _, s in selected} != set(SPLITS):
        raise ValueError("source holdout missing")
    chars = sorted(
        {
            c
            for c in dictionary.read_text(encoding="utf-8-sig").splitlines()
            if len(c) == 1 and 0x4E00 <= ord(c) <= 0x9FFF
        },
        key=lambda c: key(SEED, c),
    )
    glyphs, real, seen = [], [], set()

    def add(mask, split, group, glyph_id, kind, idx=None):
        sig = np.packbits(mask > 107).tobytes()
        if sig in seen or mask.max() == 0:
            return
        seen.add(sig)
        b = (mask > 107).astype(np.uint8)
        dist = cv2.distanceTransform(b, cv2.DIST_L2, 5) - cv2.distanceTransform(
            1 - b, cv2.DIST_L2, 5
        )
        masks.write(mask.tobytes())
        distances.write(dist.astype("<f2").tobytes())
        glyphs.append(
            {
                "split": split,
                "source_group": group,
                "glyph_id": glyph_id,
                "kind": kind,
                "real_index": idx,
            }
        )

    with (
        (tmp / "masks.u8").open("wb") as masks,
        (tmp / "dist.f16").open("wb") as distances,
        (tmp / "real.u8").open("wb") as images,
    ):
        for split, fonts in FONT_GROUPS.items():
            for name in fonts:
                start = len(glyphs)
                for ch, mask in font_masks(FONTS[name], chars, limit):
                    add(mask, split, name, name + "/" + ch, "ttf")
                if len(glyphs) == start:
                    raise ValueError(f"No usable glyphs from {name}")
                print(name, len(glyphs) - start, flush=True)
        for path, split in selected:
            rng = np.random.default_rng(key(SEED, path.stem))
            for info, arr, mask in page_rows(folder, path, split, rng):
                if mask is not None:
                    add(
                        mask,
                        split,
                        info["source_group"],
                        path.stem + "/" + str(info["cell"]),
                        "proxy",
                        len(real),
                    )
                images.write(arr.tobytes())
                real.append(info)
    stats = Counter(x["split"] + "/" + x["kind"] for x in real + glyphs)
    if not all(
        stats[s + "/" + k]
        for s in SPLITS
        for k in ["ttf", "partial", "severe", "proxy"]
    ):
        raise ValueError(stats)
    dump(tmp / "real.json", real)
    dump(tmp / "glyphs.json", glyphs)
    dump(
        tmp / "manifest.json",
        {
            "seed": SEED,
            "stats": stats,
            "excluded_volumes": sorted(blocked),
            "excluded_sha": digest(exclude),
            "source": str(folder),
            "groups": VOLUMES,
            "fonts": {k: digest(FONTS[k]) for v in FONT_GROUPS.values() for k in v},
            "pages": [p.stem for p, _ in selected],
            "duplicates": duplicates,
            "files": {p.name: digest(p) for p in tmp.iterdir() if p.is_file()},
        },
    )
    tmp.rename(out)
    print(len(selected), "pages", dict(stats), flush=True)
    review(out)


class Bank:
    def __init__(self, path=ROOT / "bank"):
        self.path = Path(path)
        self.items = read(self.path / "glyphs.json")
        self.ids = defaultdict(list)
        self.by_group = defaultdict(list)
        for i, r in enumerate(self.items):
            self.ids[r["split"], r["kind"]].append(i)
            self.by_group[r["source_group"]].append(i)
        shape = (len(self.items), WIDTH, WIDTH)
        self.masks = np.memmap(
            self.path / "masks.u8", mode="r", dtype="u1", shape=shape
        )
        self.dist = np.memmap(
            self.path / "dist.f16", mode="r", dtype="<f2", shape=shape
        )

    def real(self):
        rows = read(self.path / "real.json")
        return rows, np.memmap(
            self.path / "real.u8", mode="r", dtype="u1", shape=(len(rows), 3, 256, 256)
        )


def review(path):
    bank = Bank(path)
    rows, imgs = bank.real()
    ids = []
    for kind in ["intact", "partial", "severe", "background"]:
        ids += sorted(
            [
                i
                for i, r in enumerate(rows)
                if r["kind"] == kind and r["split"] == "train"
            ],
            key=lambda i: key("review", i),
        )[:100]
    with (path.parent / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["index", "page", "proxy", "manual_severity", "artifact", "accept"])
        for i in ids:
            wr.writerow([i, rows[i]["page"], rows[i]["kind"], "", "", ""])
    for page in range(0, len(ids), 100):
        im = Image.new("L", (1440, 1600), 30)
        d = ImageDraw.Draw(im)
        for j, i in enumerate(ids[page : page + 100]):
            x, y = j % 10 * 144, j // 10 * 160
            im.paste(Image.fromarray(imgs[i, 0]).resize((140, 140)), (x, y))
            d.text((x, y + 140), str(i), fill=255)
        im.save(path.parent / f"review_{page // 100}.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("/root/Downloads/FPHDR_ACL2025"))
    cli.add_argument("--out", type=Path, default=ROOT / "bank")
    cli.add_argument(
        "--dictionary",
        type=Path,
        default=Path("/root/bagel_exp/AutoHDR/ckpt/dic_31524.txt"),
    )
    args = cli.parse_args()
    build(args.out, args.root / "FPHDR", args.root / "test490.txt", args.dictionary)
