"""High-resolution semantic segmentation datasets and native-scale transforms.

Supports the four benchmark datasets used in the paper:

* **UAVid** (8 classes): official RGB palette or pre-indexed 0..7 masks, no ignore label.
* **Cityscapes** (19 classes): official 34-entry labelId -> trainId table (255 = ignore), unpacked folders or official zips.
* **DeepGlobe** (6 classes): official RGB palette (black = ignore), deterministic 80 / 20 sorted train / val split.
* **URUR** (8 classes): single-channel index masks 0..7 with 255 = ignore.

Pre-packed TAR shards following the ``0 = ignore, 1..K = classes`` convention (``<root>/wds/<split>-*.tar``) are also
read directly when present.
"""
from __future__ import annotations

import io
import random
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

Image.MAX_IMAGE_PIXELS = None
IGNORE_INDEX = 255

# Dataset defaults matching the paper's linear-probe training and evaluation protocols.
DATASET_SPECS = {
    "uavid": dict(classes=8, crop=2048, epochs=20, repeat=2, head_batch=8,
                  names=("clutter", "building", "road", "static_car", "tree", "low_vegetation", "human", "moving_car")),
    "cityscapes": dict(classes=19, crop=1024, epochs=15, repeat=1, head_batch=16,
                       names=("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
                              "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
                              "truck", "bus", "train", "motorcycle", "bicycle")),
    "deepglobe": dict(classes=6, crop=2048, epochs=20, repeat=1, head_batch=8,
                      names=("urban", "agriculture", "rangeland", "forest", "water", "barren")),
    "urur": dict(classes=8, crop=4096, epochs=6, repeat=1, head_batch=2,
                 names=("others", "building", "farmland", "greenhouse", "woodland", "bareland", "water", "road")),
}

# Official 17 settings (plus DINOv2-B) from the paper: (mode, tile, stride, canvas).
PROTOCOLS = {
    "uavid_tiles2048": dict(dataset="uavid", mode="tiles", tile=2048, stride=1024),
    "cityscapes_tiles1024": dict(dataset="cityscapes", mode="tiles", tile=1024, stride=512),
    "deepglobe_tiles2048": dict(dataset="deepglobe", mode="tiles", tile=2048, stride=1024),
    "deepglobe_canvas2560": dict(dataset="deepglobe", mode="canvas", canvas=2560),
    "deepglobe_native": dict(dataset="deepglobe", mode="rect"),
    "urur_tiles2048": dict(dataset="urur", mode="tiles", tile=2048, stride=1024),
    "urur_tiles4096": dict(dataset="urur", mode="tiles", tile=4096, stride=2048),
    "urur_canvas5120": dict(dataset="urur", mode="canvas", canvas=5120),
    "urur_native": dict(dataset="urur", mode="rect"),
}

# Official Cityscapes labelId -> trainId table (19 classes, 255 = ignore).
_CITYSCAPES_MAP = (
    (0, 255), (1, 255), (2, 255), (3, 255), (4, 255), (5, 255), (6, 255), (7, 0), (8, 1),
    (9, 255), (10, 255), (11, 2), (12, 3), (13, 4), (14, 255), (15, 255), (16, 255), (17, 5), (18, 255),
    (19, 6), (20, 7), (21, 8), (22, 9), (23, 10), (24, 11), (25, 12), (26, 13), (27, 14), (28, 15),
    (29, 255), (30, 255), (31, 16), (32, 17), (33, 18),
)
CITYSCAPES_LUT = np.full(256, IGNORE_INDEX, dtype=np.uint8)
for _lid, _tid in _CITYSCAPES_MAP:
    CITYSCAPES_LUT[_lid] = _tid

# Official RGB palettes -> 0..K-1 class indices (IGNORE_INDEX for unlabelled).
DEEPGLOBE_PALETTE = {
    (0, 255, 255): 0, (255, 255, 0): 1, (255, 0, 255): 2,
    (0, 255, 0): 3, (0, 0, 255): 4, (255, 255, 255): 5, (0, 0, 0): IGNORE_INDEX,
}
UAVID_PALETTE = {
    (0, 0, 0): 0, (128, 0, 0): 1, (128, 64, 128): 2, (192, 0, 192): 3,
    (0, 128, 0): 4, (128, 128, 0): 5, (64, 64, 0): 6, (64, 0, 128): 7,
}


def _rgb_to_index(mask_img: Image.Image, palette: dict[tuple[int, int, int], int], fallback_gray: bool = False) -> np.ndarray:
    arr = np.asarray(mask_img)
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    rgb = arr[..., :3]
    if fallback_gray and np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]):
        if int(rgb[..., 0].max()) < len(palette):
            return rgb[..., 0].astype(np.uint8)
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2].astype(np.uint32)
    lut = np.full(1 << 24, IGNORE_INDEX, dtype=np.uint8)
    for (r, g, b), idx in palette.items():
        lut[(r << 16) | (g << 8) | b] = idx
    return lut[packed]


def decode_mask(dataset: str, mask_img: Image.Image, *, train_ids: bool = False) -> np.ndarray:
    """Decode a PIL mask image to a uint8 array of class indices ``0..K-1`` (``255`` = ignore)."""
    if dataset == "deepglobe":
        return _rgb_to_index(mask_img, DEEPGLOBE_PALETTE)
    if dataset == "uavid":
        return _rgb_to_index(mask_img, UAVID_PALETTE, fallback_gray=True)
    if dataset == "cityscapes":
        arr = np.asarray(mask_img)
        return arr.astype(np.uint8) if train_ids else CITYSCAPES_LUT[arr]
    if dataset == "urur":
        return np.asarray(mask_img).astype(np.uint8)
    raise ValueError(f"unknown dataset: {dataset}")


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Window origins covering ``[0, length)`` with flush final window."""
    if length <= tile:
        return [0]
    return sorted(set(list(range(0, length - tile, stride)) + [length - tile]))


def tensorize(image: Image.Image, target: np.ndarray, mean, std) -> tuple[Tensor, Tensor]:
    """PIL RGB image + uint8 label array -> normalised float image ``[3, H, W]`` and int64 mask ``[H, W]``."""
    x = TF.to_tensor(image)
    x = TF.normalize(x, mean=list(mean), std=list(std))
    return x, torch.from_numpy(np.ascontiguousarray(target)).long()


class NativeTrainTransform:
    """Random native-scale ``crop x crop`` window (no resize), random horizontal flip, colour jitter, zero padding."""

    def __init__(self, crop: int, mean, std, color_jitter: float = 0.2, flip: bool = True) -> None:
        self.crop, self.mean, self.std, self.flip = int(crop), tuple(mean), tuple(std), flip
        self.jitter = ColorJitter(
            brightness=color_jitter, contrast=color_jitter, saturation=color_jitter,
            hue=min(color_jitter / 2, 0.1),
        ) if color_jitter else None

    def __call__(self, image: Image.Image, target: np.ndarray) -> tuple[Tensor, Tensor]:
        w, h = image.size
        top = random.randint(0, max(0, h - self.crop))
        left = random.randint(0, max(0, w - self.crop))
        ch, cw = min(self.crop, h - top), min(self.crop, w - left)
        image = TF.crop(image, top, left, ch, cw)
        target = target[top:top + ch, left:left + cw]
        if self.flip and random.random() < 0.5:
            image = TF.hflip(image)
            target = np.ascontiguousarray(target[:, ::-1])
        if self.jitter is not None:
            image = self.jitter(image)
        x, y = tensorize(image, target, self.mean, self.std)
        ph, pw = self.crop - x.shape[-2], self.crop - x.shape[-1]
        if ph > 0 or pw > 0:
            x = F.pad(x, (0, pw, 0, ph), value=0.0)
            y = F.pad(y, (0, pw, 0, ph), value=IGNORE_INDEX)
        return x, y


# ----------------------------------------------------------------------------------------------- dataset discovery
def _list_uavid(root: Path, split: str) -> list[tuple[str, Path, Path]]:
    # Layout 1: official uavid_{train,val}/seq*/Images/*.png + Labels/*.png
    split_dir = root / f"uavid_{split}"
    if split_dir.is_dir():
        pairs = []
        for seq in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for img in sorted((seq / "Images").glob("*.png")):
                lbl = seq / "Labels" / img.name
                if lbl.is_file():
                    pairs.append((f"{seq.name}_{img.stem}", img, lbl))
        if pairs:
            return pairs
    # Layout 2: images/<split>/*.png + masks/<split>/*.png
    pairs = []
    for mask in sorted((root / "masks" / split).glob("*.png")):
        img = root / "images" / split / mask.name
        if img.is_file():
            pairs.append((mask.stem, img, mask))
    return pairs


def _list_cityscapes(root: Path, split: str) -> list[tuple[str, Path, Path, bool]]:
    img_root = root / "leftImg8bit" / split
    gt_root = root / "gtFine" / split
    pairs = []
    for img in sorted(img_root.rglob("*_leftImg8bit.png")):
        rel = img.relative_to(img_root)
        stem = img.name[:-len("_leftImg8bit.png")]
        lbl = gt_root / rel.parent / f"{stem}_gtFine_labelIds.png"
        if lbl.is_file():
            pairs.append((stem, img, lbl, False))
            continue
        lbl_t = gt_root / rel.parent / f"{stem}_gtFine_labelTrainIds.png"
        if lbl_t.is_file():
            pairs.append((stem, img, lbl_t, True))
    return pairs


def _list_deepglobe(root: Path, split: str) -> list[tuple[str, Path, Path]]:
    base = root / "train" if (root / "train").is_dir() else root
    all_pairs = []
    for mask in sorted(base.glob("*_mask.png")):
        key = mask.name[:-len("_mask.png")]
        img = mask.with_name(f"{key}_sat.jpg")
        if img.is_file():
            all_pairs.append((key, img, mask))
    cut = int(len(all_pairs) * 0.8)
    return all_pairs[:cut] if split == "train" else all_pairs[cut:]


def _list_urur(root: Path, split: str) -> list[tuple[str, Path, Path]]:
    pairs = []
    for img in sorted((root / split / "image").glob("*.png")):
        lbl = root / split / "label" / img.name
        if lbl.is_file():
            pairs.append((img.stem, img, lbl))
    return pairs


class SegmentationDataset(Dataset):
    """Map-style dataset over ``uavid``, ``cityscapes``, ``deepglobe`` or ``urur``.

    Returns ``(image_tensor, target_tensor)`` when ``transform`` is provided, or ``(PIL.Image, uint8 target, key)``
    when ``transform is None``.
    """

    def __init__(self, dataset: str, root: str | Path, split: str, transform=None, repeat: int = 1) -> None:
        if dataset not in DATASET_SPECS:
            raise ValueError(f"dataset must be one of {sorted(DATASET_SPECS)}")
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        self.dataset, self.root, self.split, self.transform = dataset, Path(root), split, transform
        self.repeat = max(1, int(repeat))
        self._mode = "files"
        self._items: list = []
        self._zips: tuple[zipfile.ZipFile, zipfile.ZipFile] | None = None
        self._tar_entries: list[tuple[Path, str, str, str]] = []

        if (self.root / "wds").is_dir() and list((self.root / "wds").glob(f"{split}-*.tar")):
            self._init_tar()
        elif dataset == "cityscapes" and (self.root / "leftImg8bit_trainvaltest.zip").is_file():
            self._init_cityscapes_zip()
        else:
            if dataset == "uavid":
                self._items = _list_uavid(self.root, split)
            elif dataset == "cityscapes":
                self._items = _list_cityscapes(self.root, split)
            elif dataset == "deepglobe":
                self._items = _list_deepglobe(self.root, split)
            elif dataset == "urur":
                self._items = _list_urur(self.root, split)
            if not self._items:
                raise FileNotFoundError(f"no {dataset} {split} image/mask pairs found under {self.root}")

    def _init_tar(self) -> None:
        self._mode = "tar"
        for shard in sorted((self.root / "wds").glob(f"{self.split}-*.tar")):
            with tarfile.open(shard, "r") as tf:
                by_key: dict[str, dict[str, str]] = {}
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    if m.name.endswith(".img.png"):
                        key = m.name[:-len(".img.png")]
                        by_key.setdefault(key, {})["img"] = m.name
                    elif m.name.endswith((".jpg", ".jpeg")):
                        key = m.name.rsplit(".", 1)[0]
                        by_key.setdefault(key, {})["img"] = m.name
                    elif m.name.endswith(".png"):
                        key = m.name[:-len(".png")]
                        by_key.setdefault(key, {})["mask"] = m.name
                for key in sorted(by_key):
                    if "img" in by_key[key] and "mask" in by_key[key]:
                        self._tar_entries.append((shard, key, by_key[key]["img"], by_key[key]["mask"]))
        if not self._tar_entries:
            raise FileNotFoundError(f"no {self.split} samples in {self.root / 'wds'}")

    def _init_cityscapes_zip(self) -> None:
        self._mode = "cs_zip"
        prefix = f"leftImg8bit/{self.split}/"
        with zipfile.ZipFile(self.root / "leftImg8bit_trainvaltest.zip") as z:
            imgs = sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith("_leftImg8bit.png"))
        for member in imgs:
            stem = Path(member).stem[:-len("_leftImg8bit")]
            lbl = member.replace("leftImg8bit/", "gtFine/", 1).replace("_leftImg8bit.png", "_gtFine_labelIds.png")
            self._items.append((stem, member, lbl))

    def __len__(self) -> int:
        base = len(self._tar_entries) if self._mode == "tar" else len(self._items)
        return base * self.repeat

    def _load_raw(self, index: int) -> tuple[Image.Image, np.ndarray, str]:
        if self._mode == "tar":
            shard, key, img_name, mask_name = self._tar_entries[index]
            with tarfile.open(shard, "r") as tf:
                img = Image.open(io.BytesIO(tf.extractfile(img_name).read())).convert("RGB")
                raw = np.asarray(Image.open(io.BytesIO(tf.extractfile(mask_name).read())), dtype=np.int64)
            target = np.where(raw == 0, IGNORE_INDEX, raw - 1).astype(np.uint8)
            return img, target, key
        if self._mode == "cs_zip":
            if self._zips is None:
                self._zips = (
                    zipfile.ZipFile(self.root / "leftImg8bit_trainvaltest.zip"),
                    zipfile.ZipFile(self.root / "gtFine_trainvaltest.zip"),
                )
            key, img_m, lbl_m = self._items[index]
            img = Image.open(io.BytesIO(self._zips[0].read(img_m))).convert("RGB")
            lbl = Image.open(io.BytesIO(self._zips[1].read(lbl_m)))
            return img, decode_mask("cityscapes", lbl, train_ids=False), key
        item = self._items[index]
        if self.dataset == "cityscapes":
            key, img_p, lbl_p, is_train_ids = item
            img = Image.open(img_p).convert("RGB")
            target = decode_mask("cityscapes", Image.open(lbl_p), train_ids=is_train_ids)
            return img, target, key
        key, img_p, lbl_p = item
        img = Image.open(img_p).convert("RGB")
        target = decode_mask(self.dataset, Image.open(lbl_p))
        return img, target, key

    def __getitem__(self, idx: int):
        base = len(self._tar_entries) if self._mode == "tar" else len(self._items)
        img, target, key = self._load_raw(idx % base)
        if self.transform is not None:
            return self.transform(img, target)
        return img, target, key
