# ------------------------------------------------------------------------
# JESA: Jointly Estimated Semantic Augmentation
# Copyright (c) 2027 M. Fazri Nizar. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The image pools of the twelve datasets. They contain the training and validation images, never the official test set.

A pool is capped at a number of images per class, which is more than any split needs. The capped images are drawn with
a fixed generator, so every backbone sees the same pool.
"""
from __future__ import annotations

import io
import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CROP = 224
"""Side of the centre crop of large photographs."""

THUMBNAIL = 128
"""Side of the same crop when a network is trained on the photographs."""


@dataclass(frozen=True)
class DatasetSpec:
    """Where a dataset is stored and how many images of each class are held out.

    ``crop`` is the side of the images after :func:`centre_crop`, for datasets that are stored as image files.
    ``transposed`` marks images that are stored with rows and columns exchanged.
    ``mirror`` tells whether a mirrored image still belongs to its class, which is not so for letters and digits.
    """

    name: str
    kind: str
    files: tuple[str, ...]
    held_out: int
    cap: int = 1200
    crop: int = CROP
    transposed: bool = False
    mirror: bool = True


DATASETS: dict[str, DatasetSpec] = {
    spec.name: spec
    for spec in (
        DatasetSpec("bloodmnist", "medmnist", ("bloodmnist_64.npz",), held_out=600),
        DatasetSpec("organamnist", "medmnist", ("organamnist_64.npz",), held_out=600),
        DatasetSpec("dermamnist", "medmnist", ("dermamnist_64.npz",), held_out=600),
        DatasetSpec("pathmnist", "medmnist", ("pathmnist.npz",), held_out=600),
        DatasetSpec("cifar100", "cifar", ("cifar-100-python/train",), held_out=100),
        DatasetSpec("resisc45", "parquet", ("resisc45/train.parquet", "resisc45/validation.parquet"), held_out=160),
        DatasetSpec("food101", "parquet", tuple(f"food101/train{i}.parquet" for i in range(8)), held_out=200, cap=600),
        DatasetSpec("eurosat", "parquet", ("eurosat/train.parquet", "eurosat/validation.parquet"), held_out=600,
                    crop=64),
        DatasetSpec("svhn", "parquet", ("svhn/train.parquet",), held_out=600, crop=32, mirror=False),
        DatasetSpec("galaxy10", "parquet", tuple(f"galaxy10/train{i}.parquet" for i in range(5)), held_out=600),
        DatasetSpec("emnist_letters", "parquet", ("emnist_letters/train.parquet",), held_out=200, cap=600, crop=28,
                    transposed=True, mirror=False),
        DatasetSpec("tissuemnist", "medmnist", ("tissuemnist_64.npz",), held_out=600),
    )
}


def capped(labels: np.ndarray, cap: int) -> np.ndarray:
    """Sorted positions of at most ``cap`` images per class, drawn with a fixed generator."""
    rng = np.random.RandomState(0)
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:cap] for c in np.unique(labels)]))


def as_colour(images: np.ndarray) -> np.ndarray:
    """Repeat grey images ``[B, H, W]`` over three channels."""
    return images if images.ndim == 4 else np.repeat(images[..., None], 3, axis=3)


class ImagePool:
    """The images of a dataset as ``uint8`` arrays ``[B, H, W, 3]``, read in batches."""

    def __init__(self, name: str, root: str | Path) -> None:
        if name not in DATASETS:
            raise ValueError(f"unknown dataset {name!r}, choose from {', '.join(DATASETS)}")
        self.spec = DATASETS[name]
        self.paths = [Path(root) / file for file in self.spec.files]
        missing = [str(path) for path in self.paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"{name}: missing {', '.join(missing)} (see docs/data.md)")
        all_labels = self._read_labels()
        self.positions = capped(all_labels, self.spec.cap)
        self.labels = all_labels[self.positions]
        self._arrays = self._read_arrays()
        self._thumbnails: dict[bytes, np.ndarray] = {}

    def _read_labels(self) -> np.ndarray:
        """The labels of every image in the files."""
        if self.spec.kind == "medmnist":
            with np.load(self.paths[0]) as file:
                return np.concatenate([file["train_labels"], file["val_labels"]]).ravel().astype(np.int64)
        if self.spec.kind == "cifar":
            with open(self.paths[0], "rb") as file:
                return np.array(pickle.load(file, encoding="latin1")["fine_labels"], dtype=np.int64)
        import pyarrow.parquet as parquet

        columns = [parquet.read_table(path, columns=["label"]).column("label").to_numpy() for path in self.paths]
        labels = np.concatenate(columns).astype(np.int64)
        return labels - labels.min()    # EMNIST counts from one

    def _read_arrays(self) -> np.ndarray | None:
        """The images of the pool, for datasets that are stored as arrays. Other images are decoded when needed."""
        if self.spec.kind == "cifar":
            with open(self.paths[0], "rb") as file:
                images = pickle.load(file, encoding="latin1")["data"].reshape(-1, 3, 32, 32)
            return np.ascontiguousarray(images[self.positions].transpose(0, 2, 3, 1))
        if self.spec.kind != "medmnist":
            return None
        parts, offset = [], 0
        with np.load(self.paths[0]) as file:
            for split in ("train_images", "val_images"):
                images = file[split]
                rows = self.positions - offset
                parts.append(images[rows[(rows >= 0) & (rows < len(images))]])
                offset += len(images)
        return np.concatenate(parts)

    def __len__(self) -> int:
        return len(self.positions)

    def take(self, positions: np.ndarray) -> np.ndarray:
        """The images at the given positions of the pool. Large photographs have ``THUMBNAIL`` pixels."""
        if self._arrays is not None:
            return as_colour(self._arrays[positions])
        side = THUMBNAIL if self.spec.crop == CROP else self.spec.crop
        key = np.asarray(positions).tobytes()
        if key not in self._thumbnails:
            if len(self._thumbnails) == 3:      # the three parts of the last split
                self._thumbnails.clear()
            rows = self.positions[positions]
            order = np.argsort(rows)
            images = np.empty((len(rows), side, side, 3), dtype=np.uint8)
            start = 0
            for batch in self._decode(rows[order], side, 512):
                images[order[start : start + len(batch)]] = batch
                start += len(batch)
            self._thumbnails[key] = images
        return self._thumbnails[key]

    def batches(self, batch_size: int) -> Iterator[np.ndarray]:
        """The images of the pool in the order of :attr:`labels`."""
        if self._arrays is None:
            yield from self._decode(self.positions, self.spec.crop, batch_size)
            return
        for start in range(0, len(self), batch_size):
            yield as_colour(self._arrays[start : start + batch_size])

    def _decode(self, rows: np.ndarray, side: int, batch_size: int) -> Iterator[np.ndarray]:
        """Decode the images in the given rows of the files. The rows are sorted."""
        import pyarrow.parquet as parquet

        kept = np.zeros(int(rows[-1]) + 1, dtype=bool)
        kept[rows] = True
        offset = 0
        for path in self.paths:
            for batch in parquet.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["image"]):
                wanted = np.flatnonzero(kept[offset : offset + len(batch)])
                offset += len(batch)
                if len(wanted):
                    contents = batch.column(0).take(wanted).to_pylist()
                    images = np.stack([centre_crop(content["bytes"], side) for content in contents])
                    yield images.transpose(0, 2, 1, 3) if self.spec.transposed else images


def centre_crop(content: bytes, crop: int = CROP) -> np.ndarray:
    """Decode an image file, cut the largest centred square and resize it to ``crop`` pixels."""
    from PIL import Image

    image = Image.open(io.BytesIO(content)).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    square = image.crop((left, top, (width + side) // 2, (height + side) // 2))
    return np.asarray(square.resize((crop, crop), Image.BICUBIC))
