from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ml.pytorch_models import require_torch


@dataclass(frozen=True)
class ImageSample:
    path: Path
    label: int
    subject_ref: str


@dataclass(frozen=True)
class PairSample:
    left_path: Path
    right_path: Path
    label: int
    subject_ref: str


@dataclass(frozen=True)
class SequenceSample:
    frame_paths: tuple[Path, ...]
    label: int
    subject_ref: str


class FacialImageDataset:
    def __init__(
        self,
        samples: Sequence[ImageSample],
        loader: Callable[[Path], Any],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        require_torch()
        self.samples = list(samples)
        self.loader = loader
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        image = self.loader(sample.path)
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": sample.label, "subject_ref": sample.subject_ref}


class BiometricPairDataset:
    def __init__(
        self,
        samples: Sequence[PairSample],
        loader: Callable[[Path], Any],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        require_torch()
        self.samples = list(samples)
        self.loader = loader
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        left = self.loader(sample.left_path)
        right = self.loader(sample.right_path)
        if self.transform is not None:
            left = self.transform(left)
            right = self.transform(right)
        return {
            "left": left,
            "right": right,
            "label": sample.label,
            "subject_ref": sample.subject_ref,
        }


class TemporalFrameDataset:
    def __init__(
        self,
        samples: Sequence[SequenceSample],
        loader: Callable[[Path], Any],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        require_torch()
        self.samples = list(samples)
        self.loader = loader
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        frames = [self.loader(path) for path in sample.frame_paths]
        if self.transform is not None:
            frames = [self.transform(frame) for frame in frames]
        return {"frames": frames, "label": sample.label, "subject_ref": sample.subject_ref}
