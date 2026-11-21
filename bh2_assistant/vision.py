from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import GameState, Recognition, REFERENCE_STATES


@dataclass(frozen=True)
class _Fingerprint:
    gray: np.ndarray
    edges: np.ndarray
    histogram: np.ndarray


class ReferenceRecognizer:
    """Fast full-frame baseline recognizer built from the supplied captures.

    This deliberately avoids OCR/model downloads.  It combines layout, edges and
    colour distribution, making the first prototype deterministic and offline.
    """

    def __init__(
        self,
        reference_dir: Path,
        unknown_threshold: float = 0.45,
        state_mapping: dict[str, GameState] | None = None,
        crop_content: bool = False,
    ):
        self.reference_dir = Path(reference_dir)
        self.unknown_threshold = unknown_threshold
        self.state_mapping = state_mapping or REFERENCE_STATES
        self.crop_content = crop_content
        self._references: list[tuple[str, GameState, _Fingerprint]] = []
        self.reload()

    @property
    def reference_names(self) -> list[str]:
        return [name for name, _, _ in self._references]

    def reload(self) -> None:
        references: list[tuple[str, GameState, _Fingerprint]] = []
        for file_name, state in self.state_mapping.items():
            path = self.reference_dir / file_name
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if path.exists() else None
            if frame is not None:
                references.append((file_name, state, self._fingerprint(self._prepare(frame))))
        self._references = references
        if not references:
            raise FileNotFoundError(f"未在 {self.reference_dir} 找到可用的参考截图")

    def load_reference(self, file_name: str) -> np.ndarray:
        path = self.reference_dir / file_name
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法读取截图：{path}")
        return frame

    def recognize(self, frame: np.ndarray, limit: int = 3) -> list[Recognition]:
        if frame is None or frame.size == 0:
            return [Recognition(GameState.UNKNOWN, 0.0, "")]
        target = self._fingerprint(self._prepare(frame))
        matches = [
            Recognition(state, self._score(target, fingerprint), name)
            for name, state, fingerprint in self._references
        ]
        matches.sort(key=lambda item: item.score, reverse=True)
        matches = matches[: max(1, limit)]
        if matches[0].score < self.unknown_threshold:
            matches[0] = Recognition(GameState.UNKNOWN, matches[0].score, matches[0].reference_name)
        return matches

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        if not self.crop_content:
            return frame
        from .screen import content_crop

        return content_crop(frame)

    @staticmethod
    def _fingerprint(frame: np.ndarray) -> _Fingerprint:
        normalized = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        edges = cv2.Canny((gray * 255).astype(np.uint8), 55, 145).astype(np.float32) / 255.0
        hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram, alpha=1, norm_type=cv2.NORM_L1)
        return _Fingerprint(gray, edges, histogram)

    @staticmethod
    def _correlation(left: np.ndarray, right: np.ndarray) -> float:
        a = left.reshape(-1)
        b = right.reshape(-1)
        a = a - float(a.mean())
        b = b - float(b.mean())
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        return 0.0 if denominator < 1e-8 else float(np.dot(a, b) / denominator)

    def _score(self, target: _Fingerprint, reference: _Fingerprint) -> float:
        layout = max(0.0, self._correlation(target.gray, reference.gray))
        edges = max(0.0, self._correlation(target.edges, reference.edges))
        colour = max(0.0, float(cv2.compareHist(target.histogram, reference.histogram, cv2.HISTCMP_CORREL)))
        return max(0.0, min(1.0, 0.58 * layout + 0.17 * edges + 0.25 * colour))
