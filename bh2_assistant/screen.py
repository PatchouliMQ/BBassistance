from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ContentBounds:
    x: int
    y: int
    width: int
    height: int

    def point(self, x_ratio: float, y_ratio: float) -> tuple[int, int]:
        x = self.x + min(self.width - 1, round(max(0.0, min(1.0, x_ratio)) * self.width))
        y = self.y + min(self.height - 1, round(max(0.0, min(1.0, y_ratio)) * self.height))
        return x, y


@dataclass(frozen=True)
class FeatureMatch:
    corners: np.ndarray
    homography: np.ndarray
    inliers: int
    candidates: int

    @property
    def inlier_ratio(self) -> float:
        return self.inliers / max(1, self.candidates)

    def template_point(self, x_ratio: float, y_ratio: float, template_shape: tuple[int, ...]) -> tuple[int, int]:
        height, width = template_shape[:2]
        source = np.float32([[[width * x_ratio, height * y_ratio]]])
        mapped = cv2.perspectiveTransform(source, self.homography)[0, 0]
        return round(float(mapped[0])), round(float(mapped[1]))


def content_bounds(frame: np.ndarray, target_aspect: float = 1.5) -> ContentBounds:
    """Return the interactive game area for legacy pillarbox and full 16:9 MuMu.

    Older MuMu layouts exposed a wide screenshot containing a centered 3:2 game
    surface with dark side bars. At 1920x1080 the game now renders into the full
    surface. Detect actual side content before applying the legacy crop; using a
    fixed 3:2 crop on the new layout shifts left-side taps into unrelated controls.
    """

    height, width = frame.shape[:2]
    current_aspect = width / max(1, height)
    if current_aspect <= target_aspect + 0.025:
        return ContentBounds(0, 0, width, height)
    content_width = min(width, round(height * target_aspect))
    margin = max(0, (width - content_width) // 2)
    if margin == 0:
        return ContentBounds(0, 0, width, height)

    side_pixels = np.concatenate(
        (frame[:, :margin], frame[:, width - margin :]),
        axis=1,
    )
    side_gray = cv2.cvtColor(side_pixels, cv2.COLOR_BGR2GRAY)
    # A settlement character may fill only the left edge while the right edge
    # is black. Combining both edges used to mistake that full-width screen
    # for a legacy pillarbox, shifting all subsequent title/ROI checks.
    for edge in (side_gray[:, :margin], side_gray[:, margin:]):
        if float(edge.mean()) >= 18.0 or float(np.percentile(edge, 75)) >= 35.0:
            return ContentBounds(0, 0, width, height)
    # Non-dark, structured side pixels mean the game itself fills 16:9.
    if float(side_gray.mean()) >= 18.0 or float(np.percentile(side_gray, 75)) >= 35.0:
        return ContentBounds(0, 0, width, height)
    # Dark battle preparation screens still draw the account panel and top
    # navigation into the margins of a full-width frame.
    upper_sides = side_gray[:max(1, round(height * .16))]
    if float(np.percentile(upper_sides, 75)) >= 35.0:
        return ContentBounds(0, 0, width, height)
    return ContentBounds(margin, 0, content_width, height)


def content_crop(frame: np.ndarray) -> np.ndarray:
    bounds = content_bounds(frame)
    return frame[bounds.y : bounds.y + bounds.height, bounds.x : bounds.x + bounds.width]


def visual_distance(left: np.ndarray, right: np.ndarray) -> float:
    """A stable 0..1 page-change metric that ignores source resolution."""

    a = cv2.resize(content_crop(left), (160, 90), interpolation=cv2.INTER_AREA)
    b = cv2.resize(content_crop(right), (160, 90), interpolation=cv2.INTER_AREA)
    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.mean(np.abs(a - b)) / 255.0)


def locate_feature_template(
    frame: np.ndarray,
    template: np.ndarray,
    ratio_test: float = 0.65,
    reprojection_threshold: float = 4.0,
) -> FeatureMatch | None:
    """Locate a supplied UI card with SIFT and a RANSAC homography.

    The match is evaluated inside the 3:2 content area.  It tolerates MuMu
    scaling while retaining enough internal detail to verify price and limit
    text as part of the same card before a purchase click is allowed.
    """

    content = content_crop(frame)
    detector = cv2.SIFT_create()
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    content_gray = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
    template_points, template_desc = detector.detectAndCompute(template_gray, None)
    content_points, content_desc = detector.detectAndCompute(content_gray, None)
    if template_desc is None or content_desc is None:
        return None
    pairs = cv2.BFMatcher().knnMatch(template_desc, content_desc, k=2)
    good = [first for first, second in pairs if first.distance < ratio_test * second.distance]
    if len(good) < 12:
        return None
    source = np.float32([template_points[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
    target = np.float32([content_points[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(source, target, cv2.RANSAC, reprojection_threshold)
    if homography is None or mask is None:
        return None
    height, width = template.shape[:2]
    corners = cv2.perspectiveTransform(
        np.float32([[[0, 0], [width, 0], [width, height], [0, height]]]),
        homography,
    )[0]
    return FeatureMatch(corners, homography, int(mask.sum()), len(good))
