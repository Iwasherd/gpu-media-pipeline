"""Replace a chroma-green device screen in a video with a screenshot or a screen recording.

Hardened against real-world device_screen runs:

- The screen is located once, on the approved keyframe, and must be a single
  convex, screen-shaped green quadrilateral (`detect_keyframe_screen`).
- In the generated clip the screen is *tracked* from that quad: optical flow
  of the device and its surroundings predicts each frame's quad, and the
  green key only refines the prediction when a matching quad is found right
  there. Wan may wash the green out (it turned a laptop screen white), and
  other green things in the scene (a T-shirt) are never searched for.
- Every per-frame quad passes shape and continuity checks; a clip where the
  screen is lost in too many frames fails instead of compositing garbage.
- Compositing fills the tracked quad; the green key is only used for
  occluders (fingers) while the screen is still keyed green.

The geometry functions are pure (numpy/OpenCV on arrays); `replace_screen`
drives ffmpeg through argument lists and honours abort/progress callbacks.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import MediaError
from .media import fmt, probe

AbortCheck = Callable[[], None]
Progress = Callable[[float], None]

VIDEO_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv")

# Occluders (fingers, a hand) are cut out of the UI only while at least this share of the
# tracked screen is still keyed green; a washed-out screen is replaced as a whole.
OCCLUSION_MIN_COVERAGE = 0.8
# A local green refinement must cover this share of the predicted screen to be trusted.
REFINE_MIN_COVERAGE = 0.8


# ----- keying and quad fitting (pure) ---------------------------------------------------------


def green_mask(bgr: np.ndarray) -> np.ndarray:
    """HSV key H35-85 S>70 V>60, with a small opening and an elliptical closing."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 70, 60), (85, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))


def order(pts: np.ndarray) -> np.ndarray:
    """Corners ordered TL, TR, BR, BL."""
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def densify(poly: np.ndarray, step: float = 2.0) -> np.ndarray:
    """Points sampled every `step` px along a closed polygon."""
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=False):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(out)


def intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    t = np.linalg.solve(np.array([[vx1, -vx2], [vy1, -vy2]]), np.array([x2 - x1, y2 - y1]))[0]
    return np.array([x1 + t * vx1, y1 + t * vy1], np.float32)


def fit_quad(contour: np.ndarray) -> np.ndarray:
    """Four corners (TL, TR, BR, BL) fitted to one blob outline.

    Fits a straight line to the middle 60 % of each side and intersects
    neighbours: the virtual sharp corners of a rounded screen stay stable from
    frame to frame (hull vertices would jitter along the rounding). Falls back
    to the minimum-area rectangle.
    """
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)
    box = order(cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32))
    pts = densify(hull)
    dist, param = [], []
    for a, b in zip(box, np.roll(box, -1, axis=0), strict=False):
        d = b - a
        length = max(float(np.linalg.norm(d)), 1e-6)
        rel = pts - a
        param.append(rel @ d / length**2)
        dist.append(np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / length)
    side = np.argmin(np.array(dist), axis=0)
    lines = []
    for i in range(4):
        sel = pts[(side == i) & (param[i] > 0.2) & (param[i] < 0.8)]
        if len(sel) < 10:
            return box
        lines.append(cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    try:
        return np.array([intersect(lines[i - 1], lines[i]) for i in range(4)], np.float32)
    except np.linalg.LinAlgError:
        return box


def quad(mask: np.ndarray, min_area_fraction: float = 0.01) -> np.ndarray | None:
    """Four corners of the largest green blob, or None (no shape checks)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area_fraction * mask.size:
        return None
    return fit_quad(c)


# ----- quad validation (pure) -----------------------------------------------------------------


@dataclass(frozen=True)
class ShapeLimits:
    """What a device screen may look like in the frame (perspective included)."""

    min_area_fraction: float = 0.01
    max_area_fraction: float = 0.6
    min_angle_deg: float = 45.0
    max_angle_deg: float = 135.0
    min_side_ratio: float = 0.55  # shorter / longer of two opposite sides
    edge_margin: float = 0.02  # corners may lie this far (share of the frame size) outside it
    min_fill: float = 0.85  # keyed blob area / quad area
    max_fill: float = 1.1
    min_solidity: float = 0.92  # keyed blob area / its convex hull area


# Mean width / mean height of the screen quad as seen in the frame. Laptops are landscape;
# phones may be held either way (the range applies to max(aspect, 1 / aspect)).
LAPTOP_ASPECT = (0.9, 3.2)
PHONE_ELONGATION = (1.2, 4.0)


def quad_area(q: np.ndarray) -> float:
    x, y = q[:, 0].astype(np.float64), q[:, 1].astype(np.float64)
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _sides(q: np.ndarray) -> np.ndarray:
    """Lengths of top, right, bottom, left."""
    return np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)


def quad_aspect(q: np.ndarray) -> float:
    top, right, bottom, left = _sides(q)
    return float((top + bottom) / max(left + right, 1e-6))


def quad_diagonal(q: np.ndarray) -> float:
    return float((np.linalg.norm(q[2] - q[0]) + np.linalg.norm(q[3] - q[1])) / 2)


def aspect_problem(aspect: float, device: str | None) -> str | None:
    if device == "laptop":
        lo, hi = LAPTOP_ASPECT
        ok = lo <= aspect <= hi
    elif device == "phone":
        lo, hi = PHONE_ELONGATION
        ok = lo <= max(aspect, 1 / aspect) <= hi
    else:
        ok = LAPTOP_ASPECT[0] <= aspect <= LAPTOP_ASPECT[1] or PHONE_ELONGATION[0] <= max(aspect, 1 / aspect) <= PHONE_ELONGATION[1]
    return None if ok else f"aspect {aspect:.2f} is implausible for a {device or 'device'} screen"


def quad_problem(q: np.ndarray, width: int, height: int, device: str | None, limits: ShapeLimits = ShapeLimits()) -> str | None:
    """Why `q` (TL, TR, BR, BL) cannot be a device screen in a width x height frame, or None."""
    q = np.asarray(q, np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return "no quad"
    edges = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < 8:
        return "degenerate quad"
    nxt = np.roll(edges, -1, axis=0)
    if not (edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0] > 0).all():
        return "not a convex quadrilateral"
    prev = np.roll(edges, 1, axis=0)
    cos = np.einsum("ij,ij->i", -prev, edges) / (np.linalg.norm(prev, axis=1) * lengths)
    angles = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    if angles.min() < limits.min_angle_deg or angles.max() > limits.max_angle_deg:
        return f"corner angles {angles.min():.0f}-{angles.max():.0f} deg are not screen-like"
    top, right, bottom, left = lengths
    if min(top, bottom) / max(top, bottom) < limits.min_side_ratio or min(left, right) / max(left, right) < limits.min_side_ratio:
        return "opposite sides differ too much"
    fraction = quad_area(q) / (width * height)
    if not limits.min_area_fraction <= fraction <= limits.max_area_fraction:
        return f"screen covers {fraction:.1%} of the frame"
    mx, my = limits.edge_margin * width, limits.edge_margin * height
    if (q[:, 0] < -mx).any() or (q[:, 0] > width + mx).any() or (q[:, 1] < -my).any() or (q[:, 1] > height + my).any():
        return "screen extends outside the frame"
    return aspect_problem(quad_aspect(q), device)


def continuity_problem(
    q: np.ndarray, prev: np.ndarray, *, max_shift: float = 0.06, max_area_change: float = 0.15, max_aspect_change: float = 0.12
) -> str | None:
    """Why `q` cannot be the same screen as `prev` a moment later, or None.

    `max_shift` is the largest corner displacement as a share of the screen
    diagonal; the area and aspect limits are relative changes.
    """
    diag = max(quad_diagonal(prev), 1e-6)
    shift = float(np.linalg.norm(np.asarray(q, np.float64) - prev, axis=1).max()) / diag
    if shift > max_shift:
        return f"corners jumped {shift:.1%} of the screen diagonal"
    ratio = quad_area(q) / max(quad_area(prev), 1e-6)
    if not 1 / (1 + max_area_change) <= ratio <= 1 + max_area_change:
        return f"screen area changed x{ratio:.2f}"
    aspect = quad_aspect(q) / max(quad_aspect(prev), 1e-6)
    if not 1 / (1 + max_aspect_change) <= aspect <= 1 + max_aspect_change:
        return f"screen aspect changed x{aspect:.2f}"
    return None


@dataclass(frozen=True)
class ScreenFit:
    quad: np.ndarray
    area: float  # keyed pixels in the blob
    fill: float
    solidity: float


def screen_candidates(mask: np.ndarray, device: str | None, limits: ShapeLimits = ShapeLimits()) -> list[ScreenFit]:
    """Green blobs that look like a device screen, largest first."""
    h, w = mask.shape[:2]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < limits.min_area_fraction * w * h:
            continue
        hull_area = float(cv2.contourArea(cv2.convexHull(c)))
        solidity = area / max(hull_area, 1.0)
        if solidity < limits.min_solidity:
            continue
        q = fit_quad(c)
        fill = area / max(quad_area(q), 1.0)
        if not limits.min_fill <= fill <= limits.max_fill:
            continue
        if quad_problem(q, w, h, device, limits) is not None:
            continue
        out.append(ScreenFit(quad=q, area=area, fill=fill, solidity=solidity))
    return sorted(out, key=lambda f: f.area, reverse=True)


def quad_mask(q: np.ndarray, shape: tuple[int, int], grow: int = 0) -> np.ndarray:
    """Filled (anti-aliased) quad as uint8, optionally dilated by `grow` px."""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(np.asarray(q, np.float32) * 16).astype(np.int32), 255, cv2.LINE_AA, shift=4)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return m


def scale_quad(q: np.ndarray, factor: float) -> np.ndarray:
    c = q.mean(axis=0)
    return ((q - c) * factor + c).astype(np.float32)


@dataclass(frozen=True)
class KeyframeScreen:
    quad: np.ndarray | None  # the single screen-shaped green quad, None when missing or ambiguous
    fraction: float  # keyed share of the frame
    stray_fraction: float  # keyed share of the frame away from the screen
    candidates: int
    problem: str | None  # why the keyframe is not clean, None when it is

    @property
    def ok(self) -> bool:
        return self.problem is None


# Green away from the screen above this share of the frame (a shirt, a plant) makes a keyframe unclean.
MAX_STRAY_FRACTION = 0.004


def detect_keyframe_screen(
    bgr: np.ndarray, device: str | None, limits: ShapeLimits = ShapeLimits(), max_stray_fraction: float = MAX_STRAY_FRACTION
) -> KeyframeScreen:
    """Finds the chroma-green screen on a device_screen keyframe and checks nothing else is green."""
    mask = green_mask(bgr)
    fraction = float((mask > 0).mean())
    cands = screen_candidates(mask, device, limits)
    if not cands:
        return KeyframeScreen(None, fraction, fraction, 0, f"no screen-shaped green quadrilateral (green covers {fraction:.1%})")
    if len(cands) > 1:
        return KeyframeScreen(None, fraction, fraction, len(cands), f"{len(cands)} screen-like green areas")
    q = cands[0].quad
    near = quad_mask(q, mask.shape, grow=max(5, int(0.03 * quad_diagonal(q))))
    stray = float(((mask > 0) & (near == 0)).mean())
    problem = f"green outside the screen covers {stray:.1%} of the frame" if stray > max_stray_fraction else None
    return KeyframeScreen(q, fraction, stray, 1, problem)


def cover_matrix(src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """3x3 map of pixel positions through a cover scale + centre crop (Pillow ImageOps.fit, ffmpeg cover)."""
    s = max(dst_w / src_w, dst_h / src_h)
    return np.array([[s, 0, (dst_w - src_w * s) / 2], [0, s, (dst_h - src_h * s) / 2], [0, 0, 1]], np.float64)


def map_quad(q: np.ndarray, m: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(q, np.float64)[None], m)[0].astype(np.float32)


# ----- tracking -------------------------------------------------------------------------------


class ScreenTracker:
    """Follows the screen quad through a clip, starting from the keyframe's quad.

    Per frame: optical flow (KLT, forward-backward checked) of features on and
    around the device predicts a homography from the last accepted frame; a
    green quad found right at the prediction (same shape, most of the screen
    still keyed) replaces the prediction. The result must pass `quad_problem`
    and a continuity check against the last accepted quad, else the frame is
    lost (None) and the next frame is tracked from the last accepted one.
    """

    def __init__(self, init_quad: np.ndarray, device: str | None, width: int, height: int, limits: ShapeLimits = ShapeLimits()):
        self.quad = np.asarray(init_quad, np.float32)
        self.device = device
        self.width, self.height = width, height
        self.limits = limits
        self._prev_gray: np.ndarray | None = None
        self.gap = 0  # frames since the last accepted one
        self.green_frames = 0

    def update(self, bgr: np.ndarray) -> np.ndarray | None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:
            # First frame = the keyframe (through the Wan/cover resampling): snap to its green if present.
            fit = self._refine(bgr, self.quad, max_shift=0.08)
            return self._accept(fit.quad if fit else self.quad, gray, green=fit is not None)
        slack = 1 + self.gap
        predicted = self._flow(gray)
        base = predicted if predicted is not None else self.quad
        fit = self._refine(bgr, base, max_shift=0.04 * (1 if predicted is not None else slack))
        q = fit.quad if fit is not None else predicted
        if q is None:
            return self._lose()
        if quad_problem(q, self.width, self.height, self.device, self.limits) is not None:
            return self._lose()
        if continuity_problem(q, self.quad, max_shift=0.08 * slack, max_area_change=0.12 * slack, max_aspect_change=0.1 * slack):
            return self._lose()
        return self._accept(q, gray, green=fit is not None)

    def _accept(self, q: np.ndarray, gray: np.ndarray, *, green: bool) -> np.ndarray:
        self.quad = np.asarray(q, np.float32)
        self._prev_gray = gray
        self.gap = 0
        self.green_frames += int(green)
        return self.quad

    def _lose(self) -> None:
        self.gap += 1
        return None

    def _refine(self, bgr: np.ndarray, around: np.ndarray, *, max_shift: float) -> ScreenFit | None:
        near = quad_mask(around, bgr.shape, grow=max(4, int(0.04 * quad_diagonal(around))))
        mask = green_mask(bgr)
        mask[near == 0] = 0
        expected = quad_area(around)
        for fit in screen_candidates(mask, self.device, self.limits):
            if fit.area < REFINE_MIN_COVERAGE * expected:
                continue
            if continuity_problem(fit.quad, around, max_shift=max_shift, max_area_change=0.1, max_aspect_change=0.08) is None:
                return fit
        return None

    def _flow(self, gray: np.ndarray) -> np.ndarray | None:
        prev = self._prev_gray
        assert prev is not None
        region = quad_mask(scale_quad(self.quad, 1.35), gray.shape)
        region[quad_mask(scale_quad(self.quad, 0.88), gray.shape) > 0] = 0  # skip the (flat or hallucinated) screen interior
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=6, mask=region, blockSize=7)
        if pts is None or len(pts) < 8:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, **lk)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((pts - back).reshape(-1, 2), axis=1) < 1.0)
        p0, p1 = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
        if len(p0) < 8:
            return None
        h, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
        if h is not None and inliers is not None and inliers.sum() >= max(8, 0.4 * len(p0)):
            q = map_quad(self.quad, h)
            if continuity_problem(q, self.quad, max_shift=0.08, max_area_change=0.12, max_aspect_change=0.1) is None:
                return q
        m, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if m is None or inliers is None or inliers.sum() < 8:
            return None
        return cv2.transform(self.quad[None], m)[0].astype(np.float32)


# ----- smoothing, stabilisation, compositing (pure) -------------------------------------------


def smooth_track(track: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase temporal smoothing of per-frame corners (N x 4 x 2, NaN where not found)."""
    track = track.copy()
    idx = np.arange(len(track))
    ok = ~np.isnan(track[:, 0, 0])
    if not ok.any():
        return track
    flat = track.reshape(len(track), -1)
    for j in range(flat.shape[1]):
        flat[:, j] = np.interp(idx, idx[ok], flat[ok, j])
    # A 5-frame median drops single-frame outliers before the Gaussian.
    med = np.array([np.median(flat[max(0, i - 2) : i + 3], axis=0) for i in idx])
    if sigma <= 0:
        return med.reshape(track.shape)
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(med, ((r, r), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, j], k, mode="valid") for j in range(med.shape[1])], axis=1)
    return out.reshape(track.shape)


def stabilization(raw: np.ndarray, track: np.ndarray, zoom_factor: float, width: int, height: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Per-frame similarity transforms that put the device on its smoothed track, plus the zoomed track.

    The zoom around the centre hides the borders the shift uncovers.
    """
    zoom = np.array(
        [[zoom_factor, 0, (1 - zoom_factor) * width / 2], [0, zoom_factor, (1 - zoom_factor) * height / 2], [0, 0, 1]],
        np.float32,
    )
    filled = smooth_track(raw, 0)  # median only: fills misses, keeps the real per-frame position
    transforms = []
    for src_q, dst_q in zip(filled, track, strict=False):
        m, _ = cv2.estimateAffinePartial2D(src_q, dst_q)
        if m is None:
            m = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        transforms.append((zoom @ np.vstack([m, [0, 0, 1]]))[:2])
    zoomed = np.array([cv2.transform(q[None], zoom[:2])[0] for q in track.astype(np.float32)])
    return transforms, zoomed


def composite(frame: np.ndarray, ui: np.ndarray, corners: np.ndarray, brightness: float) -> np.ndarray:
    """One output frame: the UI warped into the tracked `corners`, under occluders, with a thin despill ring.

    Nothing outside the neighbourhood of `corners` is touched, however green it is.
    """
    h, w = frame.shape[:2]
    # Pre-shrink the UI close to its on-screen size with area filtering; warpPerspective only
    # interpolates, so a big downscale inside it would alias thin lines and text.
    edge = max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3]))
    k = min(1.0, 1.5 * edge / ui.shape[1])
    small = cv2.resize(ui, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else ui
    src = np.array([[0, 0], [small.shape[1], 0], [small.shape[1], small.shape[0]], [0, small.shape[0]]], np.float32)
    warped = cv2.warpPerspective(
        small, cv2.getPerspectiveTransform(src, corners), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    warped = np.clip(warped.astype(np.float32) * brightness, 0, 255)
    # Alpha = the tracked quad grown 1 px (covers the keyed fringe), minus occluders.
    poly = quad_mask(corners, (h, w), grow=1)
    search = cv2.dilate(poly, np.ones((13, 13), np.uint8)) > 127
    mask = green_mask(frame)
    mask[~search] = 0
    inside = poly > 127
    coverage = float((mask[inside] > 0).mean()) if inside.any() else 0.0
    keep: np.ndarray | float = 1.0
    if coverage >= OCCLUSION_MIN_COVERAGE:
        occluder = np.where(search & (mask == 0), 255, 0).astype(np.uint8)
        occluder = cv2.morphologyEx(occluder, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        occluder = cv2.GaussianBlur(occluder, (5, 5), 0)
        keep = 1 - occluder.astype(np.float32) / 255
    soft = (poly.astype(np.float32) / 255) * keep
    leftover = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255
    soft = np.maximum(soft, leftover * keep)
    base = frame.astype(np.float32)
    # Despill only in a thin ring around the screen (bezel/fingers), never elsewhere in the scene.
    ring = cv2.dilate(poly, np.ones((21, 21), np.uint8)) > 0
    capped = np.minimum(base[..., 1], np.maximum(base[..., 0], base[..., 2]) + 12)
    base[..., 1] = np.where(ring, capped, base[..., 1])
    return (warped * soft[..., None] + base * (1 - soft[..., None])).astype(np.uint8)


def green_fraction(bgr: np.ndarray) -> float:
    """Share of the frame keyed as screen (0..1)."""
    return float((green_mask(bgr) > 0).mean())


# ----- video I/O ----------------------------------------------------------------------------------


def decode_args(ffmpeg: str, path: Path) -> list[str]:
    return [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]


def encode_args(ffmpeg: str, out: Path, *, width: int, height: int, fps: int, preset: str, crf: int) -> list[str]:
    return [
        ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-r", str(fps), "-movflags", "+faststart", str(out),
    ]


def _frames(ffmpeg: str, path: Path, width: int, height: int, check_abort: AbortCheck | None) -> Iterator[np.ndarray]:
    dec = subprocess.Popen(decode_args(ffmpeg, path), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    size = width * height * 3
    try:
        assert dec.stdout is not None
        while True:
            if check_abort:
                check_abort()
            chunk = dec.stdout.read(size)
            if len(chunk) < size:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
    finally:
        # The consumer may stop early (UI recording longer than the scene): stop the decoder quietly.
        if dec.stdout:
            dec.stdout.close()
        dec.kill()
        dec.wait()


@dataclass(frozen=True)
class ReplaceResult:
    frames: int
    misses: int  # frames where the tracked screen was rejected (interpolated from neighbours)
    green_frames: int = 0  # frames whose quad was refined by the green key

    @property
    def detected(self) -> bool:
        return self.frames > 0 and self.misses < self.frames


def lost_problem(misses: int, frames: int, max_lost_fraction: float) -> str | None:
    """Why a track with `misses` rejected frames out of `frames` is unusable, or None (pure)."""
    if frames <= 0:
        return "no frames"
    if misses > max_lost_fraction * frames:
        return f"the screen was lost in {misses} of {frames} frames"
    return None


def replace_screen(
    scene: Path,
    ui: Path,
    out: Path,
    *,
    ffmpeg: str,
    ffprobe: str,
    fps: int,
    init_quad: np.ndarray | None = None,
    device: str | None = None,
    brightness: float = 0.95,
    smooth: float = 4.0,
    stabilize: float = 1.03,
    max_lost_fraction: float = 0.15,
    preset: str = "medium",
    crf: int = 17,
    check_abort: AbortCheck | None = None,
    on_progress: Progress | None = None,
) -> ReplaceResult:
    """Writes `out` (H.264 yuv420p, +faststart, `fps`).

    `init_quad` is the screen on the first frame (from the keyframe); without
    it the first frame must show exactly one screen-shaped green quad. Raises
    MediaError (not retryable) when the screen cannot be followed.
    """
    info = probe(ffprobe, scene)
    if not info.width or not info.height:
        raise MediaError("screen replace: the scene has no video stream", retryable=False)
    w, h = info.width, info.height
    expected = max(1, info.frames or round(info.duration_s * fps))

    tracker: ScreenTracker | None = None
    if init_quad is not None:
        tracker = ScreenTracker(init_quad, device, w, h)
    raw_list = []
    for n, frame in enumerate(_frames(ffmpeg, scene, w, h, check_abort)):
        if tracker is None:
            first = detect_keyframe_screen(frame, device)
            if first.quad is None:
                raise MediaError(f"screen replace: no screen on the first frame ({first.problem})", retryable=False)
            tracker = ScreenTracker(first.quad, device, w, h)
        q = tracker.update(frame)
        raw_list.append(q if q is not None else np.full((4, 2), np.nan, np.float32))
        if on_progress and n % 10 == 0:
            on_progress(0.4 * min(1.0, n / expected))
    if not raw_list or tracker is None:
        raise MediaError("screen replace: could not decode the scene", retryable=False)
    raw = np.array(raw_list, np.float32)
    misses = int(np.isnan(raw[:, 0, 0]).sum())
    problem = lost_problem(misses, len(raw), max_lost_fraction)
    if problem:
        raise MediaError(f"screen replace: {problem}", retryable=False)
    track = smooth_track(raw, smooth)
    transforms = None
    if stabilize > 0:
        transforms, track = stabilization(raw, track, stabilize, w, h)

    ui_is_video = ui.suffix.lower() in VIDEO_SUFFIXES
    still = None
    ui_iter: Iterator[np.ndarray] | None = None
    if ui_is_video:
        ui_info = probe(ffprobe, ui)
        if not ui_info.width or not ui_info.height:
            raise MediaError("screen replace: the screen recording has no video stream", retryable=False)
        ui_iter = _frames(ffmpeg, ui, ui_info.width, ui_info.height, check_abort)
    else:
        still = cv2.imread(str(ui), cv2.IMREAD_COLOR)
        if still is None:
            raise MediaError("screen replace: cannot read the UI image", retryable=False)

    enc = subprocess.Popen(
        encode_args(ffmpeg, out, width=w, height=h, fps=fps, preset=preset, crf=crf),
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    count = 0
    last_ui = None
    try:
        assert enc.stdin is not None
        for frame in _frames(ffmpeg, scene, w, h, check_abort):
            if count >= len(track):
                break
            if ui_iter is not None:
                last_ui = next(ui_iter, last_ui)  # hold the last UI frame if the recording is shorter
                ui_frame = last_ui
            else:
                ui_frame = still
            if transforms is not None:
                frame = cv2.warpAffine(frame, transforms[count], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            out_frame = composite(frame, ui_frame, track[count].astype(np.float32), brightness) if ui_frame is not None else frame
            enc.stdin.write(np.ascontiguousarray(out_frame).tobytes())
            count += 1
            if on_progress and count % 10 == 0:
                on_progress(0.4 + 0.6 * min(1.0, count / len(track)))
        enc.stdin.close()
        stderr = enc.stderr.read().decode("utf-8", "replace") if enc.stderr else ""
        code = enc.wait()
    except BaseException:
        if enc.poll() is None:
            enc.kill()
            enc.wait()
        raise
    finally:
        if ui_iter is not None:
            ui_iter.close()  # type: ignore[attr-defined]
    if code != 0:
        tail = " | ".join(stderr.strip().splitlines()[-4:])
        raise MediaError(f"screen replace encoder exited with {code}: {tail}"[:1500], retryable=False)
    if on_progress:
        on_progress(1.0)
    return ReplaceResult(frames=count, misses=misses, green_frames=tracker.green_frames)


def describe(result: ReplaceResult) -> str:
    return f"{result.frames} frames, {result.misses} without a detected screen ({fmt(100 * result.misses / max(1, result.frames))}%)"

