import cv2
import numpy as np
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "static" / "samples"


def _organic_polygon(
    cx: int,
    cy: int,
    rx: float,
    ry: float,
    rng: np.random.Generator,
    n_pts: int = 18,
    jaggedness: float = 0.22,
) -> np.ndarray:
    """Generate an organic irregular polygon for natural botanical lesions."""
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    rot = float(rng.uniform(0, 2 * np.pi))
    pts = []
    for a in angles:
        r_scale = 1.0 + float(rng.uniform(-jaggedness, jaggedness))
        px = rx * r_scale * np.cos(a)
        py = ry * r_scale * np.sin(a)
        x_rot = cx + px * np.cos(rot) - py * np.sin(rot)
        y_rot = cy + px * np.sin(rot) + py * np.cos(rot)
        pts.append([int(round(x_rot)), int(round(y_rot))])
    return np.array(pts, dtype=np.int32)


def _create_base_leaf(size: int = 512, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Create a realistic botanical leaf with serrated margins, petiole, and orchard bokeh."""
    rng = np.random.default_rng(seed)

    # Soft out-of-focus orchard soil & mulch bokeh background (neutral warm earth-brown)
    bg = np.zeros((size, size, 3), dtype=np.uint8)
    bg[:, :] = (42, 48, 52)
    for _ in range(18):
        bx, by = int(rng.integers(0, size)), int(rng.integers(0, size))
        br = int(rng.integers(25, 80))
        col = (
            int(rng.integers(34, 50)),
            int(rng.integers(40, 56)),
            int(rng.integers(44, 62)),
        )
        cv2.circle(bg, (bx, by), br, col, -1)
    noise = rng.normal(0, 6, (size, size, 3)).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (25, 25), 0)

    # Organic ovate leaf mask with serrated margin
    y, x = np.ogrid[:size, :size]
    cx, cy = size // 2, int(size * 0.48)
    nx = (x - cx) / (size * 0.29)
    ny = (y - cy) / (size * 0.38)
    theta = np.arctan2(ny, nx)
    serration = 0.025 * np.sin(24.0 * theta)
    taper = np.clip(1.0 - 0.34 * (-ny), 0.42, 1.25)
    leaf_eq = (nx / taper) ** 2 + ny ** 2
    leaf_mask = (leaf_eq <= (1.0 + serration)).astype(np.uint8) * 255

    # Petiole (stem) at bottom
    cv2.line(
        leaf_mask,
        (cx, int(size * 0.84)),
        (cx + int(rng.integers(-6, 7)), int(size * 0.96)),
        255,
        10,
    )
    leaf_mask = cv2.GaussianBlur(leaf_mask, (5, 5), 0)
    _, leaf_mask = cv2.threshold(leaf_mask, 127, 255, cv2.THRESH_BINARY)

    # Multi-scale chlorophyll variation + directional sunlight
    leaf = np.zeros((size, size, 3), dtype=np.float32)
    leaf[:, :] = (40.0, 134.0, 56.0)
    low_freq = rng.normal(0, 14, (size // 16, size // 16, 3)).astype(np.float32)
    low_freq = cv2.resize(low_freq, (size, size), interpolation=cv2.INTER_CUBIC)
    leaf += low_freq

    # Directional sunlight gradient (top-left warm, bottom-right shaded)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    sun = ((size - xx) * 0.5 + (size - yy) * 0.5) / size * 24.0 - 12.0
    leaf[:, :, 1] += sun * 0.9
    leaf[:, :, 2] += sun * 0.6
    leaf = np.clip(leaf, 0, 255).astype(np.uint8)

    # Midrib vein (tapered)
    for t in np.linspace(0.11, 0.95, 40):
        py = int(size * t)
        thickness = max(2, int(6 * t))
        cv2.circle(leaf, (cx, py), thickness // 2, (72, 168, 86), -1)

    # Curved lateral veins
    for i in range(-3, 4):
        y0 = cy + i * 42
        if 75 < y0 < size - 85:
            pts_l = np.array(
                [[cx, y0], [cx - 48, y0 - 14], [cx - 98, y0 - 38]], dtype=np.int32
            )
            pts_r = np.array(
                [[cx, y0], [cx + 48, y0 - 14], [cx + 98, y0 - 38]], dtype=np.int32
            )
            cv2.polylines(leaf, [pts_l], False, (64, 158, 78), 2, cv2.LINE_AA)
            cv2.polylines(leaf, [pts_r], False, (64, 158, 78), 2, cv2.LINE_AA)

    # Subtle micro-texture
    tex = rng.normal(0, 4, (size, size, 3)).astype(np.int16)
    leaf = np.clip(leaf.astype(np.int16) + tex, 0, 255).astype(np.uint8)

    # Soft cast shadow on background
    shadow_mask = cv2.GaussianBlur(leaf_mask, (31, 31), 0).astype(np.float32) / 255.0
    shadow_shift = np.roll(shadow_mask, shift=(10, 12), axis=(0, 1))[:, :, None]
    bg_shadowed = (bg.astype(np.float32) * (1.0 - 0.35 * shadow_shift)).astype(np.uint8)

    mask_3 = cv2.merge([leaf_mask, leaf_mask, leaf_mask]) > 0
    img = np.where(mask_3, leaf, bg_shadowed)
    return img, leaf_mask


def _draw_apple_scab(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    ys, xs = np.where(mask > 0)
    for _ in range(13):
        idx = rng.integers(0, len(xs))
        px, py = int(xs[idx]), int(ys[idx])
        rx, ry = float(rng.uniform(10, 22)), float(rng.uniform(8, 18))
        poly_outer = _organic_polygon(px, py, rx, ry, rng, n_pts=14, jaggedness=0.28)
        poly_inner = _organic_polygon(px, py, rx * 0.55, ry * 0.55, rng, n_pts=12, jaggedness=0.25)
        cv2.fillPoly(out, [poly_outer], (22, 40, 46), cv2.LINE_AA)
        cv2.fillPoly(out, [poly_inner], (16, 24, 28), cv2.LINE_AA)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return np.where(cv2.merge([mask, mask, mask]) > 0, out, img)


def _draw_powdery_mildew(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy().astype(np.float32)
    ys, xs = np.where(mask > 0)
    overlay = np.zeros_like(out)
    for _ in range(18):
        idx = rng.integers(0, len(xs))
        px, py = int(xs[idx]), int(ys[idx])
        rx, ry = float(rng.uniform(16, 36)), float(rng.uniform(12, 28))
        poly = _organic_polygon(px, py, rx, ry, rng, n_pts=16, jaggedness=0.30)
        cv2.fillPoly(overlay, [poly], (232, 238, 235), cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (17, 17), 0)
    alpha = np.clip(overlay[:, :, 0:1] / 255.0 * 0.78, 0, 0.78)
    blended = out * (1 - alpha) + overlay * alpha
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return np.where(cv2.merge([mask, mask, mask]) > 0, blended, img)


def _draw_cedar_apple_rust(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    ys, xs = np.where(mask > 0)
    for _ in range(15):
        idx = rng.integers(0, len(xs))
        px, py = int(xs[idx]), int(ys[idx])
        r = float(rng.uniform(9, 17))
        poly_halo = _organic_polygon(px, py, r + 4, r + 3, rng, n_pts=14, jaggedness=0.22)
        poly_rust = _organic_polygon(px, py, r, r * 0.9, rng, n_pts=14, jaggedness=0.22)
        poly_core = _organic_polygon(px, py, max(2.5, r * 0.35), max(2.5, r * 0.35), rng, n_pts=10, jaggedness=0.2)
        cv2.fillPoly(out, [poly_halo], (35, 195, 235), cv2.LINE_AA)
        cv2.fillPoly(out, [poly_rust], (25, 125, 240), cv2.LINE_AA)
        cv2.fillPoly(out, [poly_core], (20, 35, 70), cv2.LINE_AA)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return np.where(cv2.merge([mask, mask, mask]) > 0, out, img)


def _draw_grape_black_rot(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    ys, xs = np.where(mask > 0)
    for _ in range(12):
        idx = rng.integers(0, len(xs))
        px, py = int(xs[idx]), int(ys[idx])
        r = float(rng.uniform(12, 22))
        poly_outer = _organic_polygon(px, py, r + 2, r + 1, rng, n_pts=14, jaggedness=0.24)
        poly_inner = _organic_polygon(px, py, max(4, r - 3), max(4, r - 3), rng, n_pts=14, jaggedness=0.22)
        cv2.fillPoly(out, [poly_outer], (28, 22, 42), cv2.LINE_AA)
        cv2.fillPoly(out, [poly_inner], (58, 92, 138), cv2.LINE_AA)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return np.where(cv2.merge([mask, mask, mask]) > 0, out, img)


def _draw_tomato_early_blight(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    ys, xs = np.where(mask > 0)
    for _ in range(10):
        idx = rng.integers(0, len(xs))
        px, py = int(xs[idx]), int(ys[idx])
        r = float(rng.uniform(15, 26))
        poly_halo = _organic_polygon(px, py, r + 6, r + 5, rng, n_pts=16, jaggedness=0.22)
        poly_nec = _organic_polygon(px, py, r, r * 0.92, rng, n_pts=16, jaggedness=0.22)
        poly_ring = _organic_polygon(px, py, max(4, r * 0.62), max(4, r * 0.58), rng, n_pts=14, jaggedness=0.18)
        poly_core = _organic_polygon(px, py, max(2, r * 0.32), max(2, r * 0.30), rng, n_pts=12, jaggedness=0.18)
        cv2.fillPoly(out, [poly_halo], (40, 200, 215), cv2.LINE_AA)
        cv2.fillPoly(out, [poly_nec], (30, 52, 78), cv2.LINE_AA)
        cv2.polylines(out, [poly_ring], True, (22, 38, 58), 2, cv2.LINE_AA)
        cv2.fillPoly(out, [poly_core], (18, 28, 45), cv2.LINE_AA)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return np.where(cv2.merge([mask, mask, mask]) > 0, out, img)


SAMPLE_SPECS = [
    ("healthy_apple.png", "Healthy Apple Leaf", "healthy", 101),
    ("apple_scab.png", "Apple Scab (Venturia inaequalis)", "apple_scab", 202),
    ("powdery_mildew.png", "Powdery Mildew (Podosphaera)", "powdery_mildew", 303),
    ("cedar_apple_rust.png", "Cedar Apple Rust (Gymnosporangium)", "cedar_apple_rust", 404),
    ("grape_black_rot.png", "Grape Black Rot (Guignardia)", "grape_black_rot", 505),
    ("tomato_early_blight.png", "Tomato Early Blight (Alternaria)", "tomato_early_blight", 606),
]


def ensure_samples(force: bool = False) -> list[dict]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for filename, label, disease_key, seed in SAMPLE_SPECS:
        path = SAMPLES_DIR / filename
        if force or not path.exists():
            rng = np.random.default_rng(seed)
            base_img, leaf_mask = _create_base_leaf(512, seed=seed)
            if disease_key == "healthy":
                final_img = base_img
            elif disease_key == "apple_scab":
                final_img = _draw_apple_scab(base_img, leaf_mask, rng)
            elif disease_key == "powdery_mildew":
                final_img = _draw_powdery_mildew(base_img, leaf_mask, rng)
            elif disease_key == "cedar_apple_rust":
                final_img = _draw_cedar_apple_rust(base_img, leaf_mask, rng)
            elif disease_key == "grape_black_rot":
                final_img = _draw_grape_black_rot(base_img, leaf_mask, rng)
            elif disease_key == "tomato_early_blight":
                final_img = _draw_tomato_early_blight(base_img, leaf_mask, rng)
            else:
                final_img = base_img
            cv2.imwrite(str(path), final_img)

        results.append(
            {
                "id": filename.replace(".png", ""),
                "filename": filename,
                "label": label,
                "disease_key": disease_key,
                "url": f"/static/samples/{filename}",
            }
        )
    return results
