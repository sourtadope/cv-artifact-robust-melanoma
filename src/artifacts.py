"""Procedural dermoscopic artifact synthesiser (my contribution, part i).

Six artifact types that are spuriously correlated with the diagnosis in public dermoscopy data:
    hair, ruler, ink, dark_corner, gel_bubble, patch (colour calibration patch)
plus "occlusion" (generic grey rectangles, used only for ablation b).

All artifacts are placed OUTSIDE an estimated lesion region, so the diagnostic evidence is not covered:
the label of x' = A_k(x) stays the label of x.

    from artifacts import add_artifacts
    x_art, kinds = add_artifacts(img_uint8_rgb, types=["hair", "ruler"], rng=np.random.default_rng(0))
"""
import cv2
import numpy as np

TYPES = ["hair", "ruler", "ink", "dark_corner", "gel_bubble", "patch"]
ALL_TYPES = TYPES + ["occlusion"]


# ----------------------------------------------------------------------------- lesion region
def lesion_mask(img):
    """Rough lesion mask: the dark blob closest to the image centre (Otsu on a blurred grey image).
    Falls back to a central ellipse when no plausible blob is found. Returns bool HxW."""
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), max(h, w) / 60)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # ignore dark borders / corners
    border = np.zeros_like(th)
    cv2.ellipse(border, (w // 2, h // 2), (int(w * 0.47), int(h * 0.47)), 0, 0, 360, 255, -1)
    th = cv2.bitwise_and(th, border)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(th)
    best, best_d = 0, 1e9
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 0.01 * h * w:
            continue
        d = np.hypot(cent[i][0] - w / 2, cent[i][1] - h / 2)
        if d < best_d:
            best, best_d = i, d
    if best == 0 or stats[best, cv2.CC_STAT_AREA] > 0.7 * h * w:
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (w // 2, h // 2), (int(w * 0.3), int(h * 0.3)), 0, 0, 360, 1, -1)
        return m.astype(bool)
    m = (lab == best).astype(np.uint8)
    k = max(3, int(min(h, w) * 0.06)) | 1  # safety margin around the lesion
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m.astype(bool)


def _blend(img, layer, alpha, keep_out):
    """alpha-blend `layer` (HxWx3 float) with per-pixel alpha (HxW float), never inside keep_out."""
    a = (alpha * (~keep_out)).astype(np.float32)[..., None]
    out = img.astype(np.float32) * (1 - a) + layer.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _bezier(p0, p1, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2).astype(np.int32)


def _point_outside(rng, keep_out, margin=0.05):
    h, w = keep_out.shape
    for _ in range(200):
        x = int(rng.uniform(margin, 1 - margin) * w)
        y = int(rng.uniform(margin, 1 - margin) * h)
        if not keep_out[y, x]:
            return np.array([x, y], float)
    return np.array([w * margin, h * margin])


# ----------------------------------------------------------------------------- artifact types
def hair(img, rng, keep_out):
    h, w = img.shape[:2]
    alpha = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(4, 18)):
        p0 = _point_outside(rng, keep_out, 0.0)
        ang = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.2, 0.6) * min(h, w)
        p2 = p0 + length * np.array([np.cos(ang), np.sin(ang)])
        p1 = (p0 + p2) / 2 + rng.normal(0, 0.12 * length, 2)
        pts = _bezier(p0, p1, p2)
        cv2.polylines(alpha, [pts], False, float(rng.uniform(0.6, 0.95)), int(rng.integers(1, 3)), cv2.LINE_AA)
    colour = np.array(rng.choice([[30, 20, 15], [60, 40, 30], [15, 15, 15]]), np.float32)
    layer = np.broadcast_to(colour, img.shape)
    return _blend(img, layer, alpha, keep_out)


def ruler(img, rng, keep_out):
    h, w = img.shape[:2]
    thick = int(rng.uniform(0.07, 0.13) * min(h, w))
    light = rng.random() < 0.6
    bg = (rng.uniform(215, 250, 3) if light else rng.uniform(20, 60, 3)).astype(np.uint8)
    fg = (20, 20, 20) if light else (230, 230, 230)
    side = int(rng.integers(4))
    L = max(h, w) + 200
    strip = np.zeros((thick, L, 3), np.uint8)
    strip[:] = bg
    step = int(rng.uniform(0.025, 0.045) * min(h, w))
    for i, x in enumerate(range(0, L, max(step, 3))):
        tick = thick * (0.7 if i % 10 == 0 else 0.45 if i % 5 == 0 else 0.25)
        cv2.line(strip, (x, 0), (x, int(tick)), fg, 1, cv2.LINE_AA)
    # paste the strip along one border, slightly rotated
    off = int(rng.uniform(0.0, 0.06) * min(h, w))
    rot = rng.uniform(-8, 8)
    s = np.zeros((h + 200, w + 200, 3), np.uint8)
    a = np.zeros((h + 200, w + 200), np.float32)
    y0 = 100 + off  # top border of the image inside the padded canvas
    s[y0:y0 + thick, :] = strip[:, : s.shape[1]]
    a[y0:y0 + thick, :] = rng.uniform(0.75, 0.95)
    # rotate around the image centre so that the strip lies along the chosen border
    M = cv2.getRotationMatrix2D(((w + 200) / 2, (h + 200) / 2), rot + 90 * side, 1.0)
    s = cv2.warpAffine(s, M, (w + 200, h + 200))
    a = cv2.warpAffine(a, M, (w + 200, h + 200))
    return _blend(img, s[100:100 + h, 100:100 + w], a[100:100 + h, 100:100 + w], keep_out)


def ink(img, rng, keep_out):
    h, w = img.shape[:2]
    alpha = np.zeros((h, w), np.float32)
    colour = np.array(rng.choice([[110, 40, 150], [60, 50, 170], [40, 40, 40], [30, 90, 60]]), np.float32)
    if rng.random() < 0.5:  # marker line around / next to the lesion
        p0, p2 = _point_outside(rng, keep_out), _point_outside(rng, keep_out)
        p1 = (p0 + p2) / 2 + rng.normal(0, 0.15 * min(h, w), 2)
        cv2.polylines(alpha, [_bezier(p0, p1, p2)], False, 0.8, int(rng.integers(3, 8)), cv2.LINE_AA)
    else:  # a few dots
        for _ in range(rng.integers(1, 5)):
            c = _point_outside(rng, keep_out)
            cv2.circle(alpha, tuple(int(v) for v in c), int(rng.integers(3, 9)), 0.85, -1, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)
    return _blend(img, np.broadcast_to(colour, img.shape), alpha, keep_out)


def dark_corner(img, rng, keep_out):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2 + rng.normal(0, 0.03 * w), h / 2 + rng.normal(0, 0.03 * h)
    r = np.hypot(xx - cx, yy - cy) / (0.5 * np.hypot(w, h))
    r0 = rng.uniform(0.62, 0.82)
    alpha = np.clip((r - r0) / rng.uniform(0.03, 0.08), 0, 1)
    return _blend(img, np.zeros_like(img), alpha, keep_out)


def gel_bubble(img, rng, keep_out):
    h, w = img.shape[:2]
    out = img.copy()
    for _ in range(rng.integers(1, 7)):
        c = _point_outside(rng, keep_out)
        rad = int(rng.uniform(0.02, 0.09) * min(h, w))
        alpha = np.zeros((h, w), np.float32)
        cv2.circle(alpha, tuple(int(v) for v in c), rad, 0.25, -1, cv2.LINE_AA)       # translucent body
        cv2.circle(alpha, tuple(int(v) for v in c), rad, 0.8, max(1, rad // 6), cv2.LINE_AA)  # bright rim
        hl = c + np.array([-0.35, -0.35]) * rad                                        # specular highlight
        cv2.circle(alpha, tuple(int(v) for v in hl), max(1, rad // 4), 0.9, -1, cv2.LINE_AA)
        out = _blend(out, np.full_like(img, 245), cv2.GaussianBlur(alpha, (0, 0), 0.8), keep_out)
    return out


def patch(img, rng, keep_out):
    h, w = img.shape[:2]
    alpha = np.zeros((h, w), np.float32)
    colour = np.array(rng.choice([[230, 60, 40], [40, 160, 70], [40, 90, 200], [240, 200, 40], [250, 250, 250]]),
                      np.float32)
    corner = rng.integers(4)
    rad = int(rng.uniform(0.04, 0.08) * min(h, w))
    m = int(rng.uniform(0.06, 0.15) * min(h, w))
    c = [(m, m), (w - m, m), (m, h - m), (w - m, h - m)][corner]
    if rng.random() < 0.5:
        cv2.circle(alpha, c, rad, 0.95, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(alpha, (c[0] - rad, c[1] - rad), (c[0] + rad, c[1] + rad), 0.95, -1)
    return _blend(img, np.broadcast_to(colour, img.shape), alpha, keep_out)


def occlusion(img, rng, keep_out):
    """Ablation (b): generic CoarseDropout-like grey rectangles, also outside the lesion."""
    h, w = img.shape[:2]
    alpha = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(1, 5)):
        c = _point_outside(rng, keep_out)
        sw, sh = (rng.uniform(0.05, 0.15, 2) * [w, h]).astype(int)
        cv2.rectangle(alpha, (int(c[0] - sw), int(c[1] - sh)), (int(c[0] + sw), int(c[1] + sh)), 1.0, -1)
    return _blend(img, np.full_like(img, 127), alpha, keep_out)


FUNCS = dict(hair=hair, ruler=ruler, ink=ink, dark_corner=dark_corner, gel_bubble=gel_bubble, patch=patch,
             occlusion=occlusion)


def add_artifacts(img, types=TYPES, rng=None, n=(1, 2), mask=None):
    """Insert 1–2 artifacts of randomly chosen types from `types` outside the lesion.
    img: HxWx3 uint8 RGB. Returns (new image, list of inserted types)."""
    rng = rng if rng is not None else np.random.default_rng()
    keep_out = lesion_mask(img) if mask is None else mask
    k = int(rng.integers(n[0], n[1] + 1))
    kinds = list(rng.choice(types, size=min(k, len(types)), replace=False))
    out = img
    for kind in kinds:
        out = FUNCS[kind](out, rng, keep_out)
    return out, kinds
