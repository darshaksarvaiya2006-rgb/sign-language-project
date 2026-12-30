import cv2
import numpy as np

# ---- Typography & drawing ----
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# ---- Colors (BGR) ----
WHITE = (255, 255, 255)
GREY = (190, 190, 190)
GREEN = (0, 255, 128)
AMBER = (0, 200, 255)
ORANGE = (0, 165, 255)
BLUE = (255, 200, 100)
RED = (80, 80, 255)


def rounded_mask(h, w, x, y, rw, rh, r):
    """Anti-aliased rounded rectangle mask (uint8, 0-255)."""
    m = np.zeros((h, w), np.uint8)
    if rw <= 0 or rh <= 0:
        return m
    r = max(0, min(r, rw // 2, rh // 2))
    cv2.rectangle(m, (x + r, y), (x + rw - r, y + rh), 255, -1)
    cv2.rectangle(m, (x, y + r), (x + rw, y + rh - r), 255, -1)
    for cx, cy in [
        (x + r, y + r),
        (x + rw - r, y + r),
        (x + r, y + rh - r),
        (x + rw - r, y + rh - r),
    ]:
        cv2.circle(m, (cx, cy), r, 255, -1, AA)
    return m


def glass_panel(img, x, y, w, h, r=22, shadow_pad=30, shadow_alpha=0.40, sheen_top=0.15):
    """Floating frosted-glass panel: shadow + blurred backdrop + tint + border."""
    H, W = img.shape[:2]
    x, y = max(x, 0), max(y, 0)
    w, h = min(w, W - x), min(h, H - y)
    if w <= 1 or h <= 1:
        return
    r = max(0, min(r, h // 2, w // 2))

    # Grab backdrop BEFORE the shadow so the glass isn't darkened by it
    backdrop = img[y:y + h, x:x + w].copy()

    # Soft drop shadow
    rx0, ry0 = max(x - shadow_pad, 0), max(y - shadow_pad, 0)
    rx1, ry1 = min(x + w + shadow_pad, W), min(y + h + shadow_pad, H)
    roi = img[ry0:ry1, rx0:rx1]
    sm = rounded_mask(ry1 - ry0, rx1 - rx0, x - rx0, y - ry0 + 8, w, h, r)
    sm = cv2.GaussianBlur(sm, (0, 0), 14).astype(np.float32) / 255.0 * shadow_alpha
    roi[:] = (roi.astype(np.float32) * (1 - sm[..., None])).astype(np.uint8)

    # Frosted backdrop (blur at low-res for speed)
    small = cv2.resize(backdrop, (max(w // 6, 1), max(h // 6, 1)))
    small = cv2.GaussianBlur(small, (0, 0), 3)
    blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Tint + vertical sheen
    sheen = np.linspace(sheen_top, 0.03, h, dtype=np.float32)[:, None, None] * 255
    glass = blurred * 0.70 + 40 * 0.30 + sheen

    # Composite through rounded mask
    pm = rounded_mask(h, w, 0, 0, w - 1, h - 1, r)
    alpha_map = (cv2.GaussianBlur(pm, (3, 3), 0).astype(np.float32) / 255.0)[..., None]
    dest = img[y:y + h, x:x + w]
    dest[:] = np.clip(
        glass * alpha_map + dest.astype(np.float32) * (1 - alpha_map), 0, 255
    ).astype(np.uint8)

    # Thin bright border
    cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    bm = np.zeros((h, w), np.uint8)
    cv2.polylines(bm, cnts, True, 255, 1, AA)
    b = (bm.astype(np.float32) / 255.0 * 0.45)[..., None]
    dest[:] = (dest.astype(np.float32) * (1 - b) + 255 * b).astype(np.uint8)


def fill_rounded(img, x, y, w, h, r, color, alpha=1.0):
    """Solid (optionally translucent) rounded rectangle."""
    H, W = img.shape[:2]
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
        return
    r = max(0, min(r, h // 2, w // 2))
    m = rounded_mask(h, w, 0, 0, w - 1, h - 1, r)
    a = (cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32) / 255.0 * alpha)[..., None]
    roi = img[y:y + h, x:x + w]
    col = np.array(color, np.float32)
    roi[:] = (roi.astype(np.float32) * (1 - a) + col * a).astype(np.uint8)


def progress_bar(img, x0, x1, y, frac, color, thickness=8):
    """Rounded progress bar centered on y."""
    frac = max(0.0, min(1.0, float(frac)))
    top = y - thickness // 2
    fill_rounded(img, x0, top, x1 - x0, thickness, thickness // 2, WHITE, 0.20)
    fw = int((x1 - x0) * frac)
    if fw > 0:
        fill_rounded(img, x0, top, max(fw, thickness), thickness, thickness // 2, color, 1.0)


def keycap(img, x, y, key, desc, h=26):
    """Draws a small keyboard-key chip + description. Returns next x."""
    (kw, _), _ = cv2.getTextSize(key, FONT, 0.5, 1)
    cap_w = kw + 16
    fill_rounded(img, x, y, cap_w, h, 6, WHITE, 0.25)
    cv2.putText(img, key, (x + 8, y + h - 8), FONT, 0.5, WHITE, 1, AA)
    (dw, _), _ = cv2.getTextSize(desc, FONT, 0.5, 1)
    cv2.putText(img, desc, (x + cap_w + 8, y + h - 8), FONT, 0.5, (220, 220, 220), 1, AA)
    return x + cap_w + 8 + dw + 24


def put_centered(img, text, cx, y, scale, color, thickness):
    """Draw horizontally centered text."""
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(img, text, (cx - tw // 2, y), FONT, scale, color, thickness, AA)


def fit_scale(text, scale, thickness, max_w, min_scale=0.5):
    """Shrink font scale until the text fits max_w."""
    while scale > min_scale and cv2.getTextSize(text, FONT, scale, thickness)[0][0] > max_w:
        scale -= 0.05
    return scale


def wrap_text(text, font, scale, thickness, max_width):
    """Split text into lines that fit inside max_width."""
    lines, current = [], ""
    for word in text.split():
        test = f"{current} {word}".strip()
        if cv2.getTextSize(test, font, scale, thickness)[0][0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines
