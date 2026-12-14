"""Physics-inspired synthetic all-weather & day/night domain randomization for CARLA pure-vision models.

Shared across:
  - train/wp/dataset.py & train/wp/train_aux.py (wp_head_aux.onnx)
  - train/light_cls/ (light_cls.onnx)
  - train/busstop/ (busstop_det.onnx & busstop_right_det.onnx)
  - train/yolo/ (CARLA domain fine-tuned yolo11n_384x640.onnx)

Never applies horizontal flips to driving/busstop frames (preserves right-hand traffic, yellow-left, curb-right invariants).
"""
from __future__ import annotations

import cv2
import numpy as np


def _apply_bloom(img_f: np.ndarray, thr: float, strength: float, ksize: int) -> np.ndarray:
    """Additive halo/bloom around bright lamps (traffic lights, headlights, streetlights, wet reflections)."""
    bright = np.maximum(img_f - thr, 0.0) / max(255.0 - thr, 1.0)
    if float(bright.max()) < 0.02:
        return img_f
    k = int(ksize) | 1
    halo = cv2.GaussianBlur(bright, (k, k), 0) * (255.0 * strength)
    return np.clip(img_f + halo, 0.0, 255.0)


def apply_overcast_haze(img_bgr: np.ndarray, rng: np.random.Generator, strength: float | None = None) -> np.ndarray:
    """Overcast blue-grey cloud cast + depth-weighted atmospheric haze/fog (stronger near horizon)."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)
    # Cool overcast tint & slight darkening
    b_gain = float(rng.uniform(1.02, 1.12))
    g_gain = float(rng.uniform(0.96, 1.04))
    r_gain = float(rng.uniform(0.86, 0.98))
    dim = float(rng.uniform(0.68, 0.94))
    out *= np.array([b_gain, g_gain, r_gain], dtype=np.float32) * dim

    # Depth-like haze: peaks around horizon y ~ 0.42*h, lighter right in front of bumper
    s = float(rng.uniform(0.12, 0.42)) if strength is None else float(strength)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    horizon = float(rng.uniform(0.36, 0.50))
    depth_w = np.exp(-((ys - horizon) / 0.34) ** 2) * 0.75 + 0.25
    alpha = np.clip(s * depth_w, 0.0, 0.65)[:, :, None]
    fog_val = float(rng.uniform(145.0, 205.0))
    fog_col = np.array([fog_val * 1.04, fog_val * 1.01, fog_val * 0.97], dtype=np.float32)
    out = out * (1.0 - alpha) + fog_col * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_wet_asphalt_reflection(img_bgr: np.ndarray, rng: np.random.Generator, road_y0_frac: float = 0.52) -> np.ndarray:
    """Simulate wet asphalt darkening + vertical SSR puddle reflections in the lower road ROI."""
    h, w = img_bgr.shape[:2]
    y0 = int(np.clip(round(h * road_y0_frac), 1, h - 2))
    out = img_bgr.astype(np.float32)

    # Darken road surface base (wet asphalt has lower diffuse albedo)
    wet_dim = float(rng.uniform(0.62, 0.86))
    out[y0:] *= wet_dim

    # Build vertical mirrored reflection from upper scene into lower road region
    src_h = min(y0, h - y0)
    upper = out[y0 - src_h:y0][::-1].copy()
    if upper.shape[0] < (h - y0):
        upper = cv2.resize(upper, (w, h - y0), interpolation=cv2.INTER_LINEAR)
    # Vertical specular smear (characteristic of wet asphalt / puddles)
    k_v = int(rng.choice([9, 13, 17, 21]))
    refl = cv2.GaussianBlur(upper, (3, k_v), 0)

    # Spatially varying puddle mask (smooth low-freq patches across road)
    pw, ph = max(4, w // 32), max(4, (h - y0) // 16)
    puddle = rng.uniform(0.0, 1.0, (ph, pw)).astype(np.float32)
    puddle = cv2.resize(puddle, (w, h - y0), interpolation=cv2.INTER_CUBIC)
    puddle = np.clip((puddle - float(rng.uniform(0.25, 0.50))) * 2.2, 0.0, 1.0)
    # Stronger reflection further down/ahead, blended gently
    strength = float(rng.uniform(0.18, 0.48))
    mix = (puddle * strength)[:, :, None]
    out[y0:] = out[y0:] * (1.0 - mix * 0.5) + refl * mix
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _fast_blur(arr: np.ndarray, scale: int, ksize: int) -> np.ndarray:
    """Fast multi-scale Gaussian blur (downsample -> small blur -> bilinear upsample): ~10x faster for wide halos."""
    h, w = arr.shape[:2]
    sw, sh = max(4, w // scale), max(4, h // scale)
    k = max(3, int(ksize) | 1)
    small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_wet_night_specular_glare(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    road_y0_frac: float = 0.46,
    strength: float | None = None,
) -> np.ndarray:
    """Simulate CARLA UE4 wet-night specular asphalt glare streaks & headlight/streetlight road reflections.

    Specifically reproduces the bright white/amber stretched reflections on dark wet asphalt
    that washed out lane edges and spiked wp_head_aux lateral error at MidRainyNight/HardRainNight s=120..160m.
    Preserves geometry (no spatial warping of lane positions) with smooth horizon feathering (~2-3 ms/frame).
    """
    h, w = img_bgr.shape[:2]
    y0 = int(np.clip(round(h * road_y0_frac), 1, h - 2))
    rh = h - y0
    out = img_bgr.astype(np.float32)
    road = out[y0:]

    # Smooth vertical feather near horizon so reflection never creates an artificial horizontal seam
    y_fade = np.clip(np.linspace(0.0, 1.0, rh, dtype=np.float32) / 0.22, 0.0, 1.0)[:, None]

    # 1. Extract bright upper-scene lamps (streetlights, signals, windows) and smear vertically onto wet asphalt
    src_h = min(y0, rh)
    upper = out[y0 - src_h:y0][::-1]
    if upper.shape[0] < rh:
        upper = cv2.resize(upper, (w, rh), interpolation=cv2.INTER_LINEAR)
    bright_up = np.maximum(upper - float(rng.uniform(120.0, 160.0)), 0.0)
    # Fast anisotropic vertical smear at half-res
    sw, sh = max(8, w // 2), max(8, rh // 2)
    sm = cv2.resize(bright_up, (sw, sh), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (3, int(rng.choice([13, 19, 25]))), 0)
    lamp_smear = cv2.resize(sm, (w, rh), interpolation=cv2.INTER_LINEAR)

    # Smooth spatially varying wet-puddle roughness mask across road
    pw, ph = max(4, w // 28), max(4, rh // 14)
    puddle = rng.uniform(0.0, 1.0, (ph, pw)).astype(np.float32)
    puddle = cv2.resize(puddle, (w, rh), interpolation=cv2.INTER_CUBIC)
    puddle = np.clip((puddle - float(rng.uniform(0.22, 0.45))) * 2.3, 0.0, 1.0) * y_fade
    s_base = float(rng.uniform(0.45, 1.05)) if strength is None else float(strength)
    road = road + lamp_smear * (puddle[:, :, None] * s_base)

    # 2. Explicit stretched specular glare streaks & translucent sheen pools (drawn at 1/4 res -> fast smooth blur!)
    gw, gh = max(16, w // 4), max(12, rh // 4)
    glare_s = np.zeros((gh, gw, 3), dtype=np.float32)
    n_streaks = int(rng.integers(2, 6))
    for _ in range(n_streaks):
        cx = int(rng.integers(int(0.05 * gw), max(int(0.95 * gw), 2)))
        cy = int(rng.integers(int(0.22 * gh), max(int(0.92 * gh), 3)))
        if rng.random() < 0.65:
            ax = max(2, int(rng.uniform(0.018, 0.075) * gw))
            ay = max(3, int(rng.uniform(0.14, 0.44) * gh))
            ang = float(rng.uniform(-22.0, 22.0))
        else:
            ax = max(3, int(rng.uniform(0.08, 0.22) * gw))
            ay = max(3, int(rng.uniform(0.10, 0.28) * gh))
            ang = float(rng.uniform(-12.0, 12.0))
        # Mix cool-white headlight glare and warm-amber sodium streetlight reflection (BGR)
        if rng.random() < 0.52:
            col = np.array([232.0, 240.0, 250.0], dtype=np.float32) * float(rng.uniform(0.28, 0.72))
        else:
            col = np.array([115.0, 185.0, 248.0], dtype=np.float32) * float(rng.uniform(0.30, 0.70))
        m = np.zeros((gh, gw), dtype=np.float32)
        cv2.ellipse(m, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1)
        glare_s += m[:, :, None] * col

    glare_s = cv2.GaussianBlur(glare_s, (11, 11), 0)
    glare = cv2.resize(glare_s, (w, rh), interpolation=cv2.INTER_LINEAR)
    glare *= (0.40 + 0.60 * puddle)[:, :, None] * y_fade[:, :, None]

    # Translucent screen-like specular blend: washes out asphalt grain realistically without hard white cutouts
    glare_alpha = np.clip(glare / 255.0, 0.0, 0.78)
    road = road * (1.0 - 0.45 * glare_alpha) + glare * 0.85
    out[y0:] = road
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_lens_raindrops(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    heavy: bool = False,
    max_drops: int | None = None,
) -> np.ndarray:
    """Simulate UE4 translucent camera-lens raindrop blobs with optical defocus, refraction shift, and rim sheen.

    Matches CARLA 0.9.15 HardRainNoon / HardRainNight screen-space lens droplets (~2-3 ms/frame).
    """
    h, w = img_bgr.shape[:2]
    min_dim = min(h, w)
    if min_dim < 24:
        return img_bgr

    # Fast 1/4-res Gaussian defocus + slight refraction shift inside water droplets
    k_small = int(rng.choice([5, 7, 9]))
    blur_soft = _fast_blur(img_bgr.astype(np.float32), scale=4, ksize=k_small)
    dx = int(rng.choice([-1, 1])) * max(2, int(round(w * float(rng.uniform(0.005, 0.014)))))
    dy = int(rng.choice([-1, 1])) * max(2, int(round(h * float(rng.uniform(0.008, 0.020)))))
    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    blur_refr = cv2.warpAffine(blur_soft, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    n_lo, n_hi = (9, 22) if heavy else (4, 12)
    if max_drops is not None:
        n_hi = max(2, min(n_hi, int(max_drops)))
        n_lo = min(n_lo, n_hi - 1)
    n_drops = int(rng.integers(max(1, n_lo), max(2, n_hi + 1)))

    # Draw masks at 1/2 res and feather once -> ~10x faster and silky-smooth optical edges
    mw, mh = max(16, w // 2), max(16, h // 2)
    m_min = min(mh, mw)
    alpha_s = np.zeros((mh, mw), dtype=np.float32)
    rim_s = np.zeros((mh, mw), dtype=np.float32)
    for _ in range(n_drops):
        cx = int(rng.integers(0, mw))
        cy = int(rng.integers(0, mh))
        r_base = float(rng.uniform(0.022, 0.078 if heavy else 0.060)) * m_min
        rx = max(2, int(round(r_base * float(rng.uniform(0.75, 1.30)))))
        ry = max(2, int(round(r_base * float(rng.uniform(0.85, 1.45)))))
        ang = float(rng.uniform(-25.0, 25.0))
        op = float(rng.uniform(0.55, 0.92 if heavy else 0.84))
        cv2.ellipse(alpha_s, (cx, cy), (rx, ry), ang, 0, 360, op, -1)
        cv2.ellipse(rim_s, (cx, cy), (rx, ry), ang, 0, 360, float(rng.uniform(0.15, 0.38)), max(1, min(rx, ry) // 5))

    kf = max(5, (int(round(m_min * 0.032)) | 1))
    kf = min(kf, 15)
    alpha_map = np.clip(cv2.resize(cv2.GaussianBlur(alpha_s, (kf, kf), 0), (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 0.94)
    rim_map = np.clip(cv2.resize(cv2.GaussianBlur(rim_s, (kf, kf), 0), (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 0.55)

    src = img_bgr.astype(np.float32)
    mean_lum = float(src.mean())
    if mean_lum > 85.0:
        drop_img = blur_refr * float(rng.uniform(0.92, 1.06)) + float(rng.uniform(8.0, 22.0))
        rim_val = float(rng.uniform(16.0, 38.0))
    else:
        drop_img = blur_refr * float(rng.uniform(0.82, 1.12)) + float(rng.uniform(2.0, 10.0))
        rim_val = float(rng.uniform(10.0, 28.0))

    a3 = alpha_map[:, :, None]
    out = src * (1.0 - a3) + drop_img * a3 + rim_map[:, :, None] * rim_val
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_adverse_lens_and_glare(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    is_night: bool = False,
    heavy: bool = False,
    allow_lens_drops: bool = True,
    allow_specular_glare: bool = True,
) -> np.ndarray:
    """Inject fresh randomized specular wet-night glare & UE4 lens raindrop blobs onto already-adverse frames."""
    out = apply_photometric_jitter(img_bgr, rng, mild=True)
    if is_night and allow_specular_glare and rng.random() < (0.60 if heavy else 0.45):
        out = apply_wet_night_specular_glare(out, rng)
    if allow_lens_drops and rng.random() < (0.65 if heavy else 0.45):
        out = apply_lens_raindrops(out, rng, heavy=heavy)
    if rng.random() < (0.35 if heavy else 0.22):
        out = apply_rain_streaks(out, rng, heavy=heavy)
    return out


def apply_rain_streaks(img_bgr: np.ndarray, rng: np.random.Generator, heavy: bool = False) -> np.ndarray:
    """Overlay realistic semi-transparent falling rain streaks + slight atmospheric softness."""
    h, w = img_bgr.shape[:2]
    layer = np.zeros((h, w), dtype=np.float32)
    n_drops = int(rng.integers(220, 480) if heavy else rng.integers(80, 220))
    # Scale count smoothly for smaller images
    area_scale = np.clip((h * w) / (360.0 * 640.0), 0.25, 1.5)
    n_drops = max(25, int(n_drops * area_scale))

    slant = float(rng.uniform(-0.22, 0.22))
    xs = rng.integers(0, w, size=n_drops)
    ys = rng.integers(0, h, size=n_drops)
    lens = rng.integers(10 if heavy else 7, 28 if heavy else 18, size=n_drops)
    intens = rng.uniform(0.20, 0.55 if heavy else 0.38, size=n_drops)
    for x0, y0, ln, val in zip(xs, ys, lens, intens):
        x1 = int(np.clip(x0 + slant * ln, 0, w - 1))
        y1 = int(np.clip(y0 + ln, 0, h - 1))
        cv2.line(layer, (int(x0), int(y0)), (x1, y1), float(val), 1, cv2.LINE_AA)

    layer = cv2.GaussianBlur(layer, (3, 3), 0)
    out = img_bgr.astype(np.float32)
    streak_col = np.array([215.0, 215.0, 210.0], dtype=np.float32)
    a = np.clip(layer, 0.0, 0.65)[:, :, None]
    out = out * (1.0 - a) + streak_col * a
    if heavy and rng.random() < 0.55:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_night_lighting(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    headlight_cone: bool = True,
    streetlights: bool = True,
    wet_bloom: bool = False,
) -> np.ndarray:
    """Convert daylight image into realistic CARLA night scene: dark ambient + headlight cone + warm streetlamps + lamp bloom."""
    h, w = img_bgr.shape[:2]
    src = img_bgr.astype(np.float32)

    # Preserve already-bright emissive pixels (traffic light lamps, bright highlights) before global darkening
    max_ch = src.max(axis=2, keepdims=True)
    emissive = np.clip((max_ch - 215.0) / 40.0, 0.0, 1.0)

    # Nonlinear darkening + warm-amber CARLA streetlight ambient cast (matches real ClearNight [26,39,45] & HardRainNight [16,25,31]!)
    if wet_bloom:
        gamma = float(rng.uniform(1.75, 2.35))
        scale = float(rng.uniform(0.08, 0.20))
    else:
        gamma = float(rng.uniform(1.50, 2.05))
        scale = float(rng.uniform(0.14, 0.28))
    night_tint = np.array([rng.uniform(0.62, 0.85), rng.uniform(0.86, 1.00), rng.uniform(1.02, 1.15)], dtype=np.float32)
    out = 255.0 * np.power(np.clip(src / 255.0, 0.0, 1.0), gamma) * scale * night_tint

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn, xn = yy / max(h - 1, 1), xx / max(w - 1, 1)

    # Dual ego low-beam headlight illumination cone on road ahead
    if headlight_cone:
        cx_l = float(rng.uniform(0.32, 0.42))
        cx_r = float(rng.uniform(0.58, 0.68))
        cy = float(rng.uniform(0.76, 0.90))
        sx = float(rng.uniform(0.18, 0.28))
        sy = float(rng.uniform(0.16, 0.26))
        beam_l = np.exp(-(((xn - cx_l) / sx) ** 2 + ((yn - cy) / sy) ** 2))
        beam_r = np.exp(-(((xn - cx_r) / sx) ** 2 + ((yn - cy) / sy) ** 2))
        # Taper softly above horizon
        road_gate = np.clip((yn - 0.44) / 0.16, 0.0, 1.0)
        beam = np.clip((beam_l + beam_r) * 0.72, 0.0, 1.35) * road_gate
        gain = float(rng.uniform(1.8, 3.6))
        hl_tint = np.array([0.94, 0.99, 1.05], dtype=np.float32)
        out = out * (1.0 + beam[:, :, None] * gain * hl_tint) + beam[:, :, None] * float(rng.uniform(8.0, 22.0)) * hl_tint

    # Warm sodium streetlight overhead pools
    if streetlights:
        n_lamps = int(rng.integers(1, 4))
        sodium = np.array([45.0, 125.0, 195.0], dtype=np.float32)  # warm amber BGR
        for _ in range(n_lamps):
            lx = float(rng.uniform(0.08, 0.92))
            ly = float(rng.uniform(0.22, 0.68))
            lsx = float(rng.uniform(0.10, 0.24))
            lsy = float(rng.uniform(0.09, 0.20))
            pool = np.exp(-(((xn - lx) / lsx) ** 2 + ((yn - ly) / lsy) ** 2))
            amp = float(rng.uniform(0.22, 0.55))
            out = out + pool[:, :, None] * (sodium * amp)

    # Restore emissive lights (lamps stay glowing brightly at night!) + add realistic halo/bloom
    out = out * (1.0 - emissive * 0.7) + src * (emissive * 0.92)
    out = _apply_bloom(out, thr=165.0, strength=float(rng.uniform(0.35, 0.85 if wet_bloom else 0.60)), ksize=11 if wet_bloom else 7)

    # Low-light camera sensor noise
    noise_sd = float(rng.uniform(2.0, 7.5))
    out += rng.normal(0.0, noise_sd, size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_sunset_glare(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Warm low-angle sunset tint + directional lens glare (addresses ClearSunset HSV/contrast shift)."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)
    tint = np.array([rng.uniform(0.68, 0.85), rng.uniform(0.88, 1.02), rng.uniform(1.08, 1.28)], dtype=np.float32)
    out *= tint * float(rng.uniform(0.75, 1.05))
    # Soft sun glare near upper horizon
    if rng.random() < 0.7:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gx = float(rng.uniform(0.15, 0.85)) * w
        gy = float(rng.uniform(0.15, 0.45)) * h
        rad = max(w, h) * float(rng.uniform(0.20, 0.40))
        glare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * rad * rad))
        g_col = np.array([80.0, 155.0, 235.0], dtype=np.float32) * float(rng.uniform(0.25, 0.55))
        out += glare[:, :, None] * g_col
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_photometric_jitter(img_bgr: np.ndarray, rng: np.random.Generator, mild: bool = False) -> np.ndarray:
    """Standard brightness/contrast/gamma/color/shadow jitter (no horizontal flip)."""
    out = img_bgr.astype(np.float32)
    if mild:
        alpha = float(rng.uniform(0.84, 1.16))
        beta = rng.uniform(-12.0, 12.0, size=(1, 1, 3)).astype(np.float32)
        cgain = rng.uniform(0.94, 1.06, size=(1, 1, 3)).astype(np.float32)
    else:
        alpha = float(rng.uniform(0.70, 1.30))
        beta = rng.uniform(-20.0, 20.0, size=(1, 1, 3)).astype(np.float32)
        cgain = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
    out = np.clip(out * alpha * cgain + beta, 0.0, 255.0)

    if rng.random() < (0.30 if mild else 0.45):
        gamma = float(rng.uniform(0.85, 1.18) if mild else rng.uniform(0.75, 1.30))
        out = 255.0 * np.power(out / 255.0, gamma)

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if not mild and rng.random() < 0.35:
        # Random polygon shadow in lower half
        h, w = out_u8.shape[:2]
        x1, x2 = int(rng.integers(0, w)), int(rng.integers(0, w))
        y1, y2 = int(rng.integers(int(0.35 * h), h)), int(rng.integers(int(0.45 * h), h))
        pts = np.array([[x1, y1], [x2, y1], [int(rng.integers(0, w)), y2], [int(rng.integers(0, w)), y2]], np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        shade = float(rng.uniform(0.50, 0.82))
        of = out_u8.astype(np.float32)
        of[mask > 0] *= shade
        out_u8 = np.clip(of, 0, 255).astype(np.uint8)

    if rng.random() < (0.15 if mild else 0.22):
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), 0)
    return out_u8


def augment_allweather_bgr(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    is_already_adverse: bool = False,
    headlight_cone: bool = True,
    weather_tag: str | None = None,
    allow_lens_drops: bool = True,
    allow_specular_glare: bool = True,
) -> np.ndarray:
    """Unified v3 all-weather + day/night + wet-night specular glare & UE4 lens-raindrop augmentation.

    - If `is_already_adverse=True` (real CARLA rain/wet/night frame): NEVER double-darken!
      - On `clearnight`: 45% mild jitter (preserve crisp ClearNight), 55% domain-bridge to synthetic
        MidRainyNight/HardRainNight (wet specular glare + rain streaks + UE4 lens raindrop blobs!).
      - On real rain/night-rain (`hardrainnight`, `midrainynight`, `hardrainnoon`, `wetnoon`):
        mild jitter + randomized UE4 lens raindrop blobs + (if night) randomized specular road glare
        so models cannot memorize static puddle/droplet positions!
    - If `is_already_adverse=False` (clear daylight frame): sample across clear photometric (28%),
      day rain+wet+lens drops (20%), clear night (16%), wet-night/mid-rain-night/hard-rain-night with
      specular glare & lens raindrops (28%), and sunset glare (8%).
    """
    wt = (weather_tag or "").lower()
    if is_already_adverse:
        out = apply_photometric_jitter(img_bgr, rng, mild=True)
        is_night = "night" in wt
        if wt == "clearnight":
            # Bridge real ClearNight (incl. recovery runs!) -> photorealistic MidRainyNight / HardRainNight:
            # Wet asphalt drops diffuse albedo (p50: 28 -> ~16) before adding bright wet specular glare & lens droplets!
            u = float(rng.random())
            if u < 0.55:
                return out
            heavy = u >= 0.80
            wet_f = out.astype(np.float32)
            wet_gamma = float(rng.uniform(1.12, 1.38 if heavy else 1.25))
            wet_scale = float(rng.uniform(0.54, 0.74 if heavy else 0.82))
            out = np.clip(255.0 * np.power(np.clip(wet_f / 255.0, 0.0, 1.0), wet_gamma) * wet_scale, 0.0, 255.0).astype(np.uint8)
            if allow_specular_glare:
                out = apply_wet_night_specular_glare(out, rng)
            if rng.random() < 0.80:
                out = apply_rain_streaks(out, rng, heavy=heavy)
            if allow_lens_drops and rng.random() < (0.75 if heavy else 0.45):
                out = apply_lens_raindrops(out, rng, heavy=heavy)
            return out
        # Real rain / wet / night-rain frame: moderate randomized glare & lens drops (no heavy double-degradation!)
        if is_night and allow_specular_glare and rng.random() < 0.28:
            out = apply_wet_night_specular_glare(out, rng, strength=float(rng.uniform(0.35, 0.85)))
        if allow_lens_drops and rng.random() < 0.28:
            out = apply_lens_raindrops(out, rng, heavy=("hardrain" in wt and rng.random() < 0.45))
        if rng.random() < 0.18:
            out = apply_rain_streaks(out, rng, heavy=False)
        return out

    u = float(rng.random())
    if u < 0.28:
        return apply_photometric_jitter(img_bgr, rng, mild=False)
    if u < 0.48:
        # Daytime wet / mid-rain / heavy-rain + UE4 lens raindrop blobs
        heavy = rng.random() < 0.55
        out = apply_overcast_haze(img_bgr, rng)
        out = apply_wet_asphalt_reflection(out, rng)
        if rng.random() < 0.80:
            out = apply_rain_streaks(out, rng, heavy=heavy)
        if allow_lens_drops and rng.random() < (0.75 if heavy else 0.35):
            out = apply_lens_raindrops(out, rng, heavy=heavy)
        return apply_photometric_jitter(out, rng, mild=True)
    if u < 0.64:
        # Clear night + headlights + streetlights
        out = apply_night_lighting(img_bgr, rng, headlight_cone=headlight_cone, streetlights=True, wet_bloom=False)
        if rng.random() < 0.30:
            out = apply_wet_asphalt_reflection(out, rng)
        return out
    if u < 0.92:
        # MidRainyNight / HardRainNight: dark + wet specular road glare + rain + UE4 lens raindrops + lamp bloom!
        heavy = rng.random() < 0.55
        out = apply_wet_asphalt_reflection(img_bgr, rng)
        out = apply_night_lighting(out, rng, headlight_cone=headlight_cone, streetlights=True, wet_bloom=True)
        if allow_specular_glare:
            out = apply_wet_night_specular_glare(out, rng)
        out = apply_rain_streaks(out, rng, heavy=heavy)
        if allow_lens_drops and rng.random() < (0.85 if heavy else 0.55):
            out = apply_lens_raindrops(out, rng, heavy=heavy)
        return out
    # Sunset / warm glare
    out = apply_sunset_glare(img_bgr, rng)
    return apply_photometric_jitter(out, rng, mild=True)


def augment_tl_crop_bgr(
    crop_bgr: np.ndarray,
    rng: np.random.Generator,
    is_lit: bool = True,
    is_already_adverse: bool = False,
) -> np.ndarray:
    """Weather & night-halo augmentation for 32x16 traffic-light crops (preserves lamp position & color!)."""
    out = crop_bgr.astype(np.float32)
    h, w = out.shape[:2]

    if is_already_adverse:
        # Gentle jitter on real rain/wet/night crops (avoid double-darkening or erasing dim lamps)
        gain = float(rng.uniform(0.84, 1.18))
        bias = float(rng.uniform(-8.0, 8.0))
        out = np.clip(out * gain + bias, 0.0, 255.0)
        if is_lit and rng.random() < 0.30:
            out = _apply_bloom(out, thr=150.0, strength=float(rng.uniform(0.20, 0.55)), ksize=int(rng.choice([3, 5])))
        if rng.random() < 0.18:
            # Mild raindrop lens blur on small TL crop
            out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.35, 0.85)))
        if rng.random() < 0.15:
            out += rng.normal(0.0, float(rng.uniform(1.5, 4.0)), size=out.shape).astype(np.float32)
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    # Single-regime weather transform on clear crops so lamp hue & vertical slot stay crisp
    u = float(rng.random())
    if u < 0.32:
        # Mild clear exposure jitter
        out = np.clip(out * float(rng.uniform(0.78, 1.24)) + float(rng.uniform(-10.0, 10.0)), 0.0, 255.0)
    elif u < 0.60:
        # Night dark-housing transform + lamp glow
        lum = out.max(axis=2, keepdims=True)
        lamp_w = np.clip((lum - 140.0) / 80.0, 0.0, 1.0) if is_lit else np.zeros_like(lum)
        bg_dim = float(rng.uniform(0.18, 0.48))
        out = out * (bg_dim + (1.0 - bg_dim) * lamp_w)
        if is_lit and rng.random() < 0.70:
            out = _apply_bloom(out, thr=145.0, strength=float(rng.uniform(0.25, 0.65)), ksize=int(rng.choice([3, 5])))
    elif u < 0.86:
        # Wet-lens halo + light rain streak + mild raindrop defocus
        if is_lit:
            out = _apply_bloom(out, thr=145.0, strength=float(rng.uniform(0.22, 0.60)), ksize=int(rng.choice([3, 5])))
        out = np.clip(out * float(rng.uniform(0.72, 1.08)), 0.0, 255.0)
        if rng.random() < 0.35:
            out_u8 = out.astype(np.uint8)
            x0 = int(rng.integers(0, w))
            cv2.line(out_u8, (x0, 0), (int(np.clip(x0 + rng.integers(-2, 3), 0, w - 1)), h - 1), (195, 195, 195), 1)
            out = 0.78 * out + 0.22 * out_u8.astype(np.float32)
        if rng.random() < 0.30:
            out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.35, 0.90)))
    else:
        # Overcast haze / slight softness
        a = float(rng.uniform(0.08, 0.25))
        fog = float(rng.uniform(115.0, 175.0))
        out = out * (1.0 - a) + fog * a
        if rng.random() < 0.40:
            out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.3, 0.75)))

    if rng.random() < 0.20:
        out += rng.normal(0.0, float(rng.uniform(1.5, 4.5)), size=out.shape).astype(np.float32)

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


WEATHER_TAG_ORDER = (
    "hardrainnight",
    "midrainynight",
    "midrainnight",
    "softrainnight",
    "wetnight",
    "clearnight",
    "hardrainnoon",
    "midrainynoon",
    "midrainnoon",
    "softrainnoon",
    "wetnoon",
    "clearsunset",
    "cloudynoon",
    "clearnoon",
    "nightrain",
    "night",
    "wet",
    "rain",
    "cloudy",
    "sunset",
)


def infer_weather_tag(path_or_name: str) -> str:
    """Canonical weather tag parser (handles MidRainyNight, HardRainNight, etc. before generic 'night'/'rain')."""
    s = path_or_name.lower()
    for tag in WEATHER_TAG_ORDER:
        if tag in s:
            if tag == "midrainnight":
                return "midrainynight"
            if tag == "midrainnoon":
                return "midrainynoon"
            return tag
    return "clear"


def is_night_rain_tag(tag: str) -> bool:
    t = (tag or "").lower()
    return ("night" in t) and any(k in t for k in ("rain", "wet", "storm"))


def infer_is_adverse(path_or_name: str) -> bool:
    """Detect whether a run path/name already comes from an adverse weather/night CARLA recording."""
    s = path_or_name.lower()
    return any(k in s for k in ("rain", "wet", "night", "sunset", "fog", "storm", "hardrain", "midrain", "softrain"))
