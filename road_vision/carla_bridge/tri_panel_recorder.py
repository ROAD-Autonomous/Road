"""Broadcast-grade 3-Panel Synchronized Full-Lap MP4 Recorder (Harness Visualization Only).

Layout (1920 x 1080 @ 10 FPS default, exact 1:1 realtime with 20 Hz CARLA via stride=2, H.264 yuv420p):
  - Top-Left    (960 x 476): CARLA 3rd-person chase view + crisp HUD (VID mm:ss | SIM t | s | Weather | km/h)
  - Middle Strip (960 x 64): Perception header + telemetry + live S1~S9 scenario PASS/FAIL badges
  - Bottom-Left (960 x 540): High-res 16:9 Front Vision Camera with live object detection & perception overlays:
                             aux_seg (drivable/lane/yellow) + FSD curved WP ribbon + YOLO boxes (veh/ped/TL RED/YEL/GRN/OFF)
                             + bus-stop front/right detections + compact DWELL/CURB corner PiP during stops
  - Right Half  (960 x 1080): Live Chrome-captured ROAD 관제 대시보드 (http://127.0.0.1:8765)

All PIL/OpenCV compositing and H.264 encoding run on a dedicated background worker thread so the CARLA control
loop suffers near-zero latency and ZERO frames are dropped (guaranteed exact 1:1 video_sync.json mapping).

Strictly harness/visualization only — NEVER imported by road_vision/ runtime (R1/R4 pure vision preserved).
"""
import json
import math
import os
import queue
import shutil
import subprocess
import threading
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from road_vision import config as C
from road_vision.perception.distance import ground_to_pixel
from carla_bridge.quad_cam import (
    _draw_corner_box,
    _draw_fsd_path,
    _draw_pill_label,
    draw_right_wide_overlay,
    draw_side_camera_overlay,
)


SCEN_ORDER = [
    ("S4", "정상"),
    ("S5", "승객"),
    ("S1", "무단횡"),
    ("S7", "차량"),
    ("S8", "선행"),
    ("S6", "정류장"),
    ("S2", "횡단보"),
    ("S3", "가림"),
    ("S9", "인접"),
]

CMD_KR = {"L": "좌회전(L)", "R": "우회전(R)", "S": "직진(S)"}
BRK_KR = {
    "tl": "적신호",
    "ped": "보행자",
    "lead": "선행차",
    "stop_mgr": "정류장",
    "wp_curve": "코너",
    "wp_jx_turn": "교차로",
    "occlusion": "가림주의",
    "crosswalk": "횡단보도",
    "cross_veh": "교차차량",
    "rtor_cross_veh": "교차차량",
}

WEATHER_KR = {
    "ClearNoon": "맑은 낮",
    "ClearNight": "맑은 밤",
    "MidRainyNoon": "낮 우천",
    "MidRainyNight": "밤 우천",
    "HardRainNoon": "낮 폭우",
    "HardRainNight": "밤 폭우",
    "WetNoon": "젖은 노면",
    "SoftRainNoon": "약한 비",
    "CloudyNoon": "흐린 낮",
    "ClearSunset": "일몰",
}


def _find_ffmpeg():
    env_ff = os.environ.get("ROAD_FFMPEG_EXE")
    if env_ff and os.path.isfile(env_ff):
        return env_ff
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff
    cands = [
        r"C:\Users\lsy\AppData\Local\Programs\Python\Python312\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe",
    ]
    for cand in cands:
        if os.path.isfile(cand):
            return cand
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    return None


def _load_font(size, bold=False):
    cands = (
        [r"C:\Windows\Fonts\malgunbd.ttf", r"C:\Windows\Fonts\malgun.ttf"]
        if bold else
        [r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf"]
    )
    for p in cands:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fmt_mmss(sec):
    sec = max(0.0, float(sec))
    mm = int(sec // 60)
    ss = int(sec % 60)
    return f"{mm:02d}:{ss:02d}"


def _draw_aux_seg_overlay(img, aux_seg, crop_top=0.45):
    """Blend translucent aux_seg [drivable, lane_line (, yellow_center)] onto the 960x540 front camera image."""
    if aux_seg is None:
        return
    try:
        seg = np.asarray(aux_seg, dtype=np.float32)
        if seg.ndim != 3 or seg.shape[0] < 1:
            return
        H, W = img.shape[:2]
        y0 = max(0, min(H - 1, int(round(H * float(crop_top)))))
        rh = H - y0
        if rh <= 4:
            return
        roi = img[y0:H, :]

        # Channel 0: Drivable road surface (subtle emerald wash)
        ch0 = cv2.resize(seg[0], (W, rh), interpolation=cv2.INTER_LINEAR)
        m_driv = ch0 >= 0.50
        if m_driv.any():
            tint = np.array([70, 175, 45], dtype=np.float32)
            roi[m_driv] = np.clip(roi[m_driv].astype(np.float32) * 0.84 + tint * 0.16, 0, 255).astype(np.uint8)

        # Channel 1: Lane markings (crisp cyan-white)
        if seg.shape[0] >= 2:
            ch1 = cv2.resize(seg[1], (W, rh), interpolation=cv2.INTER_LINEAR)
            m_lane = ch1 >= 0.45
            if m_lane.any():
                tint_l = np.array([255, 230, 85], dtype=np.float32)
                roi[m_lane] = np.clip(roi[m_lane].astype(np.float32) * 0.52 + tint_l * 0.48, 0, 255).astype(np.uint8)

        # Channel 2: Yellow center line (or warm-yellow intersection on 2-ch)
        if seg.shape[0] >= 3:
            ch2 = cv2.resize(seg[2], (W, rh), interpolation=cv2.INTER_LINEAR)
            m_yel = ch2 >= 0.45
        elif seg.shape[0] >= 2:
            b = roi[..., 0].astype(np.int16)
            g = roi[..., 1].astype(np.int16)
            r = roi[..., 2].astype(np.int16)
            m_yel = m_lane & (r - b >= 10) & (g - b >= 6) & (r >= 35)
        else:
            m_yel = None
        if m_yel is not None and m_yel.any():
            tint_y = np.array([20, 215, 255], dtype=np.float32)
            roi[m_yel] = np.clip(roi[m_yel].astype(np.float32) * 0.40 + tint_y * 0.60, 0, 255).astype(np.uint8)
    except Exception:
        pass


def render_front_panel_960x540(
    front_bgr,
    aux_seg=None,
    aux_crop_top=0.45,
    wp_mu=None,
    yolo_viz=None,
    dets_fallback=None,
    pdets_fallback=None,
    active_ped_boxes=(),
    lead_box=None,
    tl_info=None,
    stop_front_det=None,
    stop_right_det=None,
    bsrc=None,
    v=0.0,
    steer_rad=0.0,
    wp_cmd="S",
    stop_state="DRIVE",
    lh_e=None,
    aux_seg_on=0,
    pip_bgr=None,
    pip_label=None,
    pip_boxes=(),
    pip_kind="door",
):
    """Render high-res 960x540 Front Vision Camera with aux_seg, FSD WP ribbon, YOLO boxes, TL RED/YEL/GRN/OFF, and Bus Stop."""
    W, H = 960, 540
    if front_bgr is None or front_bgr.size == 0:
        img = np.zeros((H, W, 3), dtype=np.uint8)
    else:
        img = cv2.resize(front_bgr, (W, H), interpolation=cv2.INTER_LINEAR)

    sx = W / float(C.IMG_W)
    sy = H / float(C.IMG_H)

    # 1. aux_seg drivable + lane + yellow center-line overlay
    _draw_aux_seg_overlay(img, aux_seg, crop_top=aux_crop_top)

    # 2. FSD curved path ribbon (clean smooth ribbon + rails + chevrons, zero center dots)
    _draw_fsd_path(img, steer_rad=steer_rad, wp_mu=wp_mu, bsrc=bsrc, stop_state=stop_state, v=v)

    # 3. YOLO boxes scaled 1.5x onto 960x540 (crisp labels for VEH, PED, TL RED/YEL/GRN/OFF)
    if yolo_viz:
        for det in yolo_viz:
            bx, by, bw, bh = det["box"]
            x, y, w, h = int(round(bx * sx)), int(round(by * sy)), int(round(bw * sx)), int(round(bh * sy))
            kind = det.get("kind", "")
            dist_s = f"{det['Z']:.1f}m" if det.get("Z") is not None else ""
            sc_s = f"{int(round(det['score'] * 100))}%" if det.get("score") is not None else ""
            if kind == "veh":
                is_lead = False
                if lead_box is not None:
                    lx, ly, lw, lh = lead_box
                    ix = max(0, min(bx + bw, lx + lw) - max(bx, lx))
                    iy = max(0, min(by + bh, ly + lh) - max(by, ly))
                    if ix * iy > 0.25 * max(1.0, min(bw * bh, lw * lh)):
                        is_lead = True
                if is_lead and bsrc == "lead":
                    col, tag = (45, 55, 255), f"LEAD {dist_s} {sc_s}"
                elif is_lead or det.get("in_lane"):
                    col, tag = (0, 200, 255), f"{det.get('cls', 'CAR')} {dist_s} {sc_s}"
                else:
                    col, tag = (255, 215, 50), f"{det.get('cls', 'CAR')} {dist_s}"
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, col, thickness=2)
                _draw_pill_label(img, x1, y1, tag.strip(), col, scale=0.46)
            elif kind == "ped":
                is_yield = any(abs(bx - px) < 28 and abs(by - py) < 28 for (px, py, pw, ph) in active_ped_boxes)
                if is_yield:
                    col, tag = (40, 45, 255), f"PED YIELD {dist_s}"
                else:
                    col, tag = (240, 95, 255), f"PED {dist_s} {sc_s}"
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, col, thickness=2)
                _draw_pill_label(img, x1, y1, tag.strip(), col, scale=0.46)
            elif kind == "tl" and str(det.get("cls") or "").upper() != "PED_TL":
                cstr = str(det.get("color") or "off").lower()
                short_c = {"red": "RED", "yellow": "YEL", "green": "GRN", "off": "OFF"}.get(cstr, "OFF")
                tcol = {
                    "red": (45, 50, 255),
                    "yellow": (0, 215, 255),
                    "green": (70, 235, 85),
                }.get(cstr, (190, 196, 208))
                lbl = f"VEH TL {short_c} {dist_s}".strip()
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, tcol, thickness=2)
                _draw_pill_label(img, x1, y1, lbl, tcol, scale=0.45)
            elif kind == "ped_tl" or str(det.get("cls") or "").upper() == "PED_TL":
                cstr = str(det.get("color") or "off").lower()
                short_c = {"red": "RED", "yellow": "YEL", "green": "GRN", "off": "OFF"}.get(cstr, "OFF")
                pcol = {
                    "red": (110, 95, 255),
                    "green": (185, 230, 85),
                }.get(cstr, (235, 175, 95))
                lbl = f"PED TL {short_c} {dist_s}".strip()
                cv2.rectangle(img, (x, y), (x + max(1, w), y + max(1, h)), pcol, 1, cv2.LINE_AA)
                _draw_pill_label(img, x, y, lbl, pcol, scale=0.42)
    else:
        for det in dets_fallback or ():
            box = det.get("box") if isinstance(det, dict) else None
            if box and len(box) == 4:
                x, y, w, h = int(round(box[0] * sx)), int(round(box[1] * sy)), int(round(box[2] * sx)), int(round(box[3] * sy))
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, (0, 200, 255), 2)
                _draw_pill_label(img, x1, y1, "VEH", (0, 200, 255), scale=0.46)
        for det in pdets_fallback or ():
            box = det.get("box") if isinstance(det, dict) else None
            if box and len(box) == 4:
                x, y, w, h = int(round(box[0] * sx)), int(round(box[1] * sy)), int(round(box[2] * sx)), int(round(box[3] * sy))
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, (240, 95, 255), 2)
                _draw_pill_label(img, x1, y1, "PED", (240, 95, 255), scale=0.46)

    # 4. Bus stop front / right-curb detection badges (top-right below HUD bar)
    badge_y = 66
    if isinstance(stop_front_det, dict) and stop_front_det.get("dist_m") is not None:
        _draw_pill_label(
            img, W - 265, badge_y,
            f"BUS STOP FRONT {stop_front_det['dist_m']:.1f}m ({int(round(stop_front_det.get('conf', 0) * 100))}%)",
            (65, 225, 125), scale=0.47,
        )
        badge_y += 28
    if isinstance(stop_right_det, dict) and stop_right_det.get("dist_m") is not None:
        _draw_pill_label(
            img, W - 265, badge_y,
            f"BUS STOP RIGHT {stop_right_det['dist_m']:.1f}m ({int(round(stop_right_det.get('conf', 0) * 100))}%)",
            (50, 210, 255), scale=0.47,
        )

    # 5. Unified 3-camera corner PiP:
    #    - APPROACH & DWELL: single integrated wide-angle right camera (118° curb + door boarding)
    #    - RTOR HOLD_CROSS_VEH: left-side camera showing approaching cross-traffic vehicle(s)
    rtor_st = (tl_info or {}).get("rtor_state") if isinstance(tl_info, dict) else None
    if pip_bgr is not None and pip_bgr.size > 0:
        pw, ph = 256, 144
        if pip_kind in ("door", "right_wide_dwell"):
            pip_ov = draw_right_wide_overlay(
                pip_bgr, stop_right_det=stop_right_det, pax_boxes=pip_boxes, stop_state=stop_state
            )
            bcol = (65, 230, 120) if not pip_boxes else (30, 185, 255)
        elif pip_kind in ("curb", "right_wide_approach"):
            pip_ov = draw_right_wide_overlay(
                pip_bgr, stop_right_det=stop_right_det, pax_boxes=pip_boxes, stop_state=stop_state
            )
            bcol = (65, 230, 120) if (isinstance(stop_right_det, dict) and stop_right_det.get("dist_m") is not None) else (50, 210, 255)
        elif pip_kind == "left":
            pip_ov = draw_side_camera_overlay(
                pip_bgr, boxes=pip_boxes, kind="left", stop_state=stop_state, rtor_state=rtor_st
            )
            bcol = (45, 55, 255) if (rtor_st == "HOLD_CROSS_VEH" or pip_boxes) else (245, 190, 65)
        else:
            pip_ov = pip_bgr.copy()
            bcol = (50, 210, 255)
        pip_sm = cv2.resize(pip_ov, (pw, ph), interpolation=cv2.INTER_AREA)
        x0, y0 = W - pw - 12, H - ph - 12
        img[y0:y0 + ph, x0:x0 + pw] = pip_sm
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), bcol, 2, cv2.LINE_AA)
        if pip_label:
            hdr_p = img[y0:y0 + 22, x0:x0 + pw]
            cv2.addWeighted(np.full_like(hdr_p, (14, 18, 26)), 0.80, hdr_p, 0.20, 0.0, hdr_p)
            cv2.putText(img, pip_label, (x0 + 7, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 248, 255), 1, cv2.LINE_AA)

    # 6. Top translucent FSD v15 HUD bar (never overlaps bottom road or TL boxes; dynamic right-to-left layout)
    hdr = img[0:34, 0:W]
    cv2.addWeighted(np.full_like(hdr, (12, 17, 26)), 0.84, hdr, 0.16, 0.0, hdr)
    cv2.line(img, (0, 34), (W, 34), (45, 72, 115), 1, cv2.LINE_AA)
    lh_s = f" e={lh_e:+.2f}m" if lh_e is not None else ""
    hud = f"FRONT | {v * 3.6:4.1f} km/h | cmd={wp_cmd} | st={steer_rad:+.2f} | brk={bsrc or '-'}{lh_s} | {stop_state}"
    cv2.putText(img, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 246, 255), 1, cv2.LINE_AA)

    # Right-to-left non-overlapping status badges: [3-CAM] [SEG] [RTOR] [PED TL] [VEH TL ●]
    rx = W - 12
    if isinstance(tl_info, dict) and tl_info.get("col") and int(tl_info.get("lost", 99)) < 10:
        cstr = str(tl_info["col"]).lower()
        tcol = {"red": (45, 50, 255), "yellow": (0, 215, 255), "green": (70, 235, 85)}.get(cstr, (200, 200, 200))
        short_c = {"red": "RED", "yellow": "YEL", "green": "GRN"}.get(cstr, cstr.upper())
        veh_txt = f"VEH {short_c}"
        cv2.circle(img, (rx - 8, 17), 7, tcol, -1, cv2.LINE_AA)
    else:
        tcol = (150, 160, 175)
        veh_txt = "VEH --"
        cv2.circle(img, (rx - 8, 17), 6, (70, 80, 95), -1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(veh_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    rx = rx - 20 - tw
    cv2.putText(img, veh_txt, (rx, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, tcol, 1, cv2.LINE_AA)
    rx -= 12

    ped_col = (tl_info or {}).get("ped_col") if isinstance(tl_info, dict) else None
    if ped_col:
        p_short = {"red": "R", "green": "G", "yellow": "Y"}.get(str(ped_col).lower(), "-")
        p_c = {"red": (110, 95, 255), "green": (185, 230, 85)}.get(str(ped_col).lower(), (200, 180, 120))
        p_txt = f"PED:{p_short}"
        (tw, _), _ = cv2.getTextSize(p_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        rx -= tw
        cv2.putText(img, p_txt, (rx, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, p_c, 1, cv2.LINE_AA)
        rx -= 12

    if rtor_st:
        rt_map = {
            "PAUSE_PED_RED": ("RTOR 1.5s", (0, 215, 255)),
            "PAUSE_3S": ("RTOR 3s", (0, 215, 255)),
            "GO_AFTER_PAUSE": ("RTOR GO", (70, 235, 165)),
            "GO_AFTER_3S": ("RTOR GO", (70, 235, 165)),
            "GO_PED_RED": ("RTOR GO", (70, 235, 165)),
            "HOLD_PED": ("RTOR PED", (45, 55, 255)),
            "HOLD_CROSS_VEH": ("RTOR XVEH", (45, 55, 255)),
        }
        rt_short, rt_c = rt_map.get(rtor_st, ("RTOR", (0, 215, 255)))
        (tw, _), _ = cv2.getTextSize(rt_short, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        rx -= tw
        cv2.putText(img, rt_short, (rx, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, rt_c, 1, cv2.LINE_AA)
        rx -= 12

    aux_col = (70, 220, 120) if aux_seg_on else (120, 130, 145)
    aux_txt = "SEG ON" if aux_seg_on else "SEG OFF"
    (tw, _), _ = cv2.getTextSize(aux_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    rx -= tw
    cv2.putText(img, aux_txt, (rx, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, aux_col, 1, cv2.LINE_AA)
    rx -= 10

    cam_txt = "3-CAM"
    (tw, th), _ = cv2.getTextSize(cam_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.41, 1)
    bx2, bx1 = rx, rx - tw - 10
    if bx1 > 460:
        cv2.rectangle(img, (bx1, 7), (bx2, 26), (32, 62, 108), -1, cv2.LINE_AA)
        cv2.rectangle(img, (bx1, 7), (bx2, 26), (245, 195, 70), 1, cv2.LINE_AA)
        cv2.putText(img, cam_txt, (bx1 + 5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 235, 140), 1, cv2.LINE_AA)

    return img


class TriPanelRecorder:
    """Attaches a 3rd-person chase camera and composites 1920x1080 H.264 MP4 asynchronously with exact 1:1 sync metadata."""

    CHASE_W, CHASE_H = 960, 540
    TOP_H, MID_H, BOT_H = 476, 64, 540   # 476 + 64 + 540 = 1080

    def __init__(
        self,
        world,
        carla,
        ego,
        out_mp4,
        dash_jpg_path=None,
        real_signals=True,
        fps=10,
        sim_dt=0.05,
        weather=None,
        env_label=None,
        sync_json_path=None,
        crf=25,
    ):
        self.out_mp4 = os.path.abspath(out_mp4)
        os.makedirs(os.path.dirname(self.out_mp4), exist_ok=True)
        self.dash_jpg_path = dash_jpg_path
        self.real_signals = bool(real_signals)
        self.fps = max(1, int(fps))
        self.sim_dt = float(sim_dt)
        self.stride = max(1, int(round((1.0 / self.sim_dt) / float(self.fps))))
        self.weather = str(weather or "ClearNoon")
        self.env_label = str(env_label or os.path.splitext(os.path.basename(self.out_mp4))[0])
        self.sync_json_path = os.path.abspath(
            sync_json_path or (os.path.splitext(self.out_mp4)[0] + "_video_sync.json")
        )
        self._dash_mtime = 0.0
        self._dash_bgr = self._make_dash_placeholder()
        self._chase_q = queue.Queue()
        self._chase_last = np.zeros((self.CHASE_H, self.CHASE_W, 3), dtype=np.uint8)
        self._chase_actor = None
        self._tick = 0
        self._frame_idx = 0
        self._scen_cache = None
        self._sync_frames = []
        self._encoder_name = "mp4v"

        # Cached Korean fonts
        self._f_hdr = _load_font(16, bold=True)
        self._f_sub = _load_font(14, bold=True)
        self._f_sm = _load_font(12, bold=False)
        self._f_badge = _load_font(12, bold=True)
        self._f_badge_sm = _load_font(11, bold=False)

        # Spawn 3rd-person chase camera attached to ego (strictly visualization only)
        if world is not None and carla is not None and ego is not None:
            bpl = world.get_blueprint_library()
            bp = bpl.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(self.CHASE_W))
            bp.set_attribute("image_size_y", str(self.CHASE_H))
            bp.set_attribute("fov", "86")
            bp.set_attribute("sensor_tick", "0.05")
            tf = carla.Transform(
                carla.Location(x=-9.8, y=0.0, z=5.3),
                carla.Rotation(pitch=-19.0, yaw=0.0),
            )
            self._chase_actor = world.spawn_actor(bp, tf, attach_to=ego)
            self._chase_actor.listen(self._chase_q.put)

        # Launch async render + H.264 encoder thread (prefer ffmpeg libx264; fallback cv2 mp4v)
        self._enc_q = queue.Queue(maxsize=120)
        self._ffmpeg = _find_ffmpeg()
        self._proc = None
        self._cv_writer = None
        if self._ffmpeg:
            cmd = [
                self._ffmpeg, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(self.fps),
                "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", str(int(crf)),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2",
                self.out_mp4,
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._encoder_name = "libx264"
        else:
            self._cv_writer = cv2.VideoWriter(self.out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(self.fps), (1920, 1080))
        self._frames_written = 0
        self._th = threading.Thread(target=self._writer_loop, daemon=True)
        self._th.start()
        print(
            f"  tri_panel_recorder active -> {self.out_mp4} "
            f"(1920x1080@{self.fps}fps stride={self.stride} encoder={self._encoder_name} weather={self.weather})",
            flush=True,
        )

    @staticmethod
    def _make_dash_placeholder():
        img = np.full((1080, 960, 3), (246, 248, 251), dtype=np.uint8)
        cv2.putText(img, "Connecting ROAD Dashboard (:8765)...", (180, 540),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 100, 115), 2, cv2.LINE_AA)
        return img

    def _poll_chase(self):
        im = None
        while not self._chase_q.empty():
            im = self._chase_q.get_nowait()
        if im is not None:
            self._chase_last = np.frombuffer(im.raw_data, dtype=np.uint8).reshape(im.height, im.width, 4)[:, :, :3].copy()
        return self._chase_last

    def _poll_dash(self):
        if not self.dash_jpg_path:
            return self._dash_bgr
        try:
            mt = os.path.getmtime(self.dash_jpg_path)
            if mt > self._dash_mtime:
                with open(self.dash_jpg_path, "rb") as fh:
                    buf = fh.read()
                arr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR) if buf else None
                if arr is not None and arr.size > 0:
                    if arr.shape[0] != 1080 or arr.shape[1] != 960:
                        arr = cv2.resize(arr, (960, 1080), interpolation=cv2.INTER_AREA)
                    self._dash_bgr = arr
                    self._dash_mtime = mt
        except Exception:
            pass
        return self._dash_bgr

    def _render_top_and_mid(self, job):
        chase_bgr = job["chase_bgr"]
        vt = job["vt"]
        t = job["t"]
        v = job["v"]
        s_m = job["s_m"]
        route_len = job["route_len"]
        wp_cmd = job["wp_cmd"]
        stop_state = job["stop_state"]
        bsrc = job["bsrc"]
        tl = job["tl_info"] or {}
        stops_done = job["stops_done"]
        stops_total = job["stops_total"]
        scen_summary = job["scen_summary"]
        aux_seg_on = job["aux_seg_on"]

        # Crop chase (960x540) from y=0..TOP_H so road horizon, traffic lights, and vehicles ahead stay fully visible
        if chase_bgr.shape[0] >= self.TOP_H and chase_bgr.shape[1] >= 960:
            top_bgr = chase_bgr[:self.TOP_H, :960].copy()
        else:
            top_bgr = cv2.resize(chase_bgr, (960, self.TOP_H), interpolation=cv2.INTER_AREA)

        top_rgb = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2RGB)
        pil_top = Image.fromarray(top_rgb).convert("RGBA")
        ov = Image.new("RGBA", pil_top.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        # Full-width top dark glass HUD bar (crisp Video mm:ss | Sim t | Dist s | Weather | Speed)
        dr.rectangle([0, 0, 960, 38], fill=(10, 15, 24, 215))
        dr.line([(0, 38), (960, 38)], fill=(55, 115, 215, 190), width=1)

        w_kr = WEATHER_KR.get(self.weather, self.weather)
        sig_txt = "실신호 ON" if self.real_signals else "그린웨이브"
        left_lbl = f"CARLA 주행 · {w_kr} ({self.weather}) · {sig_txt}"
        dr.text((12, 9), left_lbl, font=self._f_sub, fill=(242, 247, 255, 255))

        right_lbl = f"VID {_fmt_mmss(vt)}  |  SIM t={t:5.1f}s  |  s={s_m:6.1f}m  |  {v * 3.6:4.1f} km/h"
        rw = dr.textlength(right_lbl, font=self._f_sub)
        dr.text((max(440, 948 - rw), 9), right_lbl, font=self._f_sub, fill=(147, 215, 255, 255))

        # Active braking / RTOR / boarding pill at bottom-right of chase view
        rtor_st = tl.get("rtor_state") if isinstance(tl, dict) else None
        if rtor_st == "PAUSE_PED_RED":
            ps_ = float(tl.get("rtor_pause_s") or 0.0)
            dr.rounded_rectangle([622, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=(215, 138, 18, 228))
            dr.text((636, self.TOP_H - 36), f"우회전 일시정지 ({ps_:.1f}/1.5s) · 보행적색", font=self._f_sub, fill=(255, 255, 255, 255))
        elif rtor_st == "PAUSE_3S":
            ps_ = float(tl.get("rtor_pause_s") or 0.0)
            dr.rounded_rectangle([654, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=(215, 138, 18, 228))
            dr.text((668, self.TOP_H - 36), f"우회전 일시정지 ({ps_:.1f}/3.0s) · 보행 확인", font=self._f_sub, fill=(255, 255, 255, 255))
        elif rtor_st in ("GO_AFTER_PAUSE", "GO_AFTER_3S", "GO_PED_RED"):
            dr.rounded_rectangle([646, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=(22, 155, 108, 228))
            dr.text((660, self.TOP_H - 36), "일시정지 후 적신호 우회전 (RTOR 준수)", font=self._f_sub, fill=(255, 255, 255, 255))
        elif rtor_st == "HOLD_PED":
            dr.rounded_rectangle([674, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=(210, 42, 48, 228))
            dr.text((688, self.TOP_H - 36), "우회전 보행자 횡단 대기 중", font=self._f_sub, fill=(255, 255, 255, 255))
        elif rtor_st == "HOLD_CROSS_VEH":
            dr.rounded_rectangle([634, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=(210, 42, 48, 228))
            dr.text((648, self.TOP_H - 36), "우회전 좌측 교차차량 확인 대기", font=self._f_sub, fill=(255, 255, 255, 255))
        elif bsrc == "tl" and tl.get("col"):
            col_s = str(tl["col"]).upper()
            pill_bg = (210, 42, 48, 228) if col_s == "RED" else (215, 148, 12, 228)
            d_txt = f" {tl['d']:.1f}m" if tl.get("d") is not None else ""
            dr.rounded_rectangle([668, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=pill_bg)
            dr.text((682, self.TOP_H - 36), f"차량신호 감지: {col_s}{d_txt} 정지 제어", font=self._f_sub, fill=(255, 255, 255, 255))
        elif bsrc in ("ped", "lead"):
            lbl_h = "보행자 감지 · 긴급 제동" if bsrc == "ped" else "선행 차량 감지 · 감속 제어"
            dr.rounded_rectangle([700, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=(205, 48, 56, 228))
            dr.text((714, self.TOP_H - 36), lbl_h, font=self._f_sub, fill=(255, 255, 255, 255))
        elif stop_state == "DWELL":
            dr.rounded_rectangle([684, self.TOP_H - 42, 948, self.TOP_H - 10], radius=8, fill=(16, 145, 95, 228))
            dr.text((698, self.TOP_H - 36), "정류장 정차 중 · 승객 탑승 확인", font=self._f_sub, fill=(255, 255, 255, 255))

        pil_top = Image.alpha_composite(pil_top, ov).convert("RGB")
        top_out = cv2.cvtColor(np.asarray(pil_top), cv2.COLOR_RGB2BGR)

        # Render Middle Telemetry + S1~S9 Scenario Strip (960 x 64)
        mid_pil = Image.new("RGB", (960, self.MID_H), (15, 23, 38))
        md = ImageDraw.Draw(mid_pil)
        md.line([(0, 0), (960, 0)], fill=(45, 65, 95), width=1)
        md.line([(0, self.MID_H - 1), (960, self.MID_H - 1)], fill=(45, 65, 95), width=1)

        md.text((12, 5), "3-CAM 비전 (전방·좌측·우측광각 118°) · YOLO / VEH·PED TL / aux_seg", font=self._f_sub, fill=(235, 243, 255))

        b_info = (scen_summary or {}).get("boarding") or {}
        b_done, b_tot = int(b_info.get("boarded", 0)), int(b_info.get("spawned", 14))
        cmd_s = CMD_KR.get(wp_cmd, "직진(S)")
        brk_s = BRK_KR.get(bsrc, "-") if bsrc else "-"
        seg_s = "SEG:ON" if aux_seg_on else "SEG:OFF"
        telem = f"{int(round(s_m))}/{int(round(route_len))}m | {cmd_s} | 정류장 {stops_done}/{stops_total} · 탑승 {b_done}/{b_tot}명 | 제동:{brk_s} | {seg_s}"
        tw = md.textlength(telem, font=self._f_sm)
        md.text((max(430, 948 - tw), 6), telem, font=self._f_sm, fill=(147, 197, 253))

        scens = (scen_summary or {}).get("scenarios") or {}
        x0 = 10
        pill_w = 102
        gap = 3
        for code, short_kr in SCEN_ORDER:
            st = (scens.get(code) or {}).get("status", "NOT_REACHED")
            if st == "PASS":
                bg, border, c_code, c_st = (14, 88, 56), (34, 197, 94), (255, 255, 255), (134, 239, 172)
                st_lbl = "PASS"
            elif st == "FAIL":
                bg, border, c_code, c_st = (127, 29, 29), (248, 113, 113), (255, 255, 255), (254, 202, 202)
                st_lbl = "FAIL"
            else:
                bg, border, c_code, c_st = (26, 37, 58), (62, 80, 112), (226, 232, 240), (148, 163, 184)
                st_lbl = "대기"
            md.rounded_rectangle([x0, 30, x0 + pill_w, 58], radius=6, fill=bg, outline=border, width=1)
            md.text((x0 + 6, 36), code, font=self._f_badge, fill=c_code)
            md.text((x0 + 27, 36), st_lbl, font=self._f_badge, fill=c_st)
            md.text((x0 + 64, 37), short_kr, font=self._f_badge_sm, fill=(203, 213, 225))
            x0 += pill_w + gap

        mid_out = cv2.cvtColor(np.asarray(mid_pil), cv2.COLOR_RGB2BGR)
        return top_out, mid_out

    def _compose_frame(self, job):
        top_bgr, mid_bgr = self._render_top_and_mid(job)
        if job["front_bgr"] is not None:
            bot_bgr = render_front_panel_960x540(
                job["front_bgr"],
                aux_seg=job["aux_seg"],
                aux_crop_top=job["aux_crop_top"],
                wp_mu=job["wp_mu"],
                yolo_viz=job["yolo_viz"],
                dets_fallback=job["dets_fallback"],
                pdets_fallback=job["pdets_fallback"],
                active_ped_boxes=job["active_ped_boxes"],
                lead_box=job["lead_box"],
                tl_info=job["tl_info"],
                stop_front_det=job["stop_front_det"],
                stop_right_det=job["stop_right_det"],
                bsrc=job["bsrc"],
                v=job["v"],
                steer_rad=job["steer_rad"],
                wp_cmd=job["wp_cmd"],
                stop_state=job["stop_state"],
                lh_e=job["lh_e"],
                aux_seg_on=job["aux_seg_on"],
                pip_bgr=job["pip_bgr"],
                pip_label=job["pip_label"],
                pip_boxes=job["pip_boxes"],
                pip_kind=job["pip_kind"],
            )
        else:
            bot_bgr = cv2.resize(job["quad_grid_bgr"], (960, self.BOT_H), interpolation=cv2.INTER_AREA)

        dash_bgr = self._poll_dash()
        left_col = np.vstack([top_bgr, mid_bgr, bot_bgr])   # 1080 x 960
        frame = np.hstack([left_col, dash_bgr])             # 1080 x 1920
        frame[:, 959:961] = (28, 36, 52)
        return frame

    def _writer_loop(self):
        while True:
            job = self._enc_q.get()
            if job is None:
                break
            try:
                frame = self._compose_frame(job)
                if self._proc is not None and self._proc.stdin is not None:
                    self._proc.stdin.write(frame.tobytes())
                elif self._cv_writer is not None:
                    self._cv_writer.write(frame)
                self._frames_written += 1
            except Exception as e:
                print(f"  tri_panel_recorder writer error: {type(e).__name__}: {e}", flush=True)
                break

    def step(
        self,
        quad_grid_bgr,
        t=0.0,
        v=0.0,
        s_m=0.0,
        route_len=1868.0,
        wp_cmd="S",
        stop_state="DRIVE",
        dbg=None,
        stops_done=0,
        stops_total=9,
        r9_scen=None,
        front_bgr=None,
        aux_seg=None,
        aux_crop_top=0.45,
        steer_rad=0.0,
        dbg_r25=None,
        gt_tl=None,
        qcam=None,
    ):
        # Always drain chase camera queue every CARLA tick so it stays fresh
        chase_bgr = self._poll_chase()
        take = (self._tick % self.stride == 0)
        self._tick += 1
        if not take:
            return

        dbg = dbg or {}
        dbg_r25 = dbg_r25 or {}
        if r9_scen is not None and (self._scen_cache is None or self._frame_idx % 3 == 0):
            try:
                self._scen_cache = r9_scen.summary()
            except Exception:
                pass

        f_idx = self._frame_idx
        vt = round(f_idx / float(self.fps), 3)
        self._frame_idx += 1

        # Extract compact perception stats for video_sync.json (matches score-auditor schema)
        yolo_viz = [dict(d) for d in (dbg.get("yolo_viz") or [])]
        veh_zs = [float(d["Z"]) for d in yolo_viz if d.get("kind") == "veh" and d.get("Z") is not None]
        ped_zs = [float(d["Z"]) for d in yolo_viz if d.get("kind") == "ped" and d.get("Z") is not None]
        tl_zs = [float(d["Z"]) for d in yolo_viz if d.get("kind") == "tl" and d.get("Z") is not None]

        tl_raw = dbg.get("tl")
        tl_copy = dict(tl_raw) if isinstance(tl_raw, dict) else None
        tl_det = None
        if tl_copy and tl_copy.get("col") and int(tl_copy.get("lost", 99)) < 10:
            tl_det = [str(tl_copy["col"]).lower(), None if tl_copy.get("d") is None else round(float(tl_copy["d"]), 2)]

        sfd = dbg.get("stop_front_det")
        sfd_copy = dict(sfd) if isinstance(sfd, dict) else None
        bs_f = (
            [round(float(sfd_copy["dist_m"]), 2), round(float(sfd_copy.get("conf", 0.0)), 3)]
            if (sfd_copy and sfd_copy.get("dist_m") is not None) else None
        )
        srd = dbg.get("stop_right_det")
        srd_copy = dict(srd) if isinstance(srd, dict) else None
        bs_r = (
            [round(float(srd_copy["dist_m"]), 2), round(float(srd_copy.get("conf", 0.0)), 3)]
            if (srd_copy and srd_copy.get("dist_m") is not None) else None
        )

        aux_arr = [
            int(dbg_r25.get("aux_seg_on", dbg.get("aux_seg_on", 0)) or 0),
            None if dbg_r25.get("aux_lane_conf") is None else round(float(dbg_r25["aux_lane_conf"]), 3),
            dbg_r25.get("wp_yel_src"),
            None if dbg_r25.get("wp_y8") is None else round(float(dbg_r25["wp_y8"]), 3),
            None if dbg_r25.get("wp_b_eff") is None else round(float(dbg_r25["wp_b_eff"]), 3),
            None if dbg_r25.get("adapt_risk") is None else round(float(dbg_r25["adapt_risk"]), 3),
        ]
        sc_act = sorted(getattr(r9_scen, "_active", {}).keys()) if r9_scen is not None else []
        bsrc = dbg.get("brake_src") or (dbg.get("v_src") if dbg.get("v_src") == "tl" else None)

        self._sync_frames.append({
            "f": f_idx,
            "vt": vt,
            "t": round(float(t), 2),
            "s": round(float(s_m), 2),
            "v": round(float(v), 2),
            "st": str(stop_state or "DRIVE"),
            "brk": dbg.get("brake_src"),
            "v_src": dbg.get("v_src"),
            "veh_n": len(veh_zs),
            "veh_z": round(min(veh_zs), 1) if veh_zs else None,
            "ped_n": len(ped_zs),
            "ped_z": round(min(ped_zs), 1) if ped_zs else None,
            "tl_n": len(tl_zs),
            "tl_z": round(min(tl_zs), 1) if tl_zs else None,
            "tl_det": tl_det,
            "bs_f": bs_f,
            "bs_r": bs_r,
            "aux": aux_arr,
            "gt_tl": list(gt_tl) if gt_tl is not None else None,
            "sc_act": sc_act,
        })

        # Prepare lightweight copy for background renderer
        active_ped_boxes = tuple(
            tuple(int(round(c)) for c in tr.box)
            for tr, hit, _, _ in (dbg.get("ped_info") or ())
            if hit and getattr(tr, "box", None) is not None
        )
        lead = dbg.get("lead")
        lead_box = tuple(float(c) for c in lead.box) if (lead is not None and getattr(lead, "box", None)) else None

        wp_mu_raw = dbg.get("wp_mu")
        wp_mu_copy = None if wp_mu_raw is None else np.array(wp_mu_raw, dtype=np.float32, copy=True)
        aux_copy = None if aux_seg is None else np.array(aux_seg, dtype=np.float32, copy=True)

        pip_bgr = None
        pip_label = None
        pip_boxes = ()
        pip_kind = "curb"
        if qcam is not None:
            side_info = dbg.get("side_vision") or {}
            rtor_st_now = tl_copy.get("rtor_state") if isinstance(tl_copy, dict) else None
            r_wide = qcam._last.get("right")
            if r_wide is None:
                r_wide = qcam._last.get("door")
            if stop_state == "DWELL":
                if r_wide is not None:
                    pip_bgr = r_wide.copy()
                    pip_boxes = tuple(dict(b) for b in (side_info.get("pax_boxes") or ()))
                    pip_label = (
                        f"RIGHT WIDE 118deg | DWELL ({len(pip_boxes)} PAX)"
                        if pip_boxes else "RIGHT WIDE 118deg | DWELL CLEAR"
                    )
                    pip_kind = "door"
            elif stop_state == "APPROACH" or bs_r is not None:
                if r_wide is not None:
                    pip_bgr = r_wide.copy()
                    pip_label = (
                        f"RIGHT WIDE 118deg | STOP {bs_r[0]:.1f}m"
                        if bs_r is not None else "RIGHT WIDE 118deg | APPROACH"
                    )
                    pip_kind = "curb"
            elif rtor_st_now == "HOLD_CROSS_VEH" or (
                rtor_st_now == "PAUSE_PED_RED" and float((tl_copy or {}).get("rtor_pause_s") or 0.0) >= 0.9
            ) or (
                rtor_st_now == "PAUSE_3S" and float((tl_copy or {}).get("rtor_pause_s") or 0.0) >= 2.4
            ):
                l_side = qcam._last.get("left")
                if l_side is not None:
                    pip_bgr = l_side.copy()
                    x_boxes = (
                        dbg.get("rtor_cross_boxes")
                        or (tl_copy.get("cross_veh_boxes") if isinstance(tl_copy, dict) else None)
                        or side_info.get("left_boxes")
                        or ()
                    )
                    pip_boxes = tuple(dict(b) for b in x_boxes)
                    pip_label = (
                        f"LEFT CAM | RTOR CROSS ({len(pip_boxes)})"
                        if (rtor_st_now == "HOLD_CROSS_VEH" or pip_boxes)
                        else "LEFT CAM | RTOR SCAN"
                    )
                    pip_kind = "left"

        job = {
            "chase_bgr": chase_bgr.copy(),
            "front_bgr": None if front_bgr is None else front_bgr.copy(),
            "quad_grid_bgr": None if front_bgr is not None else (None if quad_grid_bgr is None else quad_grid_bgr.copy()),
            "aux_seg": aux_copy,
            "aux_crop_top": float(aux_crop_top),
            "wp_mu": wp_mu_copy,
            "yolo_viz": yolo_viz,
            "dets_fallback": None if yolo_viz else [dict(d) for d in (dbg.get("dets") or ()) if isinstance(d, dict)],
            "pdets_fallback": None if yolo_viz else [dict(d) for d in (dbg.get("pdets") or ()) if isinstance(d, dict)],
            "active_ped_boxes": active_ped_boxes,
            "lead_box": lead_box,
            "tl_info": tl_copy,
            "stop_front_det": sfd_copy,
            "stop_right_det": srd_copy,
            "bsrc": bsrc,
            "vt": vt,
            "t": float(t),
            "v": float(v),
            "s_m": float(s_m),
            "route_len": float(route_len),
            "steer_rad": float(steer_rad),
            "wp_cmd": str(wp_cmd or "S"),
            "stop_state": str(stop_state or "DRIVE"),
            "stops_done": int(stops_done),
            "stops_total": int(stops_total),
            "scen_summary": self._scen_cache,
            "lh_e": dbg_r25.get("lh_e"),
            "aux_seg_on": aux_arr[0],
            "pip_bgr": pip_bgr,
            "pip_label": pip_label,
            "pip_boxes": pip_boxes,
            "pip_kind": pip_kind,
        }
        # Blocking put guarantees ZERO dropped frames -> exact 1:1 sync between MP4 and video_sync.json
        self._enc_q.put(job, timeout=30.0)

    def close(self, run_json_path=None, frames_csv_path=None):
        if self._chase_actor is not None:
            try:
                self._chase_actor.stop()
                self._chase_actor.destroy()
            except Exception:
                pass
            self._chase_actor = None
        try:
            self._enc_q.put(None, timeout=10.0)
        except Exception:
            pass
        self._th.join(timeout=60.0)
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._cv_writer is not None:
            try:
                self._cv_writer.release()
            except Exception:
                pass
            self._cv_writer = None

        # Write exact 1:1 video_sync.json
        try:
            os.makedirs(os.path.dirname(self.sync_json_path), exist_ok=True)
            payload = {
                "env": self.env_label,
                "env_label": WEATHER_KR.get(self.weather, self.weather),
                "weather": self.weather,
                "mp4_path": self.out_mp4,
                "run_json_path": run_json_path,
                "frames_csv_path": frames_csv_path,
                "encoder": self._encoder_name,
                "camera_arch": "3cam_wide_right_118",
                "resolution": "1920x1080",
                "video_fps": self.fps,
                "sim_dt": self.sim_dt,
                "stride": self.stride,
                "total_frames": int(self._frames_written),
                "duration_s": round(self._frames_written / float(self.fps), 3),
                "frames": self._sync_frames[: self._frames_written],
            }
            with open(self.sync_json_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
            print(f"  tri_panel_recorder saved sync -> {self.sync_json_path} ({self._frames_written} frames)", flush=True)
        except Exception as e:
            print(f"  tri_panel_recorder sync write error: {type(e).__name__}: {e}", flush=True)

        print(f"  tri_panel_recorder saved {self._frames_written} frames -> {self.out_mp4}", flush=True)
