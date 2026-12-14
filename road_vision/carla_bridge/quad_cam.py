"""3-Camera FSD-Grade Vision Viewer (Front HUD | Left Side | Unified Right Wide 118° Curb+Door).
Serves a live MJPEG HTTP stream (http://127.0.0.1:8766) compatible with opencv-python-headless.
Features:
  - Crisp long-range YOLO bounding boxes with class, confidence, distance (m), and VEH/PED traffic-light state
  - Tesla FSD-style curved perspective trajectory ribbon + directional chevrons projected onto the road
  - Unified wide-angle right camera (x=1.45, yaw=+62°, pitch=-15°, fov=118°, 480x270) covering BOTH
    approaching native bus shelters (BusStopRightONNX) AND door passenger boarding (side_vision) in 1 sensor
  - Left side camera for dwell passing-vehicle veto and RTOR left cross-traffic safety check (HOLD_CROSS_VEH)
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import os
import queue
import threading
import time
import cv2
import numpy as np
from road_vision import config as C
from road_vision.perception.distance import ground_to_pixel


# Canonical 3-camera unified wide-angle right mount (shared single source of truth with collect_native_kinematic.py)
RIGHT_WIDE_W, RIGHT_WIDE_H = 480, 270
RIGHT_WIDE_MOUNT = dict(
    x=1.45,
    z=2.3,
    yaw=62.0,
    pitch=-15.0,
    fov=118,
    w=RIGHT_WIDE_W,
    h=RIGHT_WIDE_H,
)


def compute_lat_y(half_y):
    """Lateral side-camera offset strictly outside ego bus body/mirrors to eliminate clipping."""
    return max(1.65, float(half_y) + 0.45)


def right_wide_mount(half_y):
    """Return unified wide-angle right camera mount dict (curb bus-stop + door boarding in 1 sensor)."""
    lat_y = compute_lat_y(half_y)
    return dict(
        x=RIGHT_WIDE_MOUNT["x"],
        y=lat_y,
        z=RIGHT_WIDE_MOUNT["z"],
        yaw=RIGHT_WIDE_MOUNT["yaw"],
        pitch=RIGHT_WIDE_MOUNT["pitch"],
        fov=RIGHT_WIDE_MOUNT["fov"],
        w=RIGHT_WIDE_MOUNT["w"],
        h=RIGHT_WIDE_MOUNT["h"],
    )


class _MjpegServer:
    def __init__(self, port=8766):
        self._lock = threading.Lock()
        self._jpg = None
        self._stop = False
        srv_self = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    html = (
                        "<!doctype html><html><head><meta charset='utf-8'><title>ROAD FSD 3-Camera Vision</title></head>"
                        "<body style='margin:0;background:#0c1118;color:#eee;font-family:sans-serif;text-align:center;'>"
                        "<div style='padding:8px;font-size:14px;'>ROAD FSD 3-Camera Vision (Front HUD / Left Side / Right Wide 118&deg; Curb+Door)</div>"
                        "<img src='/stream.mjpg' style='max-width:100%;height:auto;border:1px solid #2b3445;' />"
                        "</body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    while not srv_self._stop:
                        with srv_self._lock:
                            jpg = srv_self._jpg
                        if jpg is not None:
                            try:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                                self.wfile.flush()
                            except Exception:
                                break
                        time.sleep(0.05)
                else:
                    self.send_response(404)
                    self.end_headers()

        try:
            self.httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
        except OSError:
            self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self._th = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._th.start()

    def update(self, jpg_bytes):
        with self._lock:
            self._jpg = jpg_bytes

    def close(self):
        self._stop = True
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass


def _draw_corner_box(img, x, y, w, h, color, thickness=2, corner_frac=0.22):
    """Draw a sleek FSD-style bounding box with subtle frame + crisp corner brackets."""
    H, W = img.shape[:2]
    x1 = max(0, min(W - 1, int(x)))
    y1 = max(0, min(H - 1, int(y)))
    x2 = max(x1 + 2, min(W - 1, int(x + w)))
    y2 = max(y1 + 2, min(H - 1, int(y + h)))
    # Subtle full rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    # Crisp thicker corner brackets
    cl = max(4, min(14, int(min(x2 - x1, y2 - y1) * corner_frac)))
    t = max(2, thickness)
    cv2.line(img, (x1, y1), (x1 + cl, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, t, cv2.LINE_AA)
    return x1, y1, x2, y2


def _draw_pill_label(img, x, y, text, bg_color, fg_color=(255, 255, 255), scale=0.38):
    """Draw a crisp high-contrast pill label above (x, y) without clipping off-screen."""
    H, W = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad_x, pad_y = 4, 3
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    px = max(2, min(W - bw - 2, int(x)))
    py = int(y) - bh - 2
    if py < 34:
        py = min(H - bh - 2, int(y) + 2)
    # Translucent dark backing with colored left accent bar
    roi = img[py:py + bh, px:px + bw]
    if roi.size > 0:
        back = np.full_like(roi, (14, 18, 26))
        cv2.addWeighted(back, 0.78, roi, 0.22, 0.0, roi)
        cv2.rectangle(img, (px, py), (px + 2, py + bh), bg_color, -1)
        cv2.rectangle(img, (px, py), (px + bw, py + bh), bg_color, 1, cv2.LINE_AA)
        cv2.putText(img, text, (px + pad_x + 1, py + bh - pad_y - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, fg_color, 1, cv2.LINE_AA)


def _draw_fsd_path(img, steer_rad=0.0, wp_mu=None, bsrc=None, stop_state="DRIVE", v=0.0):
    """Draw a Tesla FSD-style translucent curved path ribbon + perspective chevrons projected onto the road plane."""
    H, W = img.shape[:2]
    sx = W / float(C.IMG_W)
    sy = H / float(C.IMG_H)

    # Build smooth 3D ground-plane centerline (X forward, Y left in metres)
    xs = np.linspace(5.7, 22.0, 26)
    kap = math.tan(float(np.clip(steer_rad, -0.45, 0.45))) / max(float(C.WHEELBASE), 1.0)
    ys_arc = 0.5 * kap * (xs ** 2)

    ys = ys_arc
    if wp_mu is not None:
        try:
            mu = np.asarray(wp_mu, float)
            m_ok = np.isfinite(mu).all(axis=1) & (mu[:, 0] > 1.0) & (mu[:, 0] < 35.0)
            if m_ok.sum() >= 3 and float(mu[m_ok, 0].max()) >= 5.5:
                px = np.concatenate([[0.0], mu[m_ok, 0]])
                py = np.concatenate([[0.0], mu[m_ok, 1]])
                c = np.polyfit(px, py, 2)
                if np.isfinite(c).all() and abs(c[0]) < 0.06 and abs(c[1]) < 0.75:
                    ys_wp = np.polyval(c, xs)
                    # Blend WP trajectory (70%) + actual steering arc (30%) for silky curve responsiveness
                    # On straights, flatten micro-jitter (< 0.12 m) for razor-straight FSD look
                    ys = 0.65 * ys_wp + 0.35 * ys_arc
        except Exception:
            pass
    if abs(steer_rad) < 0.025 and float(np.max(np.abs(ys[:12]))) < 0.18:
        ys = ys * 0.25

    # Color coding by driving state (BGR)
    if bsrc in ("ped", "lead", "tl"):
        fill_col = (55, 65, 255)      # Vivid coral-red: active hazard braking
        edge_col = (110, 130, 255)
        chev_col = (200, 215, 255)
    elif stop_state in ("APPROACH", "DWELL") or bsrc in ("stop_mgr", "occlusion"):
        fill_col = (30, 185, 255)     # Warm amber: stop approach / caution
        edge_col = (110, 220, 255)
        chev_col = (225, 248, 255)
    else:
        fill_col = (245, 175, 25)     # Tesla FSD electric cyan-blue
        edge_col = (255, 225, 110)
        chev_col = (255, 248, 210)

    # Project left/right ribbon rails (half-width 0.88 m) to image coordinates
    half_w = 0.88
    dy_dx = np.gradient(ys, xs)
    norm = np.hypot(1.0, dy_dx)
    nx, ny = -dy_dx / norm, 1.0 / norm  # left normal vector

    u_l, v_l = ground_to_pixel(xs + half_w * nx, ys + half_w * ny)
    u_r, v_r = ground_to_pixel(xs - half_w * nx, ys - half_w * ny)
    u_c, v_c = ground_to_pixel(xs, ys)

    u_l, v_l = u_l * sx, v_l * sy
    u_r, v_r = u_r * sx, v_r * sy
    u_c, v_c = u_c * sx, v_c * sy

    ok = (v_c >= H * 0.51) & (v_c <= H + 10) & (u_c >= -80) & (u_c <= W + 80)
    if ok.sum() < 3:
        return
    idx = np.flatnonzero(ok)
    pts_l = np.stack([u_l[idx], v_l[idx]], axis=1).astype(np.int32)
    pts_r = np.stack([u_r[idx], v_r[idx]], axis=1).astype(np.int32)
    pts_c = np.stack([u_c[idx], v_c[idx]], axis=1).astype(np.int32)

    # Translucent gradient-like layered fill (nearer section brighter, far fades softly)
    ov = img.copy()
    n_seg = len(idx) - 1
    for i in range(n_seg):
        quad = np.array([pts_l[i], pts_l[i + 1], pts_r[i + 1], pts_r[i]], dtype=np.int32)
        cv2.fillConvexPoly(ov, quad, fill_col, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.28, img, 0.72, 0.0, img)

    # Crisp glowing left & right path rails + subtle centerline
    cv2.polylines(img, [pts_l], False, edge_col, 2, cv2.LINE_AA)
    cv2.polylines(img, [pts_r], False, edge_col, 2, cv2.LINE_AA)
    cv2.polylines(img, [pts_c], False, chev_col, 1, cv2.LINE_AA)

    # Curved perspective directional chevrons tangent to the local path heading
    for x_ch in (7.4, 11.2, 15.8):
        j = int(np.argmin(np.abs(xs - x_ch)))
        if j < 1 or j >= len(xs) - 1 or not ok[j]:
            continue
        # Local tangent (tx, ty) and left normal (lnx, lny)
        tx, ty = 1.0 / norm[j], dy_dx[j] / norm[j]
        lnx, lny = nx[j], ny[j]
        tip_x, tip_y = xs[j] + 1.15 * tx, ys[j] + 1.15 * ty
        wl_x, wl_y = xs[j] - 0.35 * tx + 0.58 * lnx, ys[j] - 0.35 * ty + 0.58 * lny
        wr_x, wr_y = xs[j] - 0.35 * tx - 0.58 * lnx, ys[j] - 0.35 * ty - 0.58 * lny
        p_tip = ground_to_pixel(tip_x, tip_y)
        p_wl = ground_to_pixel(wl_x, wl_y)
        p_wr = ground_to_pixel(wr_x, wr_y)
        tri = np.array([
            [int(round(p_wl[0] * sx)), int(round(p_wl[1] * sy))],
            [int(round(p_tip[0] * sx)), int(round(p_tip[1] * sy))],
            [int(round(p_wr[0] * sx)), int(round(p_wr[1] * sy))],
        ], dtype=np.int32)
        cv2.polylines(img, [tri], False, chev_col, 2, cv2.LINE_AA)


def draw_front_overlay(front_bgr, dbg=None, dbg_r25=None, v=0.0, steer_rad=0.0, wp_cmd="S", stop_state="DRIVE"):
    """Draw FSD-grade vision overlay: curved path ribbon, crisp long-range labeled YOLO boxes, TL state, bus stop."""
    img = front_bgr.copy() if front_bgr is not None else np.zeros((360, 640, 3), dtype=np.uint8)
    dbg = dbg or {}
    dbg_r25 = dbg_r25 or {}
    bsrc = dbg.get("brake_src")

    # 1. Tesla FSD-style curved perspective path ribbon on road plane (drawn under boxes)
    _draw_fsd_path(img, steer_rad=steer_rad, wp_mu=dbg.get("wp_mu"), bsrc=bsrc, stop_state=stop_state, v=v)

    # 2. Crisp long-range YOLO bounding boxes with class, distance, confidence, and risk highlighting
    active_ped_boxes = set()
    for t, hit, _, _ in dbg.get("ped_info") or []:
        if hit and getattr(t, "box", None) is not None:
            active_ped_boxes.add(tuple(int(round(c)) for c in t.box))
    lead = dbg.get("lead")
    lead_box = tuple(int(round(c)) for c in lead.box) if (lead is not None and getattr(lead, "box", None)) else None

    yolo_viz = dbg.get("yolo_viz")
    if yolo_viz:
        for det in yolo_viz:
            x, y, w, h = [int(round(c)) for c in det["box"]]
            kind = det.get("kind", "")
            dist_s = f"{det['Z']:.1f}m" if det.get("Z") is not None else ""
            sc_s = f"{int(round(det['score'] * 100))}%" if det.get("score") is not None else ""
            if kind == "veh":
                is_lead = False
                if lead_box is not None:
                    lx, ly, lw, lh = lead_box
                    ix = max(0, min(x + w, lx + lw) - max(x, lx))
                    iy = max(0, min(y + h, ly + lh) - max(y, ly))
                    if ix * iy > 0.25 * max(1, min(w * h, lw * lh)):
                        is_lead = True
                if is_lead and bsrc == "lead":
                    col, tag = (40, 55, 255), f"LEAD {dist_s} {sc_s}"
                elif is_lead or det.get("in_lane"):
                    col, tag = (0, 195, 255), f"{det.get('cls', 'CAR')} {dist_s} {sc_s}"
                else:
                    col, tag = (255, 210, 40), f"{det.get('cls', 'CAR')} {dist_s}"
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, col, thickness=2)
                _draw_pill_label(img, x1, y1, tag.strip(), col)
            elif kind == "ped":
                is_yield = any(
                    abs(x - px) < 28 and abs(y - py) < 28 for (px, py, pw, ph) in active_ped_boxes
                )
                if is_yield:
                    col, tag = (35, 45, 255), f"PED YIELD {dist_s}"
                else:
                    col, tag = (235, 95, 255), f"PED {dist_s} {sc_s}"
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, col, thickness=2)
                _draw_pill_label(img, x1, y1, tag.strip(), col)
            elif kind == "tl" and str(det.get("cls") or "").upper() != "PED_TL":
                cstr = str(det.get("color") or "off").lower()
                tcol = {
                    "red": (40, 50, 255),
                    "yellow": (0, 215, 255),
                    "green": (65, 230, 80),
                }.get(cstr, (185, 190, 200))
                lbl = f"VEH TL {cstr.upper()} {dist_s}" if cstr != "off" else f"VEH TL {dist_s}"
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, tcol, thickness=2)
                _draw_pill_label(img, x1, y1, lbl.strip(), tcol)
            elif kind == "ped_tl" or str(det.get("cls") or "").upper() == "PED_TL":
                cstr = str(det.get("color") or "off").lower()
                pcol = {"red": (110, 95, 255), "green": (185, 230, 85)}.get(cstr, (235, 175, 95))
                lbl = f"PED TL {cstr.upper()} {dist_s}" if cstr != "off" else f"PED TL {dist_s}"
                cv2.rectangle(img, (x, y), (x + max(1, w), y + max(1, h)), pcol, 1, cv2.LINE_AA)
                _draw_pill_label(img, x, y, lbl.strip(), pcol)
    else:
        # Fallback if yolo_viz unavailable
        for det in dbg.get("dets") or []:
            box = det.get("box") if isinstance(det, dict) else None
            if box and len(box) == 4:
                x, y, w, h = [int(round(c)) for c in box]
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, (0, 200, 255), 2)
                _draw_pill_label(img, x1, y1, "VEH", (0, 200, 255))
        for det in dbg.get("pdets") or []:
            box = det.get("box") if isinstance(det, dict) else None
            if box and len(box) == 4:
                x, y, w, h = [int(round(c)) for c in box]
                x1, y1, _, _ = _draw_corner_box(img, x, y, w, h, (235, 95, 255), 2)
                _draw_pill_label(img, x1, y1, "PED", (235, 95, 255))

    # 3. Bus stop front detection pill (if active)
    sfd = dbg.get("stop_front_det")
    if isinstance(sfd, dict) and sfd.get("dist_m") is not None:
        _draw_pill_label(img, img.shape[1] - 195, 58, f"BUS STOP {sfd['dist_m']:.1f}m ({int(sfd.get('conf',0)*100)}%)", (60, 215, 120))

    # 4. Top-bar HUD (translucent sleek dark header, never overlaps traffic light pill)
    H, W = img.shape[:2]
    hdr = img[0:30, 0:W]
    back = np.full_like(hdr, (14, 18, 26))
    cv2.addWeighted(back, 0.80, hdr, 0.20, 0.0, hdr)
    lh_e = dbg_r25.get("lh_e")
    lh_s = f" e={lh_e:+.2f}" if lh_e is not None else ""
    hud = f"3-CAM FRONT | {v*3.6:4.1f}km/h cmd={wp_cmd} st={steer_rad:+.2f} brk={bsrc or '-'}{lh_s} {stop_state}"
    cv2.putText(img, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 255), 1, cv2.LINE_AA)

    # 5. Active Traffic-Light & RTOR status pills on top-right
    tl = dbg.get("tl")
    rx = W - 10
    if isinstance(tl, dict) and tl.get("col") and int(tl.get("lost", 99)) < 10:
        cstr = str(tl["col"]).lower()
        tcol = {"red": (40, 50, 255), "yellow": (0, 215, 255), "green": (65, 230, 80)}.get(cstr, (200, 200, 200))
        cv2.circle(img, (W - 18, 15), 7, tcol, -1, cv2.LINE_AA)
        txt = f"VEH {cstr.upper()}"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        rx = W - 30 - tw
        cv2.putText(img, txt, (rx, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, tcol, 1, cv2.LINE_AA)
        rx -= 10
    rtor_st = tl.get("rtor_state") if isinstance(tl, dict) else None
    if rtor_st:
        rt_map = {
            "PAUSE_PED_RED": ("RTOR 1.5s", (0, 215, 255)),
            "PAUSE_3S": ("RTOR 3s", (0, 215, 255)),
            "HOLD_PED": ("RTOR PED", (45, 55, 255)),
            "HOLD_CROSS_VEH": ("RTOR XVEH", (45, 55, 255)),
            "GO_AFTER_PAUSE": ("RTOR GO", (70, 235, 165)),
            "GO_AFTER_3S": ("RTOR GO", (70, 235, 165)),
            "GO_PED_RED": ("RTOR GO", (70, 235, 165)),
        }
        rt_txt, rt_col = rt_map.get(rtor_st, (str(rtor_st), (0, 215, 255)))
        if not rt_txt.isascii():
            rt_txt = "RTOR"
        (tw, _), _ = cv2.getTextSize(rt_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        rx -= tw
        cv2.putText(img, rt_txt, (max(360, rx), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, rt_col, 1, cv2.LINE_AA)
    return img


def draw_right_curb_overlay(right_bgr, stop_right_det=None, stop_state="DRIVE"):
    """Draw right-curb native bus stop detection overlay on the unified RIGHT WIDE camera."""
    img = right_bgr.copy() if right_bgr is not None else np.zeros((RIGHT_WIDE_H, RIGHT_WIDE_W, 3), dtype=np.uint8)
    H, W = img.shape[:2]
    if isinstance(stop_right_det, dict) and stop_right_det.get("dist_m") is not None:
        col = (65, 230, 120)
        # Highlight right-curb detection ROI & show distance badge
        cv2.rectangle(img, (18, 38), (W - 18, H - 18), col, 2, cv2.LINE_AA)
        tag = f"BUS STOP DETECTED  {stop_right_det['dist_m']:.1f}m ({int(stop_right_det.get('conf', 0)*100)}%)"
        _draw_pill_label(img, 24, H - 12, tag, col, scale=0.44)
    elif stop_state == "DWELL":
        _draw_pill_label(img, 14, H - 12, "STOPPED AT BUS STOP | DOORS OPEN", (65, 230, 120), scale=0.44)
    return img


def draw_side_camera_overlay(bgr, boxes=(), kind="door", stop_state="DRIVE", rtor_state=None):
    """Draw pure-vision boarding passenger (RIGHT-WIDE) or left passing/cross vehicle (LEFT-SIDE) HUD overlay."""
    img = bgr.copy() if bgr is not None else np.zeros((RIGHT_WIDE_H, RIGHT_WIDE_W, 3), dtype=np.uint8)
    H, W = img.shape[:2]
    if kind == "door":
        for det in boxes or ():
            x, y, w, h = [int(round(c)) for c in det["box"]]
            sc = int(round(float(det.get("score", 0.0)) * 100))
            _draw_corner_box(img, x, y, w, h, (235, 95, 255), thickness=2)
            _draw_pill_label(img, x, y, f"PAX {sc}%", (235, 95, 255))
        if stop_state == "DWELL":
            if boxes:
                _draw_pill_label(img, 14, H - 12, f"BOARDING VISION: {len(boxes)} PAX (HOLD)", (30, 185, 255), scale=0.42)
            else:
                _draw_pill_label(img, 14, H - 12, "BOARDING VISION: DOOR CLEAR", (65, 230, 120), scale=0.42)
    else:
        for det in boxes or ():
            x, y, w, h = [int(round(c)) for c in det["box"]]
            sc = int(round(float(det.get("score", 0.0)) * 100))
            tag_p = "CROSS VEH" if rtor_state == "HOLD_CROSS_VEH" else "PASSING VEH"
            _draw_corner_box(img, x, y, w, h, (40, 55, 255), thickness=2)
            _draw_pill_label(img, x, y, f"{tag_p} {sc}%", (40, 55, 255))
        if rtor_state == "HOLD_CROSS_VEH":
            _draw_pill_label(img, 14, H - 12, "LEFT VISION: CROSS VEH (RTOR HOLD)", (40, 55, 255), scale=0.42)
        elif rtor_state in ("PAUSE_PED_RED", "PAUSE_3S"):
            if boxes:
                _draw_pill_label(img, 14, H - 12, "LEFT VISION: CROSS VEH DETECTED", (40, 55, 255), scale=0.42)
            else:
                _draw_pill_label(img, 14, H - 12, "LEFT VISION: RTOR SCAN CLEAR", (65, 230, 120), scale=0.42)
        elif stop_state == "DWELL":
            if boxes:
                _draw_pill_label(img, 14, H - 12, "LEFT VISION: PASSING VEH (VETO)", (40, 55, 255), scale=0.42)
            else:
                _draw_pill_label(img, 14, H - 12, "LEFT VISION: LANE CLEAR", (65, 230, 120), scale=0.42)
    return img


def draw_right_wide_overlay(right_bgr, stop_right_det=None, pax_boxes=(), stop_state="DRIVE"):
    """Combined overlay for the unified 118° right camera (curb bus-stop detection + door boarding)."""
    if stop_state == "DWELL":
        img = draw_side_camera_overlay(right_bgr, boxes=pax_boxes, kind="door", stop_state=stop_state)
        if isinstance(stop_right_det, dict) and stop_right_det.get("dist_m") is not None:
            _draw_pill_label(
                img, 14, 52,
                f"SHELTER {stop_right_det['dist_m']:.1f}m ({int(round(stop_right_det.get('conf', 0) * 100))}%)",
                (65, 230, 120), scale=0.40,
            )
        return img
    img = draw_right_curb_overlay(right_bgr, stop_right_det=stop_right_det, stop_state=stop_state)
    if pax_boxes:
        for det in pax_boxes:
            x, y, w, h = [int(round(c)) for c in det["box"]]
            sc = int(round(float(det.get("score", 0.0)) * 100))
            _draw_corner_box(img, x, y, w, h, (235, 95, 255), thickness=2)
            _draw_pill_label(img, x, y, f"PAX {sc}%", (235, 95, 255))
    return img


class QuadCamViewer:
    """3-Camera Always-On Vision Viewer (legacy class name kept for API compatibility):
      Top (960x540):          FRONT (Vision HUD: YOLO boxes + FSD curved path)
      Bottom-Left (480x270):  LEFT (SIDE) — adjacent lane, blind spot & RTOR left cross-traffic
      Bottom-Right (480x270): RIGHT WIDE 118° (CURB + DOOR) — unified bus-stop & door boarding camera
    Total CARLA sensors spawned here: 2 (left + right); plus front camera = 3 cameras total.
    """

    W, H = RIGHT_WIDE_W, RIGHT_WIDE_H

    def __init__(self, world, carla, ego, save_dir=None, show=True, port=8766, include_rear=False, save_first_path=None, save_door_path=None):
        self.world = world
        self.show = bool(show)
        self.save_dir = save_dir
        self.include_rear = bool(include_rear)
        self.save_first_path = save_first_path
        self.save_door_path = save_door_path
        self._saved_first = False
        self._saved_door = False
        self._saved_tl = False
        self._saved_veto = False
        self.sensors = []
        self.queues = {}
        self._last = {}
        self._k = 0
        self.right_mount = None
        self._srv = _MjpegServer(port=port) if self.show else None
        if self._srv is not None:
            print(f"  quad_cam (3-cam) live stream: http://127.0.0.1:{self._srv.port}", flush=True)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        if world is None or carla is None or ego is None:
            return
        try:
            half_y = float(ego.bounding_box.extent.y)
        except Exception:
            half_y = 1.25
        rm = right_wide_mount(half_y)
        self.right_mount = rm
        lat_y = rm["y"]
        bpl = world.get_blueprint_library()
        specs = [
            # CARLA Rotation.yaw: + is RIGHT (clockwise), - is LEFT (counter-clockwise)
            ("left", dict(x=1.5, y=-lat_y, z=2.5, yaw=-95.0, pitch=-15.0, fov="100")),
            # Unified wide-angle right camera behind bus door: covers BOTH approaching native bus shelters
            # (BusStopRightONNX, 0~28m) AND door passenger boarding (side_vision, 0.5~3m) with zero blind spot!
            ("right", dict(x=rm["x"], y=rm["y"], z=rm["z"], yaw=rm["yaw"], pitch=rm["pitch"], fov=str(rm["fov"]))),
        ]
        if self.include_rear:
            specs.append(("rear", dict(x=-3.2, y=0.0, z=2.8, yaw=180.0, pitch=-9.0, fov="90")))
        for name, sp in specs:
            bp = bpl.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(self.W))
            bp.set_attribute("image_size_y", str(self.H))
            bp.set_attribute("fov", sp["fov"])
            bp.set_attribute("sensor_tick", "0.05")
            tf = carla.Transform(
                carla.Location(x=sp["x"], y=sp["y"], z=sp["z"]),
                carla.Rotation(pitch=sp["pitch"], yaw=sp["yaw"]),
            )
            cam = world.spawn_actor(bp, tf, attach_to=ego)
            q = queue.Queue()
            cam.listen(q.put)
            self.sensors.append(cam)
            self.queues[name] = q

    def _poll(self, name):
        q = self.queues.get(name)
        if q is None:
            return None
        im = None
        while not q.empty():
            im = q.get_nowait()
        if im is not None:
            arr = np.frombuffer(im.raw_data, dtype=np.uint8).reshape(im.height, im.width, 4)[:, :, :3].copy()
            self._last[name] = arr
        return self._last.get(name)

    def get_right_curb(self):
        """Latest unified wide-angle right BGR frame (480x270, fov=118) for bus-stop & door vision."""
        return self._poll("right")

    def get_right_door(self):
        """Cached unified wide-angle right BGR frame (480x270) — aliases get_right_curb() (3-camera setup)."""
        return self.get_right_curb()

    def get_left_side(self):
        """Latest left side BGR frame (480x270) for passing-vehicle & RTOR cross-traffic safety check."""
        return self._poll("left")

    def _tile(self, img, label=None, size=None):
        tw, th = size if size is not None else (self.W, self.H)
        if img is None:
            tile = np.zeros((th, tw, 3), dtype=np.uint8)
        else:
            tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        if label:
            hdr_w = min(tw, max(250, 12 + len(label) * 9))
            hdr = tile[0:26, 0:hdr_w]
            back = np.full_like(hdr, (14, 18, 26))
            cv2.addWeighted(back, 0.78, hdr, 0.22, 0.0, hdr)
            cv2.putText(tile, label, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 245, 255), 1, cv2.LINE_AA)
        return tile

    def step(self, front_bgr, v, steer_rad, wp_cmd="S", stop_state="DRIVE", dbg=None, dbg_r25=None):
        if os.environ.get("ROAD_FAST_HEADLESS") == "1" and not os.environ.get("ROAD_RECORD_MP4"):
            # Headless benchmark fast-path: keep both side cameras (left + right_wide) actively polled
            # for Controller / DwellSideMonitor / RTOR without wasting CPU on overlay drawing & MJPEG encoding.
            self._poll("left")
            self._poll("right")
            self._k += 1
            return None
        dbg = dbg or {}
        front_ov = draw_front_overlay(front_bgr, dbg=dbg, dbg_r25=dbg_r25, v=v, steer_rad=steer_rad, wp_cmd=wp_cmd, stop_state=stop_state)
        t_front = self._tile(front_ov, None, size=(self.W * 2, self.H * 2))
        l_img = self._poll("left")
        r_wide = self._poll("right")
        side_info = dbg.get("side_vision") or {}
        tl_info = dbg.get("tl") or {}
        rtor_st = tl_info.get("rtor_state") if isinstance(tl_info, dict) else None
        left_boxes = side_info.get("left_boxes") or dbg.get("rtor_cross_boxes") or ()
        l_ov = draw_side_camera_overlay(l_img, boxes=left_boxes, kind="left", stop_state=stop_state, rtor_state=rtor_st)
        r_wide_ov = draw_right_wide_overlay(
            r_wide,
            stop_right_det=dbg.get("stop_right_det"),
            pax_boxes=side_info.get("pax_boxes", ()),
            stop_state=stop_state,
        )
        t_left = self._tile(l_ov, "LEFT (SIDE | RTOR)")
        t_rwide = self._tile(r_wide_ov, "RIGHT WIDE 118deg (CURB+DOOR)")
        # 3-Camera Layout (960x810): Top full-width FRONT HUD (960x540) + Bottom LEFT & RIGHT-WIDE (2 x 480x270)
        grid = np.vstack([
            t_front,
            np.hstack([t_left, t_rwide]),
        ])
        if self._srv is not None:
            ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                self._srv.update(buf.tobytes())
        if self.save_first_path and not self._saved_first and (l_img is not None or not self.queues) and (r_wide is not None or not self.queues):
            os.makedirs(os.path.dirname(os.path.abspath(self.save_first_path)), exist_ok=True)
            cv2.imwrite(self.save_first_path, grid)
            self._saved_first = True
        stopped = (v < 0.3) or (stop_state == "DWELL")
        if self.save_door_path and not self._saved_door and stopped and (r_wide is not None or not self.queues):
            os.makedirs(os.path.dirname(os.path.abspath(self.save_door_path)), exist_ok=True)
            cv2.imwrite(self.save_door_path, grid)
            self._saved_door = True
        if self.save_first_path:
            out_dir = os.path.dirname(os.path.abspath(self.save_first_path))
            bsrc_now = dbg.get("brake_src") or dbg.get("v_src")
            if not self._saved_tl and bsrc_now == "tl" and v < 3.5:
                os.makedirs(out_dir, exist_ok=True)
                cv2.imwrite(os.path.join(out_dir, "tri_cam_tl_red.jpg"), grid)
                self._saved_tl = True
            if not self._saved_veto and stop_state == "DWELL" and (side_info.get("pax_boxes") or left_boxes):
                os.makedirs(out_dir, exist_ok=True)
                cv2.imwrite(os.path.join(out_dir, "tri_cam_3way_veto.jpg"), grid)
                self._saved_veto = True
        if self.save_dir and self._k % 5 == 0:
            cv2.imwrite(os.path.join(self.save_dir, f"quad_{self._k:06d}.jpg"), grid)
        self._k += 1
        return grid

    def close(self):
        for s in self.sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        self.sensors.clear()
        if self._srv is not None:
            self._srv.close()
            self._srv = None
