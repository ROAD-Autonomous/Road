"""R10: per-frame dump for eval/carla_run --dump N (diagnostics only; does not change control).
Folder reports/carla/dump_<row>_<YYYYmmdd_HHMMSS>/ (never dist/build/out/target/coverage/.cache):
  frames.csv            every scored frame: t, gt_lat_m (rear axle, scoring definition), gt_lat_cam_m (camera point),
                        est_lat_m (camera offset from the fitted lane centre, LEFT +), lane_conf, v, steer_rad, accel,
                        throttle, brake, carla_steer, brake_reason
  raw_<t>.png           every N-th frame: the camera image the controller got
  overlay_<t>.png       same frame: lane overlay (ROI, horizon, masks, fits, est vs GT lateral) + vehicle tracks /
                        pedestrian / occluder boxes labelled with their source; brake reason."""
import csv, os, time
import math
import numpy as np
import cv2
from road_vision.perception import lane_viz as V

R25_FIELDS = ["th_lane", "k_fit", "k_odom", "fs_frac", "fs_on", "fs_dr", "fs_kb", "fs_fb",
              "veto_trig", "veto_run", "veto_used", "veto_agree", "fs_src", "fs_dr10", "fs_adj",
              "fs_frac_c", "fs_frac_y", "fs_rec", "fs_stop_s", "fs_stuck", "fs_esc", "obst", "fs_anc", "fs_anc_age", "fs_yel", "fs_mode", "lr_on", "lr_ec", "lr_d10", "lr_W", "lr_yel", "fs_dr10c", "ps_on", "ps_dist", "lf_e", "lf_sd", "lf_psi", "lf_W", "lf_acc", "lf_hold", "lf_ms", "est_fit", "lf_nis_e", "lf_nis_d", "lf_nis_y", "lf_assoc", "lf_yoff", "lf_pw", "lf_wchk", "lf_yside", "lf_sb", "nh_on", "nh_rise", "nh_s", "nh_ev", "nh_i", "nh_kind", "nh_d", "nh_next", "nh_miss", "nh_ign", "lh_e", "lh_sd", "lh_psi", "lh_W", "lh_ms", "lf_lhg", "nh_d10c", "nh_dpsi", "nh_lat"]   # R25: planner dbg_r25 (blank when not computed)
FIELDS = ["t", "gt_lat_m", "gt_lat_cam_m", "est_lat_m", "lane_conf", "v", "steer_rad", "accel", "throttle", "brake",
          "carla_steer", "brake_reason", "cw_x_m", "cw_d_m",   # R11: raw zebra detection X (camera frame) and tracked cw_d
          "ped_hits",
          "v_src", "v_tgt", "occ_d", "junction", "nav_turn", "lane_change", "nav_lc", "jpsi_deg", "yellow_y8", "gt_yaw_deg", "ufld_ms"] + R25_FIELDS + ["route_s", "jn_state"]   # R35: segment frames (full-lap route s, junction state)   # R15: odometry yaw, yellow centre line Y at 8 m   # R14-5: lane-change state + hint   # R14: binding speed candidate + its value, held occluder range,
                                                             #   junction state, nav turn hint "kind/d_m"   # R13: pedestrian tracks in conflict this frame, "Z/Y/dY/bearings;..." (lane frame, m, m/s, n)

def dump_dir(root, row):
    return os.path.join(root, f"dump_{row}_{time.strftime('%Y%m%d_%H%M%S')}")

def _box(x):
    b = x.get("box") if isinstance(x, dict) else getattr(x, "box", x)
    try:
        bx, by, bw, bh = (int(round(float(q))) for q in b)
        return bx, by, bw, bh
    except (TypeError, ValueError):
        return None

def _r(x, n=2):
    return "" if x is None else (x if isinstance(x, str) else round(float(x), n))

class Dumper:
    def __init__(self, folder, every):
        """every: raw/overlay PNG every N-th frame; 0 = frames.csv only (R35 segment runs without --dump)."""
        self.dir, self.every, self.k = folder, max(0, int(every)), 0
        os.makedirs(folder, exist_ok=True)
        self.f = open(os.path.join(folder, "frames.csv"), "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, FIELDS); self.w.writeheader()

    def frame(self, t, img, ctl, gt_lat, gt_lat_cam, v, steer, accel, th, br, st, gt_yaw=None, route_s=None):
        """gt_yaw: CARLA actor yaw deg (clockwise +). Written as gt_yaw_deg = unwrapped -yaw (left +, like jpsi_deg),
        R19, scoring only: never passed to the planner."""
        if gt_yaw is not None:
            y = -float(gt_yaw)
            p = getattr(self, "_yaw", None)
            self._yaw = y if p is None else p + ((y - p + 180.0) % 360.0 - 180.0)
        d = ctl.dbg
        center = d.get("center")
        est = V.est_lat(center)
        reason = d.get("brake_reason") or d.get("brake_src") or ""   # R15: brake_reason covers every brake > 0 frame
        self.w.writerow(dict(t=round(t, 2), gt_lat_m=round(gt_lat, 3), gt_lat_cam_m=round(gt_lat_cam, 3),
                             est_lat_m="" if est is None else round(est, 3), lane_conf=round(float(d.get("conf") or 0.0), 3),
                             v=round(v, 3), steer_rad=round(float(steer), 4), accel=round(float(accel), 3),
                             throttle=round(th, 3), brake=round(br, 3), carla_steer=round(st, 3), brake_reason=reason,
                             cw_x_m=_r(getattr(getattr(ctl, "lane", None), "cw_X", None)), cw_d_m=_r(d.get("cw_d")),
                             ped_hits=";".join(f"{t_.Z:.1f}/{t_.Y:.2f}/{t_.dY:.2f}/{len(getattr(t_, 'yh', ()))}"
                                               for t_, h, *_ in d.get("ped_info", []) if h),
                             v_src=d.get("v_src") or "", v_tgt=_r(d.get("v_tgt")), occ_d=_r(d.get("occ_d")),
                             junction=d.get("junction") or "",
                             nav_turn="" if getattr(ctl, "nav_turn", None) is None else f"{ctl.nav_turn['kind']}/{ctl.nav_turn['d_m']:.1f}",
                             lane_change=d.get("lane_change") or "",
                             nav_lc="" if getattr(ctl, "nav_lc", None) is None else f"{ctl.nav_lc['kind']}/{ctl.nav_lc['d_m']:.1f}",
                             jpsi_deg="" if getattr(ctl, "jpsi", None) is None else round(math.degrees(ctl.jpsi), 2),
                             yellow_y8=_r(getattr(ctl, "dbg_yellow", None)),
                             ufld_ms=_r(getattr(ctl, "ufld_ms", None)),   # R25: last finished background UFLD call ms
                             **{k: _r(getattr(ctl, "dbg_r25", {}).get(k), 4) for k in R25_FIELDS},
                             gt_yaw_deg="" if gt_yaw is None else round(self._yaw, 2),
                             route_s=_r(route_s, 2), jn_state=getattr(getattr(ctl, "jn", None), "state", "") or ""))
        if self.every and (self.k % self.every == 0 or reason in ("ped", "tl") or d.get("v_src") == "tl"):   # R13: every ped-brake frame;
                                                         # R14-6: every traffic-light slowdown frame (evidence png)
            tag = f"{t:06.2f}"
            cv2.imwrite(os.path.join(self.dir, f"raw_{tag}.png"), img)
            o = V.lane_overlay(img, ctl.lane, center, [f"t {t:.2f} s  v {v:.2f} m/s  GT lat rear {gt_lat:+.2f} / cam {gt_lat_cam:+.2f} m",
                                                       f"steer {steer:+.3f} rad  accel {accel:+.2f}  brake {br:.2f} ({reason or '-'})"])
            for tr in getattr(ctl.tracker, "tracks", []):
                b = _box(tr)
                if b is not None:
                    src = "ped_like" if getattr(tr, "ped_like", False) else "veh"
                    c = (0, 165, 255) if tr.confirmed else (0, 90, 140)
                    cv2.rectangle(o, b[:2], (b[0] + b[2], b[1] + b[3]), c, 2 if d.get("lead") is tr else 1)
                    cv2.putText(o, src + (" LEAD" if d.get("lead") is tr else ""), (b[0], max(10, b[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
            for items, c, name in ((d.get("pdets") or [], (0, 0, 255), "ped"), (d.get("occ") or [], (255, 0, 200), "occ")):
                for x in items:
                    b = _box(x)
                    if b is not None:
                        cv2.rectangle(o, b[:2], (b[0] + b[2], b[1] + b[3]), c, 1)
                        z = x.get("Z") if isinstance(x, dict) else None
                        cv2.putText(o, name + (f" {float(z):.0f}m" if z is not None and np.isfinite(z) else ""), (b[0], b[1] + b[3] + 11),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
            cv2.imwrite(os.path.join(self.dir, f"overlay_{tag}.png"), o)
        self.k += 1

    def close(self):
        self.f.close()
