"""Pure-vision Autonomous Bus Controller (Orchestrator).

Inputs: camera image, ego speed (wheel odometry), turn-by-turn commands, optional side/mirror camera frames.
100% R1 Pure-Vision compliant (zero CARLA / sim / eval / GT imports).

Modular architecture under road_vision.control:
  - tl_fsm.py:           Traffic light FSM + Korean Road Traffic Act RTOR (incl. HOLD_CROSS_VEH) + stop_dock_tl_prio
  - lateral_guard.py:    _filter_lat_head + unified inequality-constrained drivable-corridor guard + turn discipline
  - longitudinal_acc.py: Vehicle ACC + displacement-verified ped TTC + weather-adaptive speed + FSD S-curve jerk shaping
  - stop_dock.py:        Bus-stop approach/dock/DWELL/departure + S5/M2/3-cam side-vision integration

Target speed = min over sources (cruise, adaptive_wx, curve, lane-lost, bus stop, crosswalk, occlusion sight distance,
pedestrian, tl); ACC and pedestrian emergency decel can override further. The binding source is reported as brake_src.
"""
from collections import deque
import math
import time
import cv2
import numpy as np

from .. import config as C
from . import junction, lane_change, pure_pursuit
from . import lateral_guard, longitudinal_acc, stop_dock, tl_fsm
from .pid import PID
from ..perception import centerline, dl_detector, mirror
from ..perception.background import BackgroundProfile, fg_mask
from ..perception.distance import ground_to_pixel
from ..perception.lane import LaneDetector, LatOdoGate
from ..perception.objects import add_profile_fg, detect_peds_occluders, detect_vehicles, free_space
from ..perception.pitch_kf import PitchKF
from ..perception.stop_box import OCC_THR, box_occupancy
from ..perception.stop_marker import detect_sign, detect_stop_line
from ..perception.tracker import PedTracker, Tracker
from ..perception.traffic_light import detect_tl
from ..perception.upright import GroundMotion, VS_T, contact_motion, residual_score, vertical_structure

# ---------------------------------------------------------------------------
# Re-exported module constants & helpers (100% backwards API compatibility)
# ---------------------------------------------------------------------------
from .lateral_guard import (
    ANCHOR_BAND,
    ANCHOR_CONF,
    ANCHOR_MAX_S,
    BND_MAX,
    BND_YMAX,
    FS_ESC_FRAC,
    FS_ESC_V,
    FS_LANE_N,
    FS_LANE_TH,
    FS_LANE_V,
    FS_REC_HOLD_S,
    FS_REC_V,
    FS_V,
    K_BND,
    LF30_HOLD_SD,
    LF30_MID_V,
    LF_HOLD_SD,
    LF_HOLD_V,
    LF_K_PSI,
    YEL_LEFT_MIN,
    YEL_N,
    YEL_POST_M,
    YEL_TOL,
    YEL_V,
    slew_step,
    yellow_left,
)
from .longitudinal_acc import (
    ALT_CLIP_D,
    APPR_GAP,
    APPR_N,
    A_CW,
    A_CW_FF_MAX,
    A_EMERG,
    A_LAT,
    A_MAX,
    A_OCC,
    A_PED,
    CUT_COAST_Z,
    CUT_N,
    CW_SEEN_X_MIN,
    CW_UNSEEN_S,
    D0,
    DY_CUTIN,
    D_OCC_MIN,
    D_PED_STOP,
    GREEN_MAX,
    K_GAP,
    K_V,
    M_HI,
    M_LO,
    M_N,
    OCC_BEYOND_LEAD,
    OCC_BR_N,
    OCC_BR_PAD,
    OCC_BR_R,
    OCC_CONS_DZ,
    OCC_CONS_N,
    OCC_CONS_REL,
    OCC_EDGE_MISS,
    OCC_EDGE_PX,
    OCC_FAR_DEC,
    OCC_FAR_MISS,
    OCC_FAR_Z,
    OCC_HOLD_Z,
    OCC_PAR_MIN,
    OCC_PASS_CAP,
    OCC_PASS_M,
    OCC_RES_MIN,
    OCC_SIDE_DZ,
    OCC_STAND_V,
    OCC_VCAP_TR,
    OCC_VCAP_Y,
    OCC_VCAP_Z,
    OCC_VS1_MIN,
    OCC_VS_MIN,
    PARK_N,
    PARK_Z,
    POLE_AR,
    PS_V,
    SCALE_N,
    SIDEWALK_M,
    ST_CHI,
    ST_MIN,
    ST_SB,
    ST_SPAN,
    ST_WIN,
    ST_ZREL,
    T_CUTIN,
    T_GAP,
    UNSEEN_S,
    VP_DZ,
    VP_MISS,
    VP_W,
    VP_Z,
    V_CW,
    V_SCALE_MOVING,
    V_SIDE_MOVING,
    W_TOL,
    YIELD_HOLD_S,
    YT_MIN,
    YT_N,
    YT_ODO,
    YT_SPAN,
    YT_THR,
    estimate_vis_cue as _estimate_vis_cue,
    green_share as _green_share,
    occ_vcap,
    static_test as _static_test,
    vs1 as _vs1,
)
from .stop_dock import (
    A_STOP,
    CONS_TOL,
    DEPART_CLEAR_S,
    DWELL_MIN_S,
    JUMP_TOL_ABS,
    JUMP_TOL_REL,
    NAV_TOL_ABS,
    NAV_TOL_REL,
    VEH_CLEAR_S,
)


class Controller:
    LEAD_GATE_N = longitudinal_acc.LEAD_GATE_N
    LEAD_GATE_IOU = longitudinal_acc.LEAD_GATE_IOU

    TL_N = tl_fsm.TL_N
    TL_M = tl_fsm.TL_M
    TL_LOST = tl_fsm.TL_LOST
    A_TL = tl_fsm.A_TL
    A_TL_Y = tl_fsm.A_TL_Y
    TL_MARGIN = tl_fsm.TL_MARGIN
    TL_SIG_OFF = tl_fsm.TL_SIG_OFF
    RTOR_PAUSE_S = tl_fsm.RTOR_PAUSE_S
    RTOR_CROSS_CHECK_S = tl_fsm.RTOR_CROSS_CHECK_S
    RTOR_PED_RED_PAUSE_S = tl_fsm.RTOR_PED_RED_PAUSE_S
    RTOR_PED_RED_CROSS_CHECK_S = tl_fsm.RTOR_PED_RED_CROSS_CHECK_S

    def __init__(self, cruise=10.0, commands=(), occlusion_limit=True, nav_dist=None):
        self.cruise, self.commands, self.occlusion_limit = cruise, list(commands), occlusion_limit
        # R7: coarse turn-by-turn distance per command, dead-reckoned with wheel odometry only.
        self.nav_dist = dict(nav_dist or {})
        self.nav_odo0 = 0.0
        self.jump_hist = deque(maxlen=3)
        self.line_hist = deque(maxlen=3)
        self.lane = LaneDetector()
        self.tracker, self.peds = Tracker(), PedTracker()
        self.side, self.n_frame, self.cutin = Tracker(), 0, None
        self.pid = PID(0.8, 0.1, 0.05)
        self.state = "CRUISE"
        self.stop_d = self.cw_d = self.occ_d = None
        self.occ_miss = 0
        self.occ_bh = deque(maxlen=8)
        self.occ_gh = deque(maxlen=4)
        self.occ_hist = deque(maxlen=5)
        self.gm, self.steer_prev, self.odo, self.t_run = GroundMotion(), 0.0, 0.0, 0.0
        self.pkf, self.pitch_est = PitchKF(hz=C.OPTS["pitch_kf_hz"], dt=C.DT), None
        self.bgp = BackgroundProfile()
        self.alt, self.box_hist, self.box = False, deque(maxlen=5), None
        self.box_occ = (1.0, 0.0, 0)
        self.t_stopped, self.clear_n, self.departed, self.s5 = 0.0, 0, False, (0, 0)
        self.dbg = {}
        self.dbg_r25 = {}
        self._b_ema, self._vis_ema, self._adapt_risk, self._scene_luma = None, None, 0.0, 128.0
        self._lh_filt_e, self._lh_filt_psi, self._lh_filt_t = None, None, -1e9
        self._last_brk_t, self._last_thr_t = -1e9, -1e9
        self._stop_dock_d, self._stop_dock_age = None, 0.0
        self._stop_dwell_odo, self._stop_dwell_t = -1e9, -1e9
        self._tl_red_l_launch_odo = -1e9
        self._tl_red_r_launch_odo = -1e9
        self._wp_r_exit_odo = -1e9
        self._wp_r_exit_td = -90.0
        self._wp_prev_cmd = None
        self._wp_prev_td = 0.0
        self._wp_wide_jx_l = False
        self._prev_ped_info = ()
        self._left_bgr = None
        self._right_bgr = None
        self._rtor_left_mon = None
        self._dwell_side_mon = None
        self._lead_real_id = None
        self._lead_real_hits = 0
        self._v_pid_ema = None
        self._vtgt_smooth = None
        self._assist_ema = 0.0

    def set_side_frames(self, left_bgr=None, right_bgr=None):
        """Supply pure-vision side camera BGR frames (left cross-traffic / right 118deg wide door) without
        altering the R1-whitelisted Controller.step(img, v, dt, side) signature."""
        self._left_bgr = left_bgr
        self._right_bgr = right_bgr

    def needs_rtor_left_cam(self):
        """True when Korean RTOR is approaching or holding for left cross-traffic check (0 ms overhead otherwise)."""
        return tl_fsm.needs_rtor_left_cam(self)

    def sync_external_accel(self, accel, held=False):
        """Synchronize longitudinal PID anti-windup and jerk-limiter state when external stop manager holds accel."""
        self.pid.i = 0.0
        if held:
            self._accel_prev = 0.0
            self._v_pid_ema = 0.0
            self._vtgt_smooth = 0.0
            self._stop_dwell_odo = self.odo
            self._stop_dwell_t = float(getattr(self, "t_run", 0.0))
            self._stop_dock_d = None
            self._stop_dock_age = 0.0
        else:
            self._accel_prev = float(accel)

    # -----------------------------------------------------------------------
    # Delegating submodule methods (preserving full unit-test & caller API)
    # -----------------------------------------------------------------------

    def _update_adaptive_safety(self, img, dt):
        return longitudinal_acc.update_adaptive_safety(self, img, dt)

    def _yellow_rule(self, img, center, jkap, out_center=None):
        return lateral_guard.yellow_rule(self, img, center, jkap, out_center=out_center)

    def stop_lane_ok(self):
        return stop_dock.stop_lane_ok(self, yel_n_thr=YEL_N)

    def _depart_logic(self, side, dt):
        return stop_dock.depart_logic(self, side, dt)

    def _stopgo_depart(self, dt, side=None):
        return stop_dock.stopgo_depart(self, dt, side=side)

    def _yolo_now(self):
        """HYBRID: (ego-lane vehicles, corridor-frame persons) of YOLO11n on current frame."""
        if getattr(self, "_yolo_dets", None) is None:
            img, center, y_h = getattr(self, "_frame", (None, None, C.CY))
            if img is None:
                return [], []
            c = np.asarray(center, float) if center is not None else np.zeros(3)
            v_d, p_d, _ = dl_detector.detect_all(img, c, y_h, None)
            self._yolo_dets = (v_d, [dict(q, Y=q["Y"] - float(np.polyval(c, q["Z"]))) for q in p_d])
        return list(self._yolo_dets[0]), list(self._yolo_dets[1])

    def _lead_yolo_gate(self, lead, img, center, y_h, v=5.0):
        return longitudinal_acc.lead_yolo_gate(self, lead, img, center, y_h, v=v)

    def _update_stop_dock_state(self, prev_sf, prev_sr, v, dt):
        return stop_dock.update_stop_dock_state(self, prev_sf, prev_sr, v, dt)

    def _crosswalk_ped_present(self):
        return tl_fsm.crosswalk_ped_present(self.peds.confirmed(), getattr(self, "_prev_ped_info", ()))

    def _sync_tl_dbg(self, st):
        return tl_fsm.sync_tl_dbg(self.dbg_r25, st)

    def _tl_logic(self, img, v, dt, center, y_h, left_bgr=None):
        return tl_fsm.step_tl_fsm(
            self,
            img,
            v,
            dt,
            center,
            y_h,
            detect_stop_line_fn=detect_stop_line,
            detect_tl_fn=detect_tl,
            left_bgr=left_bgr,
        )

    def _stop_logic(self, img, v, dt, center, y_h):
        return stop_dock.stop_logic(
            self,
            img,
            v,
            dt,
            center,
            y_h,
            detect_sign_fn=detect_sign,
            detect_stop_line_fn=detect_stop_line,
        )

    def _blend_line(self, z):
        return stop_dock.blend_line(self, z)

    def _nav_expect(self):
        return stop_dock.nav_expect(self)

    def _gate_line(self, line):
        return stop_dock.gate_line(self, line)

    def _hold_right(self, margin):
        return lateral_guard.hold_right(self, margin)

    def _on_sidewalk(self, t):
        """R16 ped_far_gate: still track more than SIDEWALK_M beyond the lane's right line."""
        f = self.lane.fits[1] if getattr(self.lane, "pair_w", None) is not None else None
        if f is None or abs(t.dY) > 0.3 or t.Z <= 0.0:
            return False
        return t.Y < float(np.polyval(f, max(t.Z, 6.0))) - SIDEWALK_M

    def _ped_conflict(self, t, v):
        return longitudinal_acc.ped_conflict(self, t, v)

    def _side_vehicles(self, occ, center, v, dt, res=None):
        return longitudinal_acc.side_vehicles(self, occ, center, v, dt, res=res)

    def _in_cw_zone(self, t):
        """Crosswalk caution zone: 1 m before to 5 m past zebra, |Y| <= 8.5 m."""
        if not C.OPTS["cw_zone"] or self.cw_d is None:
            return False
        return self.cw_d - 1.0 <= t.Z <= self.cw_d + 5.0 and abs(t.Y) <= 8.5

    def _near_clear(self, fs, center, y_h, z0=5.4, z1=8.0, frac=0.08):
        """R6: positive evidence that the ego lane just beyond blind distance is road-coloured."""
        if fs is None or center is None:
            return False
        shift = int(round(y_h - C.CY))
        r1 = int(ground_to_pixel(z0, float(np.polyval(center, z0)))[1]) + shift
        r0 = int(ground_to_pixel(z1, float(np.polyval(center, z1)))[1]) + shift
        lane = fs["lane"][r0:r1]
        if lane.sum() < 100:
            return False
        self.near_frac = float((fs["diff"][r0:r1] & lane).sum()) / float(lane.sum())
        return self.near_frac < frac

    def _ufld_step(self, img, center, conf):
        """R24 lane_model='ufld': periodic UFLDv2 ego lane pair replacement."""
        if not hasattr(self, "_ufld"):
            from ..perception.ufld import UFLD

            self._ufld, self._ufld_n = UFLD(), -1
        self._ufld_n += 1
        if self._ufld_n % max(int(C.OPTS.get("ufld_every", 3)), 1):
            return center, conf
        from ..perception.ufld import ufld_gate

        c = ufld_gate(*self._ufld.fits(img))
        if c is None:
            return center, conf
        self.lane.center, self.lane.conf = c, 1.0
        return c, 1.0

    def _freespace(self, img, steer, v=0.0, dt=C.DT, center=None, conf=0.0):
        return lateral_guard.freespace_step(self, img, steer, v=v, dt=dt, center=center, conf=conf)

    def _fs_lane(self, img, m, k, steer, v, dt, center, conf, on, jst, states, fc, fy, t):
        return lateral_guard.fs_lane_step(self, img, m, k, steer, v, dt, center, conf, on, jst, states, fc, fy, t)

    def _post_stop(self, v, dt):
        return longitudinal_acc.post_stop_cap(self, v, dt)

    def _vision_hint(self, v, prev_dbg, conf):
        """R33 nav_hints=False: vision-only intersection detection + turn-by-turn command queue."""
        from ..perception.junction_detect import JunctionDetector

        if getattr(self, "_jd", None) is None:
            self._jd = JunctionDetector()
        d10 = next((prev_dbg.get(k) for k in ("fs_dr10", "lr_d10", "fs_dr10c") if prev_dbg.get(k) is not None), None)
        comp = None
        if C.OPTS.get("nh_lc_comp"):
            from ..perception.junction_detect import LcComp

            if getattr(self, "_lcc", None) is None:
                self._lcc = LcComp()
            lc = getattr(self, "lc", None)
            comp = self._lcc.step(
                None if lc is None else lc.state,
                0.0 if lc is None else lc.shift(self.odo),
                getattr(self, "jpsi", None),
                getattr(getattr(self, "jn", None), "state", "LANE"),
            )
        on, rise = self._jd.step(v, d10, conf, comp)
        if comp is not None:
            self.dbg_r25.update(
                nh_d10c=None if self._jd.d10c is None else round(self._jd.d10c, 2),
                nh_dpsi=round(math.degrees(comp["dpsi"]), 1),
                nh_lat=round(comp["lat"], 2),
            )
        q = getattr(self, "nav", None)
        if q is None:
            self.dbg_r25.update(nh_on=int(on), nh_rise=int(rise))
            return None, None
        turn, lc_h, dbg = q.step(self.odo, rise, on)
        self.dbg_r25.update(nh_on=int(on), nh_rise=int(rise), **dbg)
        return turn, lc_h

    def _lat_filter(self, img, center, conf, v, dt, jst):
        return lateral_guard.lat_filter_step(self, img, center, conf, v, dt, jst)

    def _wp_head_step(self, img, v, dt, prev_dbg, conf):
        """M5/M6 command-conditioned waypoint head + weather/night-invariant aux_seg + speed-invariant pure pursuit."""
        mode = C.OPTS.get("wp_head", "off")
        if mode not in ("shadow", "active"):
            return None
        if getattr(self, "_wp", None) is None:
            from ..perception.wphead import WPHeadONNX

            self._wp = WPHeadONNX(C.OPTS.get("wp_head_model"), int(C.OPTS.get("wp_head_threads", 2)))
            self._wp_k, self._wp_last, self._wp_tstop = 0, None, 0.0
        if v < 0.3:
            self._wp_tstop = min(30.0, self._wp_tstop + dt)
        else:
            self._wp_tstop = 0.0
        cmd = "S"
        wp_nav = getattr(self, "wp_nav", None)
        if wp_nav is not None:
            from ..perception.junction_detect import JunctionDetector

            if getattr(self, "_jd", None) is None:
                self._jd = JunctionDetector()
            has_aux = bool(getattr(self._wp, "has_aux_seg", False)) or (
                self._wp_last is not None and self._wp_last.get("aux_seg") is not None
            )
            d10 = next(
                (prev_dbg.get(k) for k in ("fs_dr10_aux", "fs_dr10", "lr_d10", "fs_dr10c") if prev_dbg.get(k) is not None),
                None,
            )
            if d10 is None and not has_aux:
                from ..perception import freespace as FS

                d10 = FS.d_right(FS.road_mask(img), 0.0, X=10.0)
                self.dbg_r25["fs_dr10c"] = d10
            eff_conf = prev_dbg["aux_lane_conf"] if prev_dbg.get("aux_lane_conf") is not None else conf
            on, _ = self._jd.step(v, d10, eff_conf, None)
            self.dbg_r25["nh_on"] = int(on)
            cmd = wp_nav.step(
                on,
                dt=dt,
                turning=(abs(self.steer_prev) > 0.08),
                v=v,
                odo=self.odo,
                steer=self.steer_prev,
                wheelbase=C.WHEELBASE,
            )
        else:
            nt = getattr(self, "nav_turn", None)
            if isinstance(nt, dict) and nt.get("kind"):
                cmd = nt["kind"][0].upper()
            elif getattr(self, "nav", None) is not None and getattr(self.nav, "active", None) is not None:
                cmd = self.nav.active["kind"][0].upper()
        k = self._wp_k
        self._wp_k += 1
        every = max(1, int(C.OPTS.get("wp_head_every", 2)))
        if self._wp_last is None or k % every == 0:
            from ..perception.wphead import aux_seg_drivable_mask, aux_seg_lane_conf, wp_pure_pursuit

            out = self._wp(img, v, cmd=cmd, t_stop=self._wp_tstop)
            # In FSD mode, keep lookahead floor >= wp_ld_min_fsd (5.0m) so slow night/RTOR turns never over-cut inside!
            if C.OPTS.get("fsd_smooth"):
                wp_st = wp_pure_pursuit(out["mu"], v, ld_min=float(C.OPTS.get("wp_ld_min_fsd", 5.0)))
            else:
                wp_st = wp_pure_pursuit(out["mu"], v)
            aux_seg = out.get("aux_seg")
            if aux_seg is None:
                aux_seg = out.get("seg")
            crop_top = float(out.get("crop_top", 0.45))
            d10_aux = d8_aux = aux_lconf = driv_mask = None
            if aux_seg is not None:
                from ..perception import freespace as FS

                driv_thr = float(C.OPTS.get("aux_seg_drivable_thr", 0.50))
                driv_mask = aux_seg_drivable_mask(aux_seg, img_hw=img.shape[:2], crop_top=crop_top, thr=driv_thr)
                if driv_mask is not None:
                    d10_aux = FS.d_right(driv_mask, 0.0, X=10.0)
                    d8_aux = FS.d_right(driv_mask, 0.0, X=8.0)
                aux_lconf = aux_seg_lane_conf(aux_seg, img_hw=img.shape[:2], crop_top=crop_top)
                self.dbg_r25.update(
                    aux_seg_on=1,
                    fs_dr10_aux=d10_aux,
                    fs_dr8_aux=d8_aux,
                    fs_dr10=d10_aux,
                    aux_lane_conf=None if aux_lconf is None else round(aux_lconf, 3),
                )
            else:
                self.dbg_r25["aux_seg_on"] = 0
            self._wp_last = dict(
                steer=wp_st,
                mu=out["mu"],
                b=out["b"],
                lat=out.get("lat"),
                aux_seg=aux_seg,
                driv_mask=driv_mask,
                crop_top=crop_top,
                d10_aux=d10_aux,
                d8_aux=d8_aux,
                aux_lconf=aux_lconf,
                ms=out["ms"],
                cmd=cmd,
            )
            mu2, b2 = out["mu"][3], out["b"][3]
            self.dbg_r25.update(
                wp_mode=mode,
                wp_cmd=cmd,
                wp_steer=round(wp_st, 4),
                wp_x2s=round(float(mu2[0]), 2),
                wp_y2s=round(float(mu2[1]), 2),
                wp_b2s=round(float(b2[1]), 3),
                wp_ms=round(out["ms"], 2),
            )
            if out.get("lat") is not None:
                lt = out["lat"]
                self.dbg_r25.update(
                    lh_e=round(lt["e"], 3),
                    lh_sd=round(lt["sd_e"], 3),
                    lh_psi=round(lt["psi"], 4),
                    lh_W=round(lt["W"], 3),
                    lh_ms=0.0,
                )
        else:
            self.dbg_r25.update(wp_mode=mode, wp_cmd=cmd, wp_steer=round(self._wp_last["steer"], 4))
            if self._wp_last.get("aux_seg") is not None:
                self.dbg_r25.update(
                    aux_seg_on=1,
                    fs_dr10_aux=self._wp_last.get("d10_aux"),
                    fs_dr10=self._wp_last.get("d10_aux"),
                    aux_lane_conf=None if self._wp_last.get("aux_lconf") is None else round(self._wp_last["aux_lconf"], 3),
                )
        return self._wp_last["steer"]

    def _filter_lat_head(self, lh, v, dt, in_jx, wp_in_turn, d_right_near):
        return lateral_guard.filter_lat_head(self, lh, v, dt, in_jx, wp_in_turn, d_right_near)

    def _aux_corridor_guard(self, target_st, wp_last, in_jx, wp_in_turn, v, yl, lh_sd, wp_cmd="S"):
        return lateral_guard.aux_corridor_guard(self, target_st, wp_last, in_jx, wp_in_turn, v, yl, lh_sd, wp_cmd=wp_cmd)

    def _lat_head(self, img):
        """R35 lat_head=cnn: standalone learned camera-only lateral pose head (fallback when wp_head lacks lat)."""
        if getattr(self, "_lh", None) is None:
            from ..perception.lathead import LatHead, model_for

            path = C.OPTS.get("lat_head_model") or model_for(C.OPTS.get("lat_head_arch", "tiny"))
            self._lh, self._lh_k, self._lh_last = LatHead(path, int(C.OPTS.get("lat_head_threads", 1))), 0, None
        k = self._lh_k
        self._lh_k += 1
        if k % max(1, int(C.OPTS.get("lat_head_every", 1))) == 0:
            o = self._lh(img)
            o.update(r_e=float(C.OPTS.get("lat_head_r", 0.3)), r_psi=float(C.OPTS.get("lat_head_r_psi", 0.03)))
            self._lh_last = o
            self.dbg_r25.update(
                lh_e=round(o["e"], 3),
                lh_sd=round(o["sd_e"], 3),
                lh_psi=round(o["psi"], 4),
                lh_W=round(o["W"], 3),
                lh_ms=round(self._lh.ms, 2),
            )
            return o
        return None

    def _lat_ref(self, img, center, conf):
        return lateral_guard.lat_ref_step(self, img, center, conf)

    # -----------------------------------------------------------------------
    # Main control step (exact R1-whitelisted signature: img, v, dt, side)
    # -----------------------------------------------------------------------

    def step(self, img, v, dt=C.DT, side=None):
        tk = [time.perf_counter()]
        mir_side, left_from_side, _ = stop_dock.parse_side_input(side)
        left_bgr = left_from_side if left_from_side is not None else self._left_bgr

        nt = getattr(self, "nav_turn", None)
        jn = getattr(self, "jn", None)
        self.lane.asphalt_ok = (jn is None or jn.state == "LANE") and (nt is None or float(nt["d_m"]) > junction.ENTER_M)
        center, conf, bev = self.lane.detect(img, [t.box for t in self.tracker.tracks if t.confirmed])
        o = C.OPTS
        self._frame, self._yolo_dets = (img, center, C.CY), None
        ev = int(o.get("det_every", 1) or 1)
        self._det_k = getattr(self, "_det_k", -1) + 1
        self.det_reused = bool(
            ev > 1 and o["det_backend"] in ("yolo", "yolo11n") and self._det_k % ev != 0 and dl_detector.reuse_last(img)
        )
        prev_ctl_dbg = getattr(self, "dbg", None) or {}
        self._prev_ped_info = prev_ctl_dbg.get("ped_info") or ()
        prev_sf = prev_ctl_dbg.get("stop_front_det")
        prev_sr = prev_ctl_dbg.get("stop_right_det")
        prev_dbg, self.dbg_r25 = getattr(self, "dbg_r25", {}), {}

        if not o.get("nav_hints", True):
            self.nav_turn, self.nav_lc = self._vision_hint(v, prev_dbg, conf)
        if o.get("lane_model") == "ufld":
            center, conf = self._ufld_step(img, center, conf)
        elif o.get("lane_model") == "fit_ufld_veto":
            if not hasattr(self, "_veto"):
                from ..perception.ufld import UFLD, Veto

                self._veto = Veto(UFLD())
            center, conf = self._veto.step(img, center, conf, self.lane.pair_w, getattr(self, "t_run", 0.0))
            self.lane.center, self.lane.conf = center, conf
            vt = self._veto
            self.ufld_ms = vt.ms[-1] if vt.ms else None
            self.dbg_r25.update(veto_trig=vt.n_trig, veto_run=vt.n_run, veto_used=vt.n_used, veto_agree=vt.n_agree)
        if o.get("lat_odo_gate"):
            if not hasattr(self, "_lat_gate"):
                self._lat_gate = LatOdoGate()
            jst = getattr(getattr(self, "jn", None), "state", "LANE")
            if jst in ("HOLD", "TURN", "REACQ"):
                self._lat_gate.reset()
            else:
                center, conf = self._lat_gate.step(center, conf, v, self.steer_prev, dt)
                self.lane.center, self.lane.conf = center, conf
        tk.append(time.perf_counter())

        y_h = self.lane.y_h if o["online_yh"] else C.CY
        self.odo += v * dt
        self.t_run = getattr(self, "t_run", 0.0) + dt
        self._update_stop_dock_state(prev_sf, prev_sr, v, dt)
        if o["ped_ytrend"] or o["ped_static"] or o["occ_bear"]:
            ex, ey, ep = getattr(self, "pose", (0.0, 0.0, 0.0))
            self.pose = (
                ex + v * math.cos(ep) * dt,
                ey + v * math.sin(ep) * dt,
                ep + v * math.tan(self.steer_prev) / C.WHEELBASE * dt,
            )
        st_odo = self.steer_prev
        if o.get("odo_delay"):
            self.st_hist = getattr(self, "st_hist", [0.0] * 8)
            st_odo = self.st_hist[-1 - int(o["odo_delay"])]
        res = self.gm.update(img, v, st_odo, dt)[0] if o["mc"] else None
        if o["mc"]:
            self.pitch_est = self.pkf.step(self.gm.rel, self.gm.tau)
            if o["pitch_kf"]:
                y_h = C.CY - C.F * math.tan(self.pitch_est)
        tk.append(time.perf_counter())

        # Classical lateral stack (active when wp_head != 'active')
        if o.get("lane_change"):
            if not hasattr(self, "lc"):
                self.lc = lane_change.LaneChange()
            center, lc_reset = self.lc.update(
                getattr(self, "nav_lc", None),
                center,
                v,
                self.odo,
                hold=hasattr(self, "jn") and self.jn.state in ("TURN", "REACQ"),
            )
            if lc_reset:
                self.lane.fits, self.lane.hold_conf, self.lane.center = [None, None], [0.0, 0.0], None
        jkap = jv = None
        if o.get("junction"):
            if not hasattr(self, "jn"):
                self.jn, self.jpsi = junction.Junction(), 0.0
            self.jn.chain_path = bool(o.get("chain_path"))
            st = self.steer_prev
            slew = float(o.get("odo_steer_slew", 0.0))
            if slew > 0:
                self.odo_st = st = slew_step(getattr(self, "odo_st", st), st, slew, dt)
            self.jpsi += float(o.get("odo_yaw_gain", 1.0)) * v * math.tan(st) / C.WHEELBASE * dt
            jkap, jv = self.jn.update(
                getattr(self, "nav_turn", None),
                center,
                conf,
                self.jpsi,
                self.odo,
                lc=hasattr(self, "lc") and self.lc.state != "IDLE",
                lc_dpsi=self.lc.heading_offset(self.odo) if hasattr(self, "lc") else 0.0,
                pair_w=getattr(self.lane, "pair_w", None),
                check_w=bool(o.get("post_turn_w")),
            )
            hm = o.get("hold_right_m")
            if hm and jkap is not None and self.jn.state == "HOLD":
                jkap += self._hold_right(float(hm))
            raw_center = center
            if jkap is not None:
                center = junction.path_center(jkap)
                if not junction.lane_valid(self.lane.center, conf):
                    self.lane.fits, self.lane.hold_conf, self.lane.center = [None, None], [0.0, 0.0], None
        if o.get("yellow_rule") and o.get("junction") and hasattr(self, "jn"):
            center, yv = self._yellow_rule(img, raw_center if jkap is not None else center, jkap, center)
            if yv is not None:
                self.yel_v, jkap = yv, None
        fit_center = raw_center if jkap is not None else center
        if o.get("lat_ref") == "curb":
            center_lr = self._lat_ref(img, center, conf)
            center = center if o.get("lat_filter") else center_lr
        lf_st = lf_v = None
        if fit_center is not None:
            self.dbg_r25["est_fit"] = round(-float(np.polyval(fit_center, 0.0)), 3)
        if o.get("lat_filter"):
            jst = getattr(getattr(self, "jn", None), "state", "LANE")
            c_lf, lf_st, lf_v = self._lat_filter(img, fit_center, conf, v, dt, jst)
            if jkap is None:
                center = c_lf
        if o.get("lane_mem"):
            if not hasattr(self, "lmem"):
                self.lmem = pure_pursuit.LaneMemory(ld_min=float(o.get("lane_mem_ld_min", 11.0)))
                self.lmem.OUT_TAU = float(o.get("lane_mem_tau", self.lmem.OUT_TAU))
            self.lmem.PAIR_GATE = bool(o.get("lane_jump_w"))
            pw = getattr(self.lane, "pair_w", None)
            self.lmem.update(
                center if jkap is None else None,
                v,
                self.steer_prev,
                dt,
                pair_ok=pw is not None and junction.PAIR_W[0] <= pw <= junction.PAIR_W[1],
            )
            steer = self.lmem.steer(center, v, dt)
        else:
            steer = pure_pursuit.steer(center, v) if center is not None else 0.0
        if jkap is not None:
            steer = math.atan(C.WHEELBASE * jkap)
        elif lf_st is not None:
            steer = lf_st

        # WP-active steering + adaptive all-weather safety risk
        wp_st = self._wp_head_step(img, v, dt, prev_dbg, conf)
        adapt_risk = self._update_adaptive_safety(img, dt)
        cand_wp_yel = None
        cand_wp_prelc = None
        if wp_st is not None and o.get("wp_head") == "active":
            steer, cand_wp_yel, cand_wp_prelc = lateral_guard.compute_wp_active_steer(self, img, v, dt, wp_st)

        # Speed targets (cruise, adaptive weather, cornering, freespace, post-stop, bus stop, TL, crosswalk)
        cand = {"cruise": self.cruise}
        longitudinal_acc.compute_curve_speed_caps(self, steer, cand, cand_wp_yel, cand_wp_prelc, adapt_risk)
        if lf_v is not None:
            cand["lat_filter"] = lf_v
        if self.lane.center is not None:
            c = self.lane.center
            self.dbg_r25.update(
                th_lane=math.degrees(math.atan(float(np.polyval(np.polyder(c), 10.0)))),
                k_fit=2.0 * float(c[0]),
            )
        self.dbg_r25["k_odom"] = math.tan(getattr(self, "odo_st", self.steer_prev)) / C.WHEELBASE
        if o.get("freespace_guard"):
            steer, fs_v = self._freespace(img, steer, v, dt, center, conf)
            if fs_v is not None:
                cand["freespace"] = fs_v
        if o.get("post_stop_cap"):
            pv = self._post_stop(v, dt)
            if pv is not None:
                cand["post_stop"] = pv
        if o.get("wp_head") != "active":
            if jv is not None:
                cand["junction"] = jv
            if getattr(self, "yel_v", None) is not None:
                cand["yellow"] = self.yel_v
            if center is not None and abs(2 * center[0]) > 1e-4:
                cand["curve"] = math.sqrt(A_LAT / abs(2 * center[0]))
            if conf < 0.3:
                cand["lane_lost"] = 3.0

        sign = line = a_ff = None
        if self.commands and self.commands[0] == "stop_at_next_bus_stop" and self.state != "STOPPED":
            sign, line, a_ff = self._stop_logic(img, v, dt, center, y_h)
            if self.stop_d is not None:
                cand["stop"] = math.sqrt(2.0 * A_STOP * max(self.stop_d, 0.0))

        a_tl = None
        if o["tlight"]:
            if not hasattr(self, "tl"):
                self.tl = tl_fsm.init_tl_state(fsd=bool(o.get("fsd_smooth")))
            v_tl, a_tl = self._tl_logic(img, v, dt, center, y_h, left_bgr=left_bgr)
            if v_tl is not None:
                cand["tl"] = v_tl

        if self.state == "STOPPED":
            depart_side = side
            if depart_side is None and (self._left_bgr is not None or self._right_bgr is not None):
                depart_side = dict(mirror=mir_side, left=self._left_bgr, right=self._right_bgr)
            self._depart_logic(depart_side, dt)
        if self.state == "STOPPED":
            cand["stop"] = 0.0

        # Crosswalk tracking & gentle approach cap
        if self.cw_d is not None:
            self.cw_d -= v * dt
        if self.lane.cw_X is not None:
            self.cw_d = self.lane.cw_X
            self.cw_unseen = 0.0
        elif self.cw_d is not None and o.get("cw_unseen_release"):
            self.cw_unseen = getattr(self, "cw_unseen", 0.0) + dt
            if self.cw_d > CW_SEEN_X_MIN and self.cw_unseen >= CW_UNSEEN_S:
                self.cw_d = None
        v_cw_eff = 6.5 if o.get("fsd_smooth") else V_CW
        if self.cw_d is not None:
            if self.cw_d < -4.0:
                self.cw_d = None
            else:
                cand["crosswalk"] = math.sqrt(v_cw_eff ** 2 + 2.0 * A_CW * max(self.cw_d - 2.0, 0.0))

        # Object detection & multi-object tracking
        use_yolo = o["det_backend"] in ("yolo", "yolo11n")
        need_fs = (not use_yolo) or bool(o["lead_blind_hold"])
        fs = free_space(img, center, y_h) if (need_fs and center is not None) else None
        if fs is not None:
            fs["res"], fs["ds"] = res, self.gm.ds
            fs["veh_keep"] = [t.box for t in self.tracker.tracks if t.confirmed and t.hits >= 10]
            if o["sidewalk_roi"] and o["peds"]:
                P = self.bgp.update(img, center, y_h)
                add_profile_fg(fs, fg_mask(img, P, BackgroundProfile.band_image(center, y_h)))
        tk.append(time.perf_counter())

        if o["det_backend"] not in dl_detector.BACKENDS:
            raise ValueError(f"det_backend {o['det_backend']!r} not in {dl_detector.BACKENDS}")
        self._yolo_dets = None
        det_center = center if center is not None else np.zeros(3)
        if o.get("wp_head") == "active":
            wp_last = getattr(self, "_wp_last", None)
            if wp_last is not None and wp_last.get("mu") is not None:
                mu = np.asarray(wp_last["mu"], float)
                m_ok = np.isfinite(mu).all(axis=1) & (mu[:, 0] > 0.5)
                if m_ok.sum() >= 3 and float(mu[m_ok, 0].max()) >= 4.0:
                    xs = np.concatenate([[0.0], mu[m_ok, 0]])
                    ys = np.concatenate([[0.0], mu[m_ok, 1]])
                    try:
                        c_wp = np.polyfit(xs, ys, 2)
                        if np.isfinite(c_wp).all() and abs(c_wp[0]) < 0.08 and abs(c_wp[1]) < 0.8:
                            if o.get("fsd_smooth") and getattr(self, "_wp_det_center", None) is not None:
                                c_wp = 0.55 * self._wp_det_center + 0.45 * c_wp
                            det_center = c_wp
                            self._wp_det_center = c_wp
                    except Exception:
                        pass
            if det_center is center and getattr(self, "_wp_det_center", None) is not None and v < 0.5:
                det_center = self._wp_det_center

        if use_yolo:
            nflat = len(fs.get("flat", [])) if fs else 0
            dets, pdets, occ = dl_detector.detect_all(img, det_center, y_h, fs)
            c_ = np.asarray(det_center, float)
            self._yolo_dets = (dets, [dict(q, Y=q["Y"] - float(np.polyval(c_, q["Z"]))) for q in pdets])
            if not o["peds"]:
                pdets, occ = [], []
        else:
            y_k = (C.CY - C.F * math.tan(self.pitch_est)) if (o["pitch_kf_lp"] and self.pitch_est is not None) else y_h
            dets = detect_vehicles(img, center, y_k, fs)
            nflat = len(fs.get("flat", [])) if fs else 0
            pdets, occ = detect_peds_occluders(img, center, y_h, fs) if o["peds"] else ([], [])
            if y_k != y_h:
                for q in pdets:
                    x, y, w, h = q["box"]
                    if y + h - y_k > 0.5:
                        q["Z"] = C.F * C.CAM_H / (y + h - y_k)
                        q["Y"] = (C.CX - (x + w / 2)) * q["Z"] / C.F
        self.fs_dbg, self.pdets_raw = fs, list(pdets)
        self.n_frame += 1

        if o["cutin"]:
            side_cen = det_center if o.get("wp_head") == "active" else center
            occ = self._side_vehicles(occ, side_cen, v, dt, res if (fs is None) else fs.get("res"))
        tk.append(time.perf_counter())

        self.tracker.update(dets, dt, fs.get("flat", [])[:nflat] if fs else (), v, self._near_clear(fs, center, y_h))
        if o["lead_vstruct"] and not (use_yolo and o.get("yolo_clean")):
            for t in self.tracker.tracks:
                if t.misses == 0:
                    if not hasattr(t, "Vs"):
                        t.Vs = deque(maxlen=10)
                    q = vertical_structure(img, t.box)
                    if q is not None:
                        t.Vs.append(q)
                    if o["lead_res_hold"] and res is not None:
                        if not hasattr(t, "Rs"):
                            t.Rs = deque(maxlen=10)
                        t.Rs.append(residual_score(res, t.box))
        if o["lead_ped_supp"]:
            pts = [p for p in self.peds.confirmed() if p.misses <= VP_MISS]
            for t in self.tracker.tracks:
                near = t.box[1] + t.box[3] >= C.IMG_H - 2
                t.ped_like = getattr(t, "ped_like", False) or (
                    t.W_m < VP_W
                    and t.Z < VP_Z
                    and any(
                        (near or abs(p.Z - t.Z) < VP_DZ) and t.box[0] <= p.box[0] + p.box[2] / 2 <= t.box[0] + t.box[2]
                        for p in pts
                    )
                )
        lead = self.tracker.lead()
        if o.get("lead_yolo_gate"):
            lead = self._lead_yolo_gate(lead, img, center, y_h, v=v)

        if not use_yolo:
            vboxes = [t.box for t in self.tracker.tracks if t.confirmed and not getattr(t, "ped_like", False)]
            if o["cutin"]:
                for t in self.side.tracks:
                    if t.confirmed and getattr(t, "moving", False) and (t.misses <= 3 or (t.Z < CUT_COAST_Z and t.misses <= 40)):
                        bx, by, bw, bh = t.box
                        vboxes.append(t.box if t.misses <= 3 else (bx - bw // 2, by, 2 * bw, bh))
            pdets = [
                p
                for p in pdets
                if not any(
                    bx - 4 <= p["box"][0] + p["box"][2] / 2 <= bx + bw + 4
                    and by - 4 <= p["box"][1] + p["box"][3] <= by + bh + 6
                    for bx, by, bw, bh in vboxes
                )
            ]

        pflat = fs.get("flat", [])[nflat:] if fs else []
        ped_cen = det_center if o.get("wp_head") == "active" else center
        if o["ped_lane_frame"] and ped_cen is not None:
            pdets = [dict(p, Y=p["Y"] - float(np.polyval(ped_cen, p["Z"])), Ycam=p["Y"], cen=ped_cen) for p in pdets]
            pflat = [dict(f, Y=f["Y"] - float(np.polyval(ped_cen, f["Z"]))) for f in pflat]
        occ_near = self.occ_d is not None and self.occ_d < 15.0
        cw_near = self.cw_d is not None and -2.0 <= self.cw_d <= 20.0
        ped_fast = use_yolo and (occ_near or (bool(o.get("fsd_smooth")) and (adapt_risk >= 0.25 or cw_near)))
        self.peds.update(pdets, dt, v, pflat, keep=self._in_cw_zone, fast_confirm=ped_fast)
        longitudinal_acc.update_ped_history(self)

        if o["ped_ytrend"] or o["ped_static"]:
            for t in self.peds.tracks:
                if t.misses:
                    continue
                if not hasattr(t, "yh"):
                    t.yh = deque(maxlen=YT_N)
                ex, ey, ep = self.pose
                t.yh.append(
                    (
                        self.t_run,
                        self.odo,
                        ex + C.CAM_FWD * math.cos(ep),
                        ey + C.CAM_FWD * math.sin(ep),
                        ep + math.atan((C.CX - (t.box[0] + t.box[2] / 2)) / C.F),
                        t.Z,
                    )
                )
                t.yfit = None
                if o["ped_static"]:
                    t.st = _static_test(t.yh, ep, self.t_run)
                if o["ped_ytrend"] and len(t.yh) >= YT_MIN and t.yh[-1][0] - t.yh[0][0] >= YT_SPAN and t.yh[-1][1] - t.yh[0][1] >= YT_ODO:
                    a = np.array(t.yh, float)
                    tt = a[:, 0] - a[-1, 0]
                    c0, s0 = math.cos(ep), math.sin(ep)
                    cx = (a[:, 2] - a[-1, 2]) * c0 + (a[:, 3] - a[-1, 3]) * s0
                    cy = -(a[:, 2] - a[-1, 2]) * s0 + (a[:, 3] - a[-1, 3]) * c0
                    th = a[:, 4] - ep
                    sn, cs = np.sin(th), np.cos(th)
                    sol = np.linalg.lstsq(np.c_[sn, -cs, -cs * tt], sn * cx - cs * cy, rcond=None)[0]
                    t.yfit = float(sol[2]) if sol[0] > 1.0 else None
        tk.append(time.perf_counter())
        self.prof = dict(zip(("lane", "mc", "freespace", "blob", "track"), np.diff(tk) * 1000))

        # Occluder sight-distance filtering & speed cap
        if o["occ_phantom_rej"] and lead is not None:
            lx, ly, lw, lh = lead.box

            def _ov(b):
                bx, by, bw, bh = b
                ix = max(0, min(bx + bw, lx + lw + 4) - max(bx, lx - 4))
                iy = max(0, min(by + bh, ly + lh + 4) - max(by, ly - 4))
                return ix * iy / float(bw * bh)

            def _side(q):
                bx, by, bw, bh = q["box"]
                gap = max(lx - (bx + bw), bx - (lx + lw), 0)
                return q["Z"] is not None and q["Z"] >= lead.Z - OCC_SIDE_DZ and gap <= lw and by < ly + lh and by + bh > ly

            occ = [q for q in occ if _ov(q["box"]) < 0.3 and (q["Z"] is None or q["Z"] <= lead.Z + OCC_BEYOND_LEAD) and not _side(q)]
        if o["occ_res_gate"]:
            occ = [
                q
                for q in occ
                if not (q.get("par") is not None and q["par"] >= OCC_PAR_MIN and q.get("res") is not None and q["res"] < OCC_RES_MIN)
            ]
        if o["occ_vs1"]:
            occ = [q for q in occ if q["Z"] is None or q["Z"] <= OCC_HOLD_Z or _vs1(img, q["box"]) >= OCC_VS1_MIN]
        if o["occ_vs"]:
            occ = [q for q in occ if q["Z"] is None or q["Z"] <= OCC_HOLD_Z or (vertical_structure(img, q["box"]) or 0.0) >= OCC_VS_MIN]

        if self.occ_d is not None:
            self.occ_d -= v * dt
        self.occ_hist.append(1 if occ else 0)
        zs = [q["Z"] for q in occ if q["Z"] is not None] if (sum(self.occ_hist) >= 3 or self.occ_d is not None) else []
        if C.OPTS["occ_bear"]:
            ex, ey, ep = self.pose
            cam = (ex + C.CAM_FWD * math.cos(ep), ey + C.CAM_FWD * math.sin(ep), ep)
            spans = [
                (math.atan((C.CX - q["box"][0] - q["box"][2]) / C.F), math.atan((C.CX - q["box"][0]) / C.F))
                for q in occ
                if q["Z"] is not None and q["Z"] > OCC_HOLD_Z
            ]
            keep = []
            for z in zs:
                if z <= OCC_HOLD_Z:
                    keep.append(z)
                    continue
                qs = [q for q in occ if q["Z"] == z]
                th = cam[2] + math.atan((C.CX - qs[0]["box"][0] - qs[0]["box"][2] / 2) / C.F)
                pts = [(cam[0] + r * z * math.cos(th), cam[1] + r * z * math.sin(th)) for r in OCC_BR_R]
                n = 0
                for pc, sp in self.occ_bh:
                    ok = False
                    for px, py in pts:
                        dx, dy = px - pc[0], py - pc[1]
                        b = math.atan2(-dx * math.sin(pc[2]) + dy * math.cos(pc[2]), dx * math.cos(pc[2]) + dy * math.sin(pc[2]))
                        if any(lo - OCC_BR_PAD <= b <= hi + OCC_BR_PAD for lo, hi in sp):
                            ok = True
                            break
                    n += ok
                if n >= OCC_BR_N:
                    keep.append(z)
            self.occ_bh.append((cam, spans))
            zs = keep
            occ_keep = bool(zs) or any(q["Z"] is None for q in occ)
        elif C.OPTS["occ_far_consist"]:
            g_now = [z + self.odo for z in (q["Z"] for q in occ) if z is not None]
            zs = [
                z
                for z in zs
                if z <= OCC_HOLD_Z
                or sum(any(abs(z + self.odo - g) < max(OCC_CONS_DZ, OCC_CONS_REL * z) for g in gs) for gs in self.occ_gh) >= OCC_CONS_N
            ]
            self.occ_gh.append(g_now)
            occ_keep = bool(zs) or any(q["Z"] is None for q in occ)
        else:
            occ_keep = bool(occ)
        if zs and C.OPTS["occ_hold"] and self.occ_d is not None and min(zs) > self.occ_d + 3.0 and self.occ_d < OCC_HOLD_Z:
            self.occ_miss = 0
        elif zs:
            self.occ_d = min(zs) if not (C.OPTS["occ_mono"] and self.occ_d is not None) else min(self.occ_d, min(zs))
            self.occ_miss = 0
        elif occ_keep and self.occ_d is not None:
            self.occ_miss = 0
        elif not (o["occ_vs"] and v < OCC_STAND_V):
            self.occ_miss += 1
        if self.occ_miss == 0 and occ:
            q0 = min(occ, key=lambda q: 0.0 if q["Z"] is None else q["Z"])
            self.occ_box, self.occ_yin = q0["box"], q0.get("Y_in")
        far_or_flaky = (self.occ_d is not None and self.occ_d > OCC_HOLD_Z) or not C.OPTS["occ_hold"]
        miss_lim = OCC_FAR_MISS if C.OPTS["occ_far_consist"] and self.occ_d is not None and self.occ_d > OCC_HOLD_Z else 20
        if C.OPTS["occ_bear_release"] and self.occ_d is not None:
            bx, by, bw, bh = getattr(self, "occ_box", (0, 0, C.IMG_W, 0))
            edge = bx <= OCC_EDGE_PX or bx + bw >= C.IMG_W - OCC_EDGE_PX
            if (edge and self.occ_miss >= OCC_EDGE_MISS) or (not edge and self.occ_miss > miss_lim) or self.occ_d < -(OCC_PASS_M + OCC_PASS_CAP):
                self.occ_d = None
        elif self.occ_d is not None and ((self.occ_miss > miss_lim and far_or_flaky) or self.occ_d < (-OCC_PASS_M if C.OPTS["occ_hold"] else -1.0)):
            self.occ_d = None
        if self.occlusion_limit and self.occ_d is not None:
            yin = getattr(self, "occ_yin", None)
            if o.get("fsd_smooth"):
                if self.occ_d <= 22.0 and yin is not None and -2.65 <= yin <= -0.35:
                    v_occ = 4.9 - 0.7 * adapt_risk
                    cand["occlusion"] = max(v_occ, math.sqrt(v_occ ** 2 + 2.0 * 1.0 * max(self.occ_d - 10.0, 0.0)))
            else:
                cand["occlusion"] = math.sqrt(2.0 * A_OCC * max(self.occ_d, D_OCC_MIN))
                if o["occ_vcap"] and self.occ_d <= OCC_VCAP_Z and yin is not None and abs(yin) <= OCC_VCAP_Y:
                    cand["occlusion"] = min(cand["occlusion"], occ_vcap())

        # Pedestrians + ACC + Tesla FSD v15 longitudinal shaping
        a_ped, ped_info = longitudinal_acc.evaluate_pedestrians(self, img, v, dt, use_yolo, adapt_risk, cand)
        accel, src, v_tgt, a_acc, lead, brake_src = longitudinal_acc.evaluate_acc_and_longitudinal(
            self, v, dt, cand, a_ff, a_tl, a_ped, ped_info, lead, adapt_risk, v_cw_eff
        )

        self.steer_prev = steer
        if o.get("odo_delay"):
            self.st_hist = (getattr(self, "st_hist", [0.0] * 8) + [steer])[-8:]
        yolo_viz = dl_detector.viz_all(img, det_center, y_h) if use_yolo else []
        wp_mu = (getattr(self, "_wp_last", None) or {}).get("mu")
        tl_dbg = dict(self.tl, hist=None, ped_hist=None) if o["tlight"] else None
        cross_boxes = list((self.tl or {}).get("cross_veh_boxes") or ()) if o["tlight"] else []
        self.dbg = dict(
            res=res,
            center=center,
            conf=conf,
            bev=bev,
            sign=sign,
            line=line,
            v_tgt=v_tgt,
            state=self.state,
            stop_d=self.stop_d,
            steer=steer,
            y_h=y_h,
            dets=dets,
            lead=lead,
            a_acc=a_acc,
            brake_src=brake_src,
            pdets=pdets,
            occ=occ,
            ped_info=ped_info,
            yolo_viz=yolo_viz,
            wp_mu=wp_mu,
            wp_b_eff=self.dbg_r25.get("wp_b_eff"),
            vis_risk=self.dbg_r25.get("vis_risk", 0.0),
            adapt_risk=self.dbg_r25.get("adapt_risk", 0.0),
            aux_seg_on=self.dbg_r25.get("aux_seg_on", 0),
            cw_d=self.cw_d,
            occ_d=self.occ_d,
            vp_raw=self.lane.vp_raw,
            pitch_est=self.pitch_est,
            alt=self.alt,
            box=self.box,
            v_src=min(cand, key=cand.get),
            accel_src=src,
            junction=self.jn.state if hasattr(self, "jn") else None,
            lane_change=self.lc.state if hasattr(self, "lc") else None,
            tl=tl_dbg,
            rtor_cross_boxes=cross_boxes,
        )
        return steer, accel
