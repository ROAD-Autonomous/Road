"""R8-28: every CARLA-vs-sim convention difference in ONE place (CARLA 미검증: checked against the 0.9.15 Python API
docs and the real carla==0.9.15 wheel's signatures on the box, never against a running CARLA server).
Checklist with the reasoning: docs/CARLA_RUN.md "어댑터 위험 체크리스트". Sim values come from road_vision/config.py."""
import json, math, os
from road_vision import config as C

# --- connection / world -------------------------------------------------------------------------------------------
HOST, PORT = "127.0.0.1", 2000
TIMEOUT_S = 60.0              # client.set_timeout (s); load_world of Town10HD_Opt can take tens of seconds
TM_PORT = 8000                # TrafficManager default port; must be put in sync mode whenever world is synchronous
MAP = "Town10HD_Opt"
SERVER_VERSION = "0.9.15"     # client wheel and server must match

# --- time: sim DT = CARLA fixed_delta_seconds, synchronous mode, 1 control per tick --------------------------------
FIXED_DT = C.DT               # 0.05 s = 20 Hz, same as the sim camera/controller period
SENSOR_TICK = "0.0"           # 0.0 = one image every world tick in sync mode (0.05 risks float-accumulation skips)
FRAME_TIMEOUT_S = 2.0         # wait for the image of the ticked frame at most this long (wall clock), then fail loudly

# --- camera (pinhole, square pixels, principal point at image centre in both) ---------------------------------------
IMG_W, IMG_H = C.IMG_W, C.IMG_H                              # 640 x 360
HFOV_DEG = math.degrees(2.0 * math.atan((C.IMG_W / 2.0) / C.F))   # CARLA "fov" is horizontal: f = W / (2 tan(FOV/2))
CAM_H = C.CAM_H               # m above ground; CARLA mount z is relative to the actor origin (see adapter.camera_mount)
CAM_PITCH_DEG = 0.0           # nominal mount pitch (sim pitch 0 -> horizon at CY)
PITCH_SIGN_SIM_TO_CARLA = -1.0   # sim pitch + = nose DOWN (sim/world.py); CARLA Rotation.pitch + = nose UP

# --- coordinates: CARLA left-handed x fwd, y right, z up, metres, yaw degrees (+ = clockwise seen from above) ------
LATERAL_SIGN_SIM_TO_CARLA = -1.0  # sim/road d is LEFT +; CARLA y / right vector is RIGHT +

# --- control ------------------------------------------------------------------------------------------------------
STEER_SIGN_SIM_TO_CARLA = -1.0    # sim steer rad LEFT +; CARLA VehicleControl.steer RIGHT +, normalised [-1, 1]
MAX_STEER_DEG_DEFAULT = 35.0      # fallback only; run uses vehicle.get_physics_control().wheels[0].max_steer_angle (deg)
A_THR_MAX = 1.5                   # m/s^2 at throttle 1.0 (sim Bus accel clip)   ESTIMATE, not measured in CARLA
A_BRK_MAX = 5.0                   # m/s^2 at brake 1.0 (sim BUS_A_MAX)            ESTIMATE, not measured in CARLA
COAST_BAND = 0.1                  # m/s^2: |accel| below this -> neither pedal
HOLD_V = 0.05                     # m/s: below this with accel <= 0 -> full brake (hold still)

# --- speed: sim bus.v = signed forward speed; CARLA get_velocity() = world-frame vector (m/s) -> norm --------------
EGO_BP = ("vehicle.mitsubishi.fusorosa", "vehicle.carlamotors.carlacola")

# --- R8-28b calibration overrides (eval/carla_calib.py writes reports/carla/calib.json; absent file -> defaults) ----
# Pedal maps: piecewise-linear [pedal, accel m/s^2] tables, accel increasing; default = the linear estimates above.
THR_MAP = [[0.0, 0.0], [1.0, A_THR_MAX]]
BRK_MAP = [[0.0, 0.0], [1.0, A_BRK_MAX]]
WHEELBASE_EFF = None          # m; None -> sim WHEELBASE (planner curvature kappa = tan(delta)/L_sim is re-mapped to CARLA)
CARLA_OPTS = dict(            # R12: planner OPTS overrides applied to CARLA rows only (see R12.md, R14 in reports/R14.md)
    junction=True,               # R14: junction hold / turn on the nav turn hint (only rows with a route hint: route_ppt*)
    lane_change=True,            # R14-5: lane change on the nav lane-change hint (route rows; R14 laptop route_ppt missed
                                 #   the left-turn lane at s 141-152: GT lat -3.5 m)
    lane_band=True,              # R14: lane-line fit must lie in its side band (curb / crossing-road edges rejected)
    lane_ridge=True,             # R14: lane pixels must be a narrow bright ridge (curb steps rejected)
    # R14-6: lane_mem_ld_min 10.5 reverted (CARLA a04d932 route_ppt mean lat 2.34 m vs 1.79 m; same junction failure,
    #   so not a clean A/B) -> planner default 11.0; set lane_mem_ld_min here again for a later A/B
    tl_ff_min_v=0.5,             # R14-6: no traffic-light feed-forward below 0.5 m/s (stop-hold deadlock)
    ped_behind_gate=True,        # R14-6: no ped conflict for tracks behind the bus front beside the corridor
    yellow_rule=True,            # R15: CARLA R15 route_ppt t 40 s: after the left turn the yellow centre line was on the
                                 #   bus's RIGHT (oncoming lane) -> centre = yellow line - LANE_W/2 for 60 m after a turn
    static_contact=True,         # R17 scorer: static-mesh contact (curb / planter) counted as a collision
    hold_right_m=0.5,            # R17: junction HOLD keeps >= 0.5 m from the bus's right side to the right line fit (vision)
    lane_jump_w=True,            # R17: lane-memory jump guard accepts a jumped fit only from a 2.8-3.9 m line pair
    lane_asphalt=False,          # R20 on; R22 off (R22b asphalt-only ppt t13 est -2.84 at conf 1 -> died 36.7 s; A/B --opt lane_asphalt=True)
    chain_path=True,             # R22: chained turns = one odometry-frame path (route9 first left + right 10.5 m later)
    odo_steer_slew=2.78,         # R24: 2.5 /s in carla_steer units x 1.112 rad (steer_rad/carla_steer, 18 logs); leave-one-out
                                 #   over 18 r20-r23c logs picks 2.5 in every fold (R15.md 13). lane_model stays "fit": UFLDv2
                                 #   failed the offline criteria (R24)
    odo_yaw_gain=0.946,          # R22: CARLA odometry yaw over-reads GT yaw 1.057x at |steer| 0.3-0.5 rad (r20/r22/r22b
                                 #   frames.csv, jpsi_deg vs gt_yaw_deg, offline calibration; GT never used while driving)
    lat_odo_gate=False,          # R20 on; R24 off (ppt HOLD lane-change drift: gate on 5/5 runs, off 0/2; R23 brief)
    post_turn_w=True,            # R16: CARLA R16 route_ppt t 31-36 s: curb white line + sidewalk edge taken as the exit lane
    ped_far_gate=True,           # R15: R15 route_ppt t 2.5-4.5 s braked to 0.02 m/s for a track at Y +6.3 m, dY -0.94
    tl_noev_s=3.0,               # R15: a04d932 route9 held a tl stop ~1400 s with no light in view -> release after 3 s
    tl_hold_max_s=60.0,          #   without red/yellow evidence, and any tl stop hold after 60 s
    occ_ff_skip=True,            # R14: a gated occluder feed-forward is skipped, not 0.0 (0.0 capped accel at 0 above 2.45 m/s
)                                #   while any occluder was held: CARLA R13 route_ppt coasting 2.4-2.9 m/s t 5.5-14 s); sim: R7-6
CAM_FWD_MEASURED = True       # R11: planner C.CAM_FWD = measured camera x - rear axle x on the CARLA bus (not the sim 8.6 m)
ORIGIN_H = None               # m, vehicle origin height above ground; None -> from bbox (centre z - extent z)
CALIB_PATH = os.environ.get("ROAD_CARLA_CALIB", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                              "reports", "carla", "calib.json"))
CALIB_APPLIED = {}

# R11: brake table sanity = CARLA-based, not a road-tyre limit. The R9a calib measured 16.336 m/s^2 at brake 1.0 on the
# CARLA fusorosa (reports/carla_laptop/r9a/calib.json); the old (2, 12) range came from mu*g of real asphalt and marked
# that table WARN, so the adapter kept the linear 5 m/s^2 guess and every brake command was ~3x too strong in CARLA.
# Upper 20.0 = measured 16.3 + ~20 % margin; lower 2.0 = a brake that cannot reach 2 m/s^2 at full pedal is broken.
BRK_MAX_SANE = (2.0, 20.0)

def brk_revalidate(key, table):
    """calib.json written before R11 has brk_map WARN only because of the old 12 m/s^2 cap: re-check it here."""
    if key != "brk_map" or not isinstance(table, list) or len(table) < 3:
        return False
    acc = [float(a) for _, a in table]
    return all(b > a for a, b in zip(acc, acc[1:])) and BRK_MAX_SANE[0] <= acc[-1] <= BRK_MAX_SANE[1]

def apply_calib(path=None):
    """Load calib.json and override only the measurements whose status is PASS. Returns {name: value} applied."""
    g = globals()
    g.update(THR_MAP=[[0.0, 0.0], [1.0, A_THR_MAX]], BRK_MAP=[[0.0, 0.0], [1.0, A_BRK_MAX]], WHEELBASE_EFF=None, ORIGIN_H=None)
    path = path or CALIB_PATH
    applied = {}
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))
        for key, name in (("thr_map", "THR_MAP"), ("brk_map", "BRK_MAP"), ("wheelbase_eff", "WHEELBASE_EFF"), ("origin_h", "ORIGIN_H")):
            m = d.get(key)
            if isinstance(m, dict) and m.get("value") is not None and (m.get("status") == "PASS" or brk_revalidate(key, m["value"])):
                g[name] = m["value"]; applied[name] = m["value"]
    g["CALIB_APPLIED"] = applied
    return applied

apply_calib()
