"""Camera calibration known to the controller (intrinsics + mount). Not ground truth of the scene."""
import math
IMG_W, IMG_H = 640, 360
F = (IMG_W / 2) / math.tan(math.radians(45.0))   # px, from 90 deg HFOV
CX, CY = IMG_W / 2, IMG_H / 2                     # pitch 0 -> horizon row y_h = CY
CAM_H = 3.0                                      # m
WHEELBASE = 6.0                                  # m, ESTIMATE
CAM_FWD = 8.6                                    # m, rear axle -> camera/front bumper, ESTIMATE
LANE_W = 3.5                                     # m, standard lane width (road design rule, not map)
DT = 0.05                                        # s, 20 Hz camera
USE_ONLINE_YH = False                            # R3: VP-based y_h only if it beats fixed y_h (it did not, see TECH_NOTES)
# Near blind distance: ground at the bottom image row. Z_blind = f*H / (IMG_H - CY) at pitch 0 (5.33 m);
# 5.44 m with the camera pitched 0.5 deg nose-up (worst case of the +-0.5 deg oscillation).
BLIND_Z = 5.44                                   # m, from camera (= front bumper)
BUS_HALF_W = 1.25                                # m, bus width 2.5 m (estimate)
CORRIDOR_HALF = BUS_HALF_W + 0.5                 # m, + 0.5 m margin
CAR_W_PRIOR, CAR_W_SIGMA = 1.8, 0.15             # m, car width prior (estimate) for range fusion
YB_SIGMA_PX = 2.2                                # px, row error: pitch +-0.5 deg (~2 px rms) + 1 px quantisation
# R4 detection/ablation switches (defaults = R4 configuration). Evaluator may override per run.
OPTS = dict(
    mc=True,            # motion-compensated IPM differencing: blob must show ground-plane residual (upright/moving)
    row_filter=False,   # R3 tree-shadow row filter (replaced by mc)
    lit=False,          # R3 "bright or coloured" check (replaced by mc)
    stopbox_excl=True,  # pixels of the detected blue bus-stop box are not obstacle candidates
    sidewalk_roi=True,  # pedestrian ROI incl. sidewalks on a lateral background profile
    cw_zone=True,       # crosswalk caution zones: tracked when standing, yield if moving toward the road > 0.3 m/s
    lane_hold=False,    # R5: mask tracked-vehicle boxes out of the lane fit, hold+decay prior fit, rate-limit centre
    ped_lane_frame=True,  # R5: pedestrian Y/dY relative to the lane centre (camera-frame dY on a curve hid the crossing)
    ped_blind_hold=True,  # R5: keep near in-corridor pedestrian tracks while feet are in the blind zone; damp coasting dZ
    ped_protrude=True,    # R5: split an upright protrusion (pedestrian) off a flat ground blob it touches (shadow band)
    occ_hold=True,        # R5: occluder dead-reckoning + release 4.5 m past + feed-forward decel to the edge speed
    yield_latch=True,     # R5: keep a pedestrian conflict for 1.5 s unless it moves away from the corridor
    protrude_strict=False,  # R6: protrusion candidates need positive mc residual (undecided parallax = reject)
    occ_ff_gate=True,     # R6: occluder feed-forward only once the sqrt(2 a d) profile is reached (required decel >= A_OCC)
    occ_ff_skip=False,    # R7-6 (default OFF: s3 ON worst ped 3.94->3.56 m, see R7.md 4c): a gated feed-forward is skipped, not 0.0 (0.0 capped accel at 0 above v_edge = 2.45 m/s while any occluder was held)
    ped_unseen_release=True,  # R6: a pedestrian conflict is dropped if unseen >= 1.0 s while its predicted feet are visible
                              #     (Z > blind + 0.6 m) and in the open corridor (|Y| < corridor: no roadside occluder can hide it)
    lead_blind_hold=False, # R6 (default OFF: stalls S1 s500 ON forever, see R6.md 2): a confirmed lead lost inside d0 is kept, dead-reckoned as stopped (Z -= v dt, dZ = -v),
                          #     released only after the near ego-lane road is seen clear for several frames
    lead_hgate=True,      # R7-2: lead = confirmed track whose median h*Z/f (last 7 unclipped matches) >= 1.15 m
    stop_thick=True,      # R7: stop-line band must be thin: rows <= ceil(f*H*T_MAX/Z^2) + 1 (T_MAX = 1.0 m paint depth)
    stop_width=False,     # R7: stop-line band width (white run around the lane centre) <= 1.6 lane widths and depth/width <= 0.5
    stop_consist=True,    # R7: line measurement used only when 3 consecutive candidates agree on the ground position (odo + Z)
    stop_nav_gate=True,   # R7: candidate kept only within +-(0.18 D_cmd + 7 m) of (D_cmd - ego odometry); D_cmd = coarse turn-by-turn
                          #     "next stop in ~D m" (rounded to 10 m, +-15 % error, given once at command time)
    stop_jump_gate=False, # R7: planner: a line measurement that jumps > JUMP_TOL from the odometry-propagated stop_d is not
                          #     blended; it replaces stop_d only after 3 consecutive jumped candidates agree on the ground position
    s6_alt=True,          # S6: bus-stop box occupancy (IPM, hue) > 50 % in 3 of 5 frames -> alternate stop behind the obstacle
    cutin=True,           # R8-3: default ON (full run reports/r8/cmp_full_k.md). R7-3 S9: side-vehicle tracker on occluder blobs (Kalman Z/dZ + lane-frame inner-edge Y, dY by
                          #   0.5 s line fit). Moving (own speed v+dZ > 2.5 m/s) -> not a parked occluder; moving toward the
                          #   ego lane (|dY| >= 0.35 m/s, corridor entry <= 1.5 s) -> ACC target before it is in the lane
    cutin_img_motion=True,  # R7-3c: side track moving/parked from the ground-contact edge mc residual (False = ego v + dZ)
    veh_mc=False,         # R7-5: mc flat rejection for every vehicle det (False = dets on a confirmed >= 10-hit track skip it)
    lane_pair_chk=True,   # R7-5b: lane pair width checked at 6/10/16 m (was 10 m only); on failure keep the side closest to the
                          #   previous centre and drop the other side's prior fit
    mc_pitch_wide=True,   # R7-5: mc relative-pitch search +-1.2 deg (coarse 0.2 + refine 0.1) instead of +-0.3 deg
    cutin_swap=True,      # R7-3 ablation: with cutin on, False = moving-traffic occluder rejection only (no ACC pre-swap)
    ped_bearing_y=False,  # R8-1: pedestrian lateral from bearing x the track's odometry-propagated Z (not the per-frame foot-row Z,
                          #   which swings with camera pitch: +-0.5 deg = +-7-10 % at 25 m -> +-0.6 m Y, +-1 m/s fake dY on a standing pedestrian);
                          #   per-frame Z measurement noise widened to max(0.03 Z, 0.003 Z^2) so the pitch swing (0.7 Hz) is averaged out
    ped_bearing_z=12.0,   # R8-1: ped_bearing_y applies only to tracks farther than this (m); nearer, pitch range error < 0.3 m
    occ_phantom_rej=True,   # R8-2 (default ON after full run_all, reports/r8/cmp_full_a1.md): drop occluder blobs that overlap the lead box (>= 30 %, 4 px pad) or lie > 2 m beyond the lead, or sit next to the lead box (gap <= its width) at >= lead Z - 4 m (its side face)
                            #   (s7 ON: 40 % of occluder blobs were the lead itself, the rest sat on the lead's top edge 5-65 m beyond it)
    cutin_park_latch=True,   # R8-3 (default ON, full run reports/r8/cmp_full_k.md): with cutin, a side track with >= 10 parked contact samples inside 24 m never flips to moving
                             #   (s3 OFF s501: parked van flipped to moving at 6.9 m -> occlusion hold dropped, ped stop 5.69 -> 4.31 m)
    occ_far_coast=False,  # R8-4a: an occluder farther than 25 m (side-vehicle motion not visible there) limits decel to 0.45 m/s^2
    cutin_wy=False,       # R8-4a: side-track lateral = (outer corner / bottom width) pixel ratio x median width of the last 40 samples
    ped_appr_persist=False,  # R8-7c: approach of a ped >= 3 m beside the corridor needs to be held 20 frames (1 s), also inside stopping range
    lead_res_hold=True,   # R8-7a: far (> 24 m) unlatched lead with flat vstruct score and max mc residual < 0.1 (>= 5 frames) is held off
    ped_ytrend=False,     # R8-8b: ped outside the corridor approaches only if its >= 1 s pitch-robust lateral trend does (>= 0.35 m/s; bearing + dead-reckoned pose, pitch-free)
    ped_ytrend_young=False,  # R8-8b2: with ped_ytrend, a ped > 3 m beside the corridor without a trend yet (< 1 s / 3 m) is not a conflict
    lane_ridge=False,     # R14 (CARLA_OPTS): lane pixels must be a bright ridge in the BEV (curb / sidewalk steps rejected)
    lane_band=False,      # R14 (CARLA_OPTS): a line fit must lie in its side band at X 8 m, slope <= 0.3, |2a| <= 0.06
    nav_hints=True,       # R33 (CARLA_OPTS A/B): False = no route-geometry turn / lane-change hints; junctions from the
                          #   camera (perception/junction_detect.py) take the commands of routes/<route>.yaml (nav/commands.py)
    nh_label_floor=False, # R35 (CARLA_OPTS A/B, with nav_hints=False): turn start >= label s_in + 8 m; level take when
                          #   the detector stays on from the previous junction (nav/commands.py; R32 turn1_L stall)
    nh_lc_comp=False,     # R36 (CARLA_OPTS A/B, with nav_hints=False): junction cue in the lane frame during the bus's own lane
                          #   change (d_R(10) - 10 tan(dpsi) - own lateral shift, no conf hits while it runs) + D_TURN_COMP 8 m
    junction=False,       # R14 (CARLA_OPTS): junction hold / turn on the nav turn hint, lane fit ignored inside
    lane_change=False,    # R14-5 (CARLA_OPTS): lane change on the nav lane-change hint (route rows only)
    yellow_rule=False,    # R15 (CARLA_OPTS): after a junction turn the lane centre must lie >= half a lane RIGHT of a seen yellow centre line
    static_contact=False, # R17 (CARLA_OPTS): CARLA scorer only, static-mesh contact detector
    lane_jump_w=False,    # R17 (CARLA_OPTS): lane-memory jump guard needs a lane-wide pair to accept a jumped fit
    hold_right_m=0.0,     # R17 (CARLA_OPTS): junction HOLD right-boundary margin m (0 = off)
    lane_asphalt=False,   # R20 (CARLA_OPTS): reject lane lines on the sidewalk side of a seed-grown asphalt region; curb + LANE_W/2 if no right line
    chain_path=False,     # R22 (CARLA_OPTS): a geo TURN tracks one odometry-frame path (arc 1 + gap + arc 2), pure pursuit
    odo_yaw_gain=1.0,
    odo_steer_slew=0.0,   # R24 (CARLA_OPTS): rad/s slew limit on the steering used by the odometry yaw (0 = command as is)
    lane_model="fit",     # R24: "ufld" = UFLDv2 every ufld_every frames; R24b "fit_ufld_veto" = UFLD only on a suspect fit (CARLA A/B only)
    ufld_every=3,
    fs_source="color",      # R25b: freespace corridor source, "color" (asphalt HSV) or "yolop320" (async YOLOP drivable mask);
                            #   R26 "color+yolop320": color decides, YOLOP only when color is uncertain
    fs_recover=False,       # R26: guard recovery (creep 1.5 m/s on the best arc, guard stop > fs_stop_cap s = stuck + escalate)
    fs_stop_cap=8.0,
    fs_hold=False,
    fs_lane_fb="anchor",    # R27 (R28: unused, the anchor left recovery) fs_lane fallback: "anchor" or "yellow" (best arc
                            #   right of the yellow line, ignoring the anchor), both at <= 1.5 m/s
    lat_ref="lane",         # R28-prep A/B: "curb" = right road boundary (YOLOP d_R(10) - W) replaces est on a poisoned fit
    lat_ref_n=5,            #   consecutive disagreeing frames (offline N choice, reports/R15.md 17)
    post_stop_cap=False,    # R28b A/B: after a stop (>= 1 s) cap 5 m/s for the first post_stop_m of travel (odometry)
    post_stop_m=30.0,
    lf_r31=False,           # R31 A/B (with lat_filter; replaces R30 lf_r30): yellow-band association rejects only, W frozen
                            #   off clean LANE, no filter in TURN, post-TURN reset from est, edge outvotes a locked est,
                            #   filter steers/caps only in LANE/REACQ (reports/R15.md 20)
    lat_head="off",         # R35 A/B: "cnn" = learned camera-only lateral head (perception/lathead.py, ONNX Runtime CPU) as an
                            #   extra e / psi measurement in the lat_filter (needs lat_filter=True), R = max(lat_head_r, head sd)
    lat_head_model=None,    #   ONNX path (None = models/lathead_<lat_head_arch>.onnx + .json spec; R35 trained weights from the DGX)
    lat_head_arch="tiny",   #   R36: default model when lat_head_model is None: "tiny" (0.23 M, 1.8-1.9 ms laptop bench) or "r18"
                            #   (11.4 M, 12.6 ms/call in the CARLA loop, ctl fps 18-20 vs 22 without; R35 PROGRESS)
    lat_head_gate=0.0,      #   R36 A/B (0 = off): m; when the head is on and the lane fit est differs from the head's e by more
                            #   than this, est is not used that frame and the head's e update bypasses the NIS gate (e variance
                            #   re-opened), so a lane-locked fit cannot outvote the head (R35 g4: lf_e error 1.84 m, lh_e 1.55 m)
    lat_head_r=0.3,         #   m, R floor on the head's e
    lat_head_r_psi=0.03,    #   rad, R floor on the head's psi
    lat_head_every=1,       #   run the head every N planner frames
    lat_head_threads=1,     #   onnxruntime intra-op threads
    lat_filter=False,       # R29 A/B: always-on lateral Kalman filter [e, psi, W] (est + YOLOP d_R + yellow, gated) in every
                            #   junction state; variance speed cap; heading hold when lost (reports/R15.md 18)
    fs_lane=False,          # R27: lane-anchored guard (3 frames < 0.20 to fire; cap 3 m/s; never stops the bus). R28: recovery
                            #   steers curb arcs (lat_ref=curb) or best arcs right of a left yellow line; no straight anchor          # R26: evaluate freespace_guard in junction HOLD too
    freespace_guard=False,  # R25 (CARLA_OPTS A/B): corridor-not-road distrust -> steer the most drivable arc (freespace.py)     # R22 (CARLA_OPTS): scale on the bicycle-model odometry yaw increment
    lat_odo_gate=False,   # R20 (CARLA_OPTS): reject est_lat jumps inconsistent with bicycle-model odometry, hold the prediction (max 15 m)
    post_turn_w=False,    # R16 (CARLA_OPTS): after a junction turn a lane fit counts only with a lane-wide line pair (2.8-3.9 m)
    ped_far_gate=False,   # R15 (CARLA_OPTS): ped > 3 m beside the corridor: timing test only (no stopping-distance override); poles (w/h) not peds
    tl_noev_s=None,       # R15 (CARLA_OPTS): s without a red/yellow light detection that releases a traffic-light stop hold
    tl_hold_max_s=None,   # R15 (CARLA_OPTS): s, longest traffic-light stop hold at v < 0.3 m/s before it is released
    ped_young_wait=True,   # R13: ped with < 8 bearings in 0.6 s > 3 m beside the corridor is not a conflict until ped_static can test it
    ped_static=True,      # R8-9: young ped outside the corridor whose last 0.6 s of bearings fit a standing-still model (chi2) is not approaching
    occ_far_consist=False,  # R8-10: occluder beyond 15 m must recur at the same ground position (2 of the previous 4 frames); far hold released after 10 misses
    occ_bear=False,       # R8-11: occluder beyond 15 m sets/refreshes the hold only if a fixed ground point on its ray (0.6-1.5 Z) projects into a far blob in >= 2 of the previous 8 frames (bearing + pose, pitch-free)
    occ_mono=False,       # R8-12: refreshing a held occluder never moves it farther (min of dead-reckoned and new distance)
    occ_bear_release=False,  # R8-13: release a held occluder when its blob left the frame side (edge box, 3 misses) or went unseen 20 frames inside the view, not at integrated range <= -4.5 m
    alt_clip_lead=True,   # R8-14: within 3 m of the S6 alternate stop target a bottom-clipped lead box is not the ACC target (range too short)
    alt_avg=True,         # R8-15: S6 alternate stop target = mean ground position of all accepted box measurements (not a 2-frame EMA)
    occ_vs=False,         # R8-16: far (> 15 m) occluder blob needs vertical side edges (vertical_structure >= 0.12); no miss counting below 1 m/s
    occ_vs1=False,        # R8-16 H2: far (> 15 m) occluder blob needs one strong vertical edge (best column >= 0.45)
    pitch_kf=False,       # R8-17: horizon row y_h from the absolute pitch estimated by an oscillator Kalman filter on the mc relative pitch
    ped_legs=False,       # R8-23: torso-like ped blob extended down to the feet (raw diff mask or dark column, <= 1.0 m legs, inside the footprint ROI)
    ped_legs_diff=False,  # R8-24: ped_legs with the raw diff mask only (no dark-pixel fallback)
    occ_vcap=False,       # R8-20: speed cap 5.57 m/s (ped emerging at the 15 m trusted range, stop with 6 m gap) while a held occluder is <= 25 m with inner edge <= 3.25 m from the axis
    pitch_kf_lp=False,    # R8-19: pitch_kf horizon only for lead-car and pedestrian range; occluders, ROI, free space keep the fixed y_h
    pitch_kf_hz=0.7,      # R8-17: oscillation frequency modelled by the pitch Kalman filter (Hz)
    lead_ped_supp=True,   # R8-8a: vehicle track < 1.5 m wide, < 15 m, on a confirmed ped (|dZ| < 2 m, ped box centre inside) is the ped
    lead_vstruct=True,    # R8-6a: lead track with no vertical side edges (median score < 0.12 over >= 6 frames, beyond 8 m) is flat
    parked_cues=False,    # R8-30: measurement only (perception/motion_cues.py: wheel texture, contact band vs road); NOT wired into braking
    side_scale=True,      # R8-5b: side track beyond PARK_Z moving if own speed from its pixel-width scale rate > 4 m/s
    tlight=True,          # R8-4b: HSV traffic-light detection (3/5) + stop-line coupling; stop on red / stoppable yellow
                          #   (per-frame foot-row Z swings with pitch -> fake dY 0.5-1.0 m/s -> false cut-in leads)
    occ_res_gate=True,    # R8-2b (default ON, full run reports/r8/cmp_full_k.md): drop an occluder blob whose expected static parallax is >= 1.5 px but mc residual < 0.1 (flat)
    ped_bear_vmin=False,  # R8-2: with ped_bearing_y, use the old pedestrian measurement while the bus is below 0.3 m/s
    det_backend="blob",   # R7DL: obstacle detection stage: "blob" (classical, default) or "yolo" (COCO YOLO11n, ONNX Runtime CPU);
                          # HYBRID "yolo11n": yolo objects + YOLO11n traffic-light boxes (lamp colour by HSV in the box)
    det_size="384x640",   # R7DL: yolo input size ("384x640" or "192x320")
    det_conf=0.25,        # R7DL: yolo class score threshold
    # bisection switches for R2->R3 changes
    online_yh=False, d0_legacy=False, crosswalk=True, peds=True, mofn=True, dilate_marks=True,
)
OPTS["cw_ff_cap"] = True            # R11: crosswalk feed-forward decel capped at planner.A_CW_FF_MAX
OPTS["cw_unseen_release"] = True    # R11: dead-reckoned zebra beyond 8 m dropped if not re-detected for 0.5 s
OPTS["lane_mem"] = False   # R11 experimental (default OFF, mixed kinematic replay result, see R11.md 1): pure_pursuit.LaneMemory
OPTS["stopgo"] = False     # M2 (default OFF, offline only, CARLA 미검증): control/stopgo.py bus-stop departure = dwell rule + vision veto
OPTS["stopgo_yolo"] = False     # HYBRID (default OFF, offline only): stopgo departure veto also from this frame's YOLO11n ego-lane vehicles / corridor persons
OPTS["lead_yolo_gate"] = False  # HYBRID (default OFF, offline only): a tracker lead counts only if a YOLO11n vehicle box overlapped it (IoU >= 0.3) in the last 5 frames
OPTS["det_every"] = 1           # HYBRID2: run YOLO every N-th frame (yolo / yolo11n); between runs the last raw boxes are re-used with the current lane geometry
OPTS["light_cls"] = False       # HYBRID2 (default OFF, UNTRAINED / CARLA 미검증): traffic-light lamp state from perception/light_cls.py (crop CNN) instead of HSV, yolo11n only
OPTS["light_cls_model"] = "models/light_cls.onnx"   # HYBRID2: light_cls weights (relative to the repo root); missing file -> error when light_cls is on
OPTS["wp_head"] = "off"         # M5/M6 (default "off", CARLA 미검증): "shadow" (infer + log only) or "active" (drive steer via WP Pure Pursuit)
OPTS["wp_head_model"] = None    # None -> models/wp_head.onnx (+ .json spec)
OPTS["wp_head_every"] = 2       # run WP head every N planner frames (reuse last steer in between)
OPTS["wp_head_threads"] = 2     # onnxruntime intra-op threads for WP head
OPTS["wp_r4_queue"] = False     # R4: use WPCommandQueue (stop order + L/S/R turn order only; no s_in_m/s_out_m)
OPTS["wp_lat_assist"] = False   # C-plan: out-of-junction lateral recovery assist from lathead_r18_rcv
OPTS["wp_yellow_guard"] = False # Vision-only yellow-line right-hand-traffic guard for WP active mode
OPTS["wp_preturn_lc"] = False   # Vision-only pre-left-turn inner-lane positioning on multi-lane roads
OPTS["acc_d0"] = None           # ACC standstill gap override (m); None keeps legacy D0 = BLIND_Z + 1.0
OPTS["lane_fast"] = False       # Fast lane-marking + crosswalk + conf path when WP head owns steering
OPTS["yolo_clean"] = False      # Skip blob-era shadow/vstruct filters when YOLO classifies vehicles directly
OPTS["det_threads"] = 2         # ONNX Runtime intra-op threads for YOLO detector
OPTS["det_conf_veh"] = None     # Optional higher confidence threshold for YOLO vehicle classes (car/bus/truck)
OPTS["det_conf_ped"] = None     # Optional higher confidence threshold for YOLO person class (rejects murals/poles)
OPTS["fsd_smooth"] = False      # FSD-grade jerk limiting, coast deadband, smooth cornering, clean ped hysteresis
OPTS["occ_lat_max"] = 6.0       # Max lateral offset (m) for adjacent occluder classification in dl_detector
OPTS["occ_z_max"] = 45.0        # Max forward range (m) for adjacent occluder classification in dl_detector
OPTS["ped_corridor_pad"] = 0.35 # Static corridor lateral padding (m) beyond CORRIDOR_HALF for pedestrian yield
OPTS["tl_fovea"] = "auto"       # 2.0x far-horizon TL zoom: True=on, False=off, 'auto'=skip if 384x640 is CARLA-finetuned
OPTS["wet_refl_supp"] = True    # Suppress low-confidence duplicate puddle-reflection boxes directly beneath vehicles
OPTS["adaptive_safety"] = True  # Uncertainty (wp_head b_eff) & visibility-aware adaptive cruise/ACC/ped/jerk scaling in FSD mode
OPTS["wp_b_lo"] = 0.65          # Laplace uncertainty b_eff ramp start (m; wp_head_aux ClearNoon p95=0.57 -> 0 risk)
OPTS["wp_b_hi"] = 1.35          # Laplace uncertainty b_eff full-caution bound (m)
OPTS["aux_seg_drivable_thr"] = 0.50  # Probability threshold for wp_head aux_seg ch 0 (drivable)
OPTS["aux_seg_yellow_thr"] = 0.45    # Probability threshold for wp_head aux_seg yellow center-line mask
OPTS["lh_sd_lo"] = 0.075             # Unified lat_head uncertainty sd_e full-trust bound (m)
OPTS["lh_sd_hi"] = 0.16              # Unified lat_head uncertainty sd_e glare-rejection cutoff (m)
OPTS["ped_tl"] = True                # Separate YOLO class 10 crosswalk pedestrian signal from class 9 vehicle TL
OPTS["rtor_kr"] = True               # 2026 Korean Road Traffic Act [Schedule 2] strict full-stop RTOR (cmd=='R')
OPTS["rtor_ped_red_pause_s"] = 1.55  # Mandatory full-stop pause (s) when VEH_TL==RED & PED_TL==RED (no ped)
OPTS["rtor_ped_red_cross_check_s"] = 1.00  # Left-cam cross-traffic scan start (s) during PAUSE_PED_RED
OPTS["rtor_cross_check"] = True      # Left-camera cross-traffic check (HOLD_CROSS_VEH) before RTOR merge
OPTS["rtor_cross_check_s"] = 2.50    # RTOR pause elapsed time (s) when left-cam cross-traffic scanning begins (PAUSE_3S)
OPTS["rtor_cross_max_hold_s"] = 8.0  # Anti-deadlock max hold (s) for RTOR HOLD_CROSS_VEH
OPTS["wp_ld_min_fsd"] = 3.5          # Pure-pursuit lookahead floor (m) in FSD active mode (3.5m preserves straight approach)
OPTS["stop_dock_tl_prio"] = True     # Prioritize imminent bus-stop docking/boarding before downstream red TL
OPTS["ped_sign_filter"] = True       # Pure-vision road-sign / signpost false-positive filter for YOLO person class
OPTS_DEFAULT = dict(OPTS)

# HYBRID2: named --opt bundles (eval/carla_run.py --opt preset=NAME); later explicit --opt pairs override the preset.
# hybrid_v1 = the HYBRID latency candidate: YOLO11n 192x320 every 2nd frame (offline estimate in
# reports/design/HYBRID_RESULT.md 5; detection quality at 192x320 not evaluated). Global defaults stay blob.
PRESETS = {
    "hybrid_v1": dict(det_backend="yolo11n", det_size="192x320", det_every=2),
    "hybrid_c_shadow": dict(det_backend="yolo11n", det_size="192x320", det_every=2,
                            stopgo=True, stopgo_yolo=True, wp_head="shadow", wp_r4_queue=True),
    "hybrid_c_active": dict(det_backend="yolo11n", det_size="384x640", det_conf=0.20, det_conf_veh=0.38, det_conf_ped=0.38,
                            det_every=2, det_threads=4, yolo_clean=True, lane_fast=False, fsd_smooth=True,
                            mc=False, cutin_img_motion=False, occ_mono=True,
                            occ_lat_max=3.2, occ_z_max=26.0,
                            ped_bearing_y=True, ped_corridor_pad=0.05, ped_far_gate=True, ped_behind_gate=True,
                            tlight=True, light_cls=True, tl_fovea="auto", tl_noev_s=2.5, tl_hold_max_s=55.0,
                            wet_refl_supp=True, adaptive_safety=True,
                            stopgo=True, stopgo_yolo=True, lead_yolo_gate=True, acc_d0=8.5, occ_vcap=True,
                            wp_head="active", wp_head_model="auto",
                            wp_head_every=1, wp_head_threads=4, wp_r4_queue=True,
                            wp_lat_assist=True, wp_yellow_guard=True, wp_preturn_lc=False,
                            lat_head_model="models/lathead_r18_rcv.onnx",
                            lat_head_every=2, lat_head_threads=4,
                            junction=False, lane_change=False, yellow_rule=False, lane_mem=False),
    "hybrid_c_allweather": dict(det_backend="yolo11n", det_size="384x640", det_conf=0.20, det_conf_veh=0.38, det_conf_ped=0.38,
                                det_every=2, det_threads=4, yolo_clean=True, lane_fast=False, fsd_smooth=True,
                                mc=False, cutin_img_motion=False, occ_mono=True,
                                occ_lat_max=3.2, occ_z_max=26.0,
                                ped_bearing_y=True, ped_corridor_pad=0.05, ped_far_gate=True, ped_behind_gate=True,
                                tlight=True, light_cls=True, tl_fovea="auto", tl_noev_s=2.5, tl_hold_max_s=55.0,
                                wet_refl_supp=True, adaptive_safety=True,
                                stopgo=True, stopgo_yolo=True, lead_yolo_gate=True, acc_d0=8.5, occ_vcap=True,
                                wp_head="active", wp_head_model="models/wp_head_aux.onnx",
                                wp_head_every=1, wp_head_threads=4, wp_r4_queue=True,
                                wp_lat_assist=True, wp_yellow_guard=True, wp_preturn_lc=False,
                                lat_head_model="models/lathead_r18_rcv.onnx",
                                lat_head_every=2, lat_head_threads=4,
                                junction=False, lane_change=False, yellow_rule=False, lane_mem=False),
}


def expand_presets(pairs):
    """[(key, value)] -> same list with every ('preset', NAME) replaced in place by PRESETS[NAME] pairs."""
    out = []
    for k, v in pairs:
        if k == "preset":
            if v not in PRESETS:
                raise ValueError(f"unknown preset {v!r}; known: {sorted(PRESETS)}")
            out += list(PRESETS[v].items())
        else:
            out.append((k, v))
    return out
