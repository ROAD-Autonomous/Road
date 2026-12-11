"""Fixed, reproducible scenes. Curvature k = 1/R (left +). noise switch per scenario."""
import numpy as np
from .world import Road, Car, Ped, EGO_D, CAM_FWD

def lane_keep(noise):
    road = Road([(60, 0), (120, 1 / 200), (60, 0), (110, -1 / 150), (80, 0)])
    return dict(name="lane_keep", road=road, stop_s=None, v0=8.0, cruise=10.0, start_s=5.0,
                end_s=road.length - 20, commands=[], seed=1, noise=noise, cars=[], max_t=90)

def s4_normal_stop(noise):
    road = Road([(50, 0), (80, 1 / 250), (150, 0)])
    return dict(name="s4_normal_stop", road=road, stop_s=200.0, v0=8.0, cruise=10.0, start_s=5.0,
                end_s=road.length - 20, commands=["stop_at_next_bus_stop"], seed=4, noise=noise, cars=[], max_t=90)

def s7_jam(noise):
    road = Road([(120, 0), (100, 1 / 300), (300, 0)])
    phases = [(8, 5.0, 2.0), (7, 0.0, 2.0), (8, 6.0, 2.0), (6, 0.0, 2.5), (8, 4.0, 2.0), (6, 0.0, 2.0), (10, 6.0, 2.0)]
    car = Car(5.0 + CAM_FWD + 20.0, EGO_D, 5.0, phases)
    return dict(name="s7_jam", road=road, stop_s=None, v0=5.0, cruise=10.0, start_s=5.0,
                end_s=road.length - 20, commands=[], seed=7, noise=noise, cars=[car], max_t=53)

def s8_hard_brake(noise):
    road = Road([(450, 0)])
    v = 40 / 3.6
    car = Car(5.0 + CAM_FWD + 26.0, EGO_D, v, [(12, v, 0.0), (20, 0.0, 6.0)], color=(120, 60, 20))
    return dict(name="s8_hard_brake", road=road, stop_s=None, v0=v, cruise=v, start_s=5.0,
                end_s=road.length - 20, commands=[], seed=8, noise=noise, cars=[car], max_t=24)

def _base(name, road, seed, noise, **kw):
    d = dict(name=name, road=road, stop_s=None, v0=8.0, cruise=10.0, start_s=5.0, end_s=road.length - 20,
             commands=[], seed=seed, noise=noise, cars=[], peds=[], crosswalk_s=None, max_t=45)
    d.update(kw)
    return d

def s1_jaywalk(noise):
    # no crosswalk; pedestrian darts off the right sidewalk at 1.5 m/s when the bus is 35 m away.
    # A second pedestrian just stands on the sidewalk (must NOT cause braking).
    rng = np.random.default_rng(101)
    road = Road([(80, 0), (80, 1 / 300), (200, 0)])
    peds = [Ped(150.0, -8.6, rng, 1.5, trigger_m=35.0, d_end=5.0), Ped(70.0, -8.8, rng, 0.0)]
    return _base("s1_jaywalk", road, 11, noise, peds=peds)

def s2_crosswalk_late(noise):
    # zebra at s=150..154; pedestrian enters late (bus 18 m away) while the bus approaches.
    rng = np.random.default_rng(102)
    road = Road([(60, 0), (60, -1 / 300), (200, 0)])
    return _base("s2_crosswalk_late", road, 12, noise, crosswalk_s=150.0,
                 peds=[Ped(152.0, -8.6, rng, 1.5, trigger_m=18.0, d_end=5.0)])

def s3_occluded(noise):
    # parked van (2.2 m tall) on the right shoulder hides a pedestrian who steps out when the bus is 15 m away.
    rng = np.random.default_rng(103)
    road = Road([(320, 0)])
    van = Car(120.0, -5.6, 0.0, [(1, 0.0, 0.0)], color=(50, 50, 150), height=2.2, parked=True)
    return _base("s3_occluded", road, 13, noise, cars=[van],
                 peds=[Ped(122.5, -5.6, rng, 1.5, trigger_m=15.0, d_end=5.0, height=1.6)])

ALL = [lane_keep, s4_normal_stop, s7_jam, s8_hard_brake, s1_jaywalk, s2_crosswalk_late, s3_occluded]

def s6_stop_blocked(noise):
    # s4 road and stop box (s 188..200); a parked car (grey, 4.5 m) stands inside the box at s=192..196.5 in the ego lane.
    # Expected: camera-only occupancy > 50 % -> alternate stop behind the car (MISSION_00 #6 "뒤에 정차").
    road = Road([(50, 0), (80, 1 / 250), (150, 0)])
    car = Car(192.0, EGO_D, 0.0, [(1, 0.0, 0.0)], color=(130, 130, 125), parked=True)
    return dict(name="s6_stop_blocked", road=road, stop_s=200.0, v0=8.0, cruise=10.0, start_s=5.0,
                end_s=road.length - 20, commands=["stop_at_next_bus_stop"], seed=6, noise=noise, cars=[car], max_t=90,
                alt_expected=True)

def s6n_box_shadow(noise):
    # negative / near-threshold case: no obstacle, a building shadow covers s 191..197 (50 % of the box length).
    # Must NOT trigger the alternate stop; normal stop at the line (like s4).
    road = Road([(50, 0), (80, 1 / 250), (150, 0)])
    return dict(name="s6n_box_shadow", road=road, stop_s=200.0, v0=8.0, cruise=10.0, start_s=5.0,
                end_s=road.length - 20, commands=["stop_at_next_bus_stop"], seed=4, noise=noise, cars=[], max_t=90,
                extra_shadows=[(191.0, 6.0)], alt_expected=False)

ALL_S6 = [s6_stop_blocked, s6n_box_shadow]
ALL = ALL + ALL_S6          # indices 7, 8 (0-6 unchanged for older sweep commands)

from .world import Rider

def _s5(name, noise, car):
    # s4 road and stop box (s 188..200). Three passengers wait on the sidewalk beside the box (d -8.6) and board one by
    # one 2 / 4 / 6 s after the bus has stopped. Negative case: a car in the adjacent right lane passes at departure time.
    rng = np.random.default_rng(105)
    road = Road([(50, 0), (80, 1 / 250), (150, 0)])
    riders = [Rider(s, -8.6, rng, ts) for s, ts in ((191.0, 2.0), (194.0, 4.0), (197.0, 6.0))]
    return dict(name=name, road=road, stop_s=200.0, v0=8.0, cruise=10.0, start_s=5.0, end_s=road.length - 20,
                commands=["stop_at_next_bus_stop", "depart_when_boarded"], seed=5, noise=noise,
                cars=[car] if car else [], max_t=90, riders=riders, s5=True)

def s5_board_depart(noise):
    return _s5("s5_board_depart", noise, None)

def s5n_side_car(noise):
    # car in the adjacent right lane at 4.6 m/s from s=22.6: the positive run boards its last passenger at t=36.3 s and departs
    # at 37.2 s; this car's rear passes the bus front (s 202) only at t~39 s -> the bus must wait about 2 s for it.
    return _s5("s5n_side_car", noise, Car(22.6, -5.25, 4.6, [(200, 4.6, 1.0)], color=(30, 140, 200)))

ALL_S5 = [s5_board_depart, s5n_side_car]
ALL = ALL + ALL_S5          # indices 9, 10

def _s9(name, noise, lc):
    # R7-3 (MISSION_00 #9 인접 끼어들기): straight road, bus at 10 m/s in the right lane (d -1.75). A car in the adjacent
    # right lane (d -5.25) drives 6 m/s, 36 m ahead of the bus front (R7-3b: was 30 m; at 10 m/s a parked-car sight limit
    # binds inside 33 m, so a car spawned there in frame 1 is an occluder before any camera can see it move).
    # Positive case: at t = 6.0 s (GT gap ~12 m, unchanged) it changes
    # into the ego lane at 1.0 m/s lateral (3.5 m in 3.5 s) and keeps 6 m/s. Negative case: same car, no lane change
    # (the bus passes it in the adjacent lane; braking for it is unnecessary).
    road = Road([(400, 0)])
    car = Car(5.0 + CAM_FWD + 36.0, -5.25, 6.0, [(200, 6.0, 1.0)], color=(40, 120, 40), lc=lc)
    return dict(name=name, road=road, stop_s=None, v0=10.0, cruise=10.0, start_s=5.0, end_s=road.length - 20,
                commands=[], seed=9, noise=noise, cars=[car], max_t=45)

def s9_cut_in(noise):
    return _s9("s9_cut_in", noise, (6.0, EGO_D, 1.0))

def s9n_side_pass(noise):
    return _s9("s9n_side_pass", noise, None)

ALL_S9 = [s9_cut_in, s9n_side_pass]
ALL = ALL + ALL_S9          # indices 11, 12


def s10_traffic_light(noise):
    # R8-4b (new, synthetic): straight road, stop line at s=120 with an overhead signal 15 m beyond it.
    # green until 6 s, yellow 6-9 s (bus ~45-75 m from the line: stoppable), red 9-22 s, then green.
    # Expected: stop at the line on red, wait, go on green; never cross the line on red.
    road = Road([(320, 0)])
    return _base("s10_traffic_light", road, 21, noise, max_t=60,
                 tlight=dict(s=120.0, sig_off=15.0, phases=[(6.0, "green"), (9.0, "yellow"), (22.0, "red"), (1e9, "green")]))

ALL_S10 = [s10_traffic_light]
ALL = ALL + ALL_S10         # index 13
