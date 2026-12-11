import json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import core
class LoopTests(unittest.TestCase):
    def setUp(self):
        self.c = core.validate_config(json.load(open(os.path.join(ROOT, 'config.json'))))
        self.r = core.Route(self.c['route']['points'], self.c['stops'], 'Town10HD_Opt')
    def test_confirmed_digest(self): self.assertEqual(self.c['route']['confirmed_sha256'], self.r.digest)
    def test_six_stops_in_loop_order(self):
        self.assertEqual(len(self.c['stops']), 9); s = [(x - self.r.stop_s[0]) % self.r.length for x in self.r.stop_s]; self.assertEqual(s, sorted(s))
    def test_eta_uses_current_speed(self):
        q = {'s': 40.0}
        fast = core.estimate(self.r, q, self.c['stops'], self.c['eta'], 36.0)[1]
        self.assertEqual(fast['speed_basis'], 'current'); self.assertAlmostEqual(fast['seconds'], (self.r.stop_s[1]-40)/10, delta=1)
    def test_eta_standing_uses_reference_and_says_so(self):
        e = core.estimate(self.r, {'s': 40.0}, self.c['stops'], self.c['eta'], 0.0)[1]
        self.assertEqual(e['speed_basis'], 'reference')
    def test_endless_loop_wraps_to_stop1(self):
        e = core.estimate(self.r, {'s': self.r.stop_s[-1]+10}, self.c['stops'], self.c['eta'], 36.0)
        self.assertEqual(min(range(9), key=lambda i: e[i]['seconds']), 0)
if __name__ == '__main__': unittest.main()
