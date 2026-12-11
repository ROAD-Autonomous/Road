"""Write tools/loop.json into config.json (stops, route points, route hash for Town10HD_Opt)."""
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import core
L = json.load(open(os.path.join(HERE, 'loop.json'))); c = json.load(open(os.path.join(ROOT, 'config.json')))
c['stops'] = [{"id": "stop%d" % (n+1), "display_name": "%d번 정류장" % (n+1),
               "asset_name": ("관측 위치" if L['obs'][o][2] is not None else "기존 지도 좌표(가장 가까운 차선에 배치)") + " (x=%.1f, y=%.1f)" % (L['obs'][o][0], L['obs'][o][1]),
               "position": [L['obs'][o][0], L['obs'][o][1]], "via_after": []} for n, o in enumerate(L['order'])]
c['route_name'] = 'Town10 무한 순환 (%d개 정류장)' % len(c['stops'])
c['route'] = {"loop": True, "source_note": "사용자가 CARLA에서 직접 확인한 정류장 + Town10HD.xodr 차선 그래프로 만든 순환 노선 (tools/build_loop.py)",
              "points": L['points'], "confirmed_sha256": ""}
core.validate_config(c)
r = core.Route(c['route']['points'], c['stops'], 'Town10HD_Opt'); c['route']['confirmed_sha256'] = r.digest
json.dump(c, open(os.path.join(ROOT, 'config.json'), 'w'), ensure_ascii=False, indent=1)
print('len', round(r.length), 'stop_s', [round(s) for s in r.stop_s], 'digest', r.digest[:12])
