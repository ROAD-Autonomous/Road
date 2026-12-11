"""R8-23: from eval/ped_trace.py output: first raw detection / first confirmed track of the walking GT pedestrian, and
the raw range error (Z - Zt) over matched detections. python eval/ped_first.py TRACE.txt"""
import sys, re, statistics as S
first = conf = None; err = []
for l in open(sys.argv[1]):
    l = re.sub(r'np\.float64\(([^)]*)\)', r'\1', l)
    t, v, src, od, rest = l.split(' ', 4)
    parts = eval('[' + rest.replace('] [', '], [') + ']')
    gt, raw, tr = parts[0], parts[1], parts[2]
    g = [p for p in gt if p[2]]
    if not g:
        continue
    zt, yt, _ = g[0]
    m = [d for d in raw if abs(d[1] - yt) < 0.8 and abs(d[0] - zt) < 4.0]
    if m:
        err += [d[0] - zt for d in m]
        if first is None: first = (float(t), zt, round(m[0][0] - zt, 2))
    if conf is None and any(q[1] and abs(q[3] - yt) < 0.8 and abs(q[2] - zt) < 4.0 for q in tr):
        conf = (float(t), zt)
print(sys.argv[1].split('/')[-1], 'first_raw(t,Zt,err)', first, 'first_conf(t,Zt)', conf,
      'n', len(err), 'mean_err', round(S.mean(err), 2) if err else None, 'mean|err|', round(S.mean(map(abs, err)), 2) if err else None)
