"""Zebra crosswalk = periodic white stripes in the IPM bird's-eye image.
A BEV row crosses many stripes: >= 7 rising edges and 30-70 % fill (lane lines alone give 2-4 edges)."""
import numpy as np
from . import distance as D

def detect_rows(bev):
    m = bev > 0
    starts = (m[:, 1:] & ~m[:, :-1]).sum(1)
    fill = m.mean(1)
    rows = (starts >= 7) & (fill > 0.3) & (fill < 0.7)
    idx = np.nonzero(rows)[0]
    if len(idx) < 8:                                  # need >= 0.4 m of stripe rows
        return None, rows
    near_row = idx.max()
    return D.bev_to_metres(0, near_row + 1)[0], rows  # X of the near edge (m, camera frame)
