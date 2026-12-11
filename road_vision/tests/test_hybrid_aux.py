"""HYBRID: waypoint backbone aux heads distilled from YOLOP (drivable area, lane lines)."""
import numpy as np


def test_aux_heads_shape_and_loss():
    import torch
    from train.wp import model as M, yolop_targets as YT
    net = M.WPHead((72, 224), False, stop_input=True, speed_head=True, aux_seg=True)
    net(torch.randn(2, 3, 72, 224), torch.tensor([5.0, 0.0]), M.onehot(torch.tensor([0, 1])), torch.zeros(2))
    assert tuple(net.seg_logits.shape) == (2, 2) + YT.AUX_HW
    z = torch.zeros((2,) + YT.AUX_HW)
    l1 = M.seg_loss(net.seg_logits, z, z, torch.tensor([1, 1])); l0 = M.seg_loss(net.seg_logits, z, z, torch.tensor([0, 0]))
    assert float(l1) > 0 and float(l0) == 0.0


def test_pool_mask():
    from train.wp import yolop_targets as YT
    m = np.zeros((360, 640), bool); m[300:, :] = True
    p = YT.pool_mask(m, 0.5)
    assert p.shape == YT.AUX_HW and p[-1].all() and not p[0].any()
