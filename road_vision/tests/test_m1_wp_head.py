"""M1 waypoint head options: stop-state input, constant-velocity residual, speed head (step distance + heading)."""
import math
import pytest


def test_stop_input_changes_the_prediction():
    torch = pytest.importorskip("torch"); pytest.importorskip("torchvision")
    from train.wp import model as M
    net = M.WPHead((72, 224), False, stop_input=True).eval()
    x = torch.randn(1, 3, 72, 224); v = torch.zeros(1); c = M.onehot(torch.tensor([1]))
    with torch.no_grad():
        a = net(x, v, c, torch.tensor([0.0]))[0]; b = net(x, v, c, torch.tensor([20.0]))[0]
    assert not torch.allclose(a, b)


def test_cv_residual_adds_constant_velocity():
    torch = pytest.importorskip("torch"); pytest.importorskip("torchvision")
    from train.wp import model as M
    torch.manual_seed(0)
    a = M.WPHead((72, 224), False).eval(); b = M.WPHead((72, 224), False, cv_residual=True).eval()
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, 3, 72, 224); c = M.onehot(torch.tensor([0])); v = torch.tensor([4.0])
    with torch.no_grad():
        ma, mb = a(x, v, c)[0], b(x, v, c)[0]
    assert torch.allclose(mb[..., 0] - ma[..., 0], 4.0 * torch.arange(1, 9) * 0.5, atol=1e-4)
    assert torch.allclose(mb[..., 1], ma[..., 1])


def test_speed_head_stopped_bus_has_no_lateral_motion():
    torch = pytest.importorskip("torch"); pytest.importorskip("torchvision")
    from train.wp import model as M
    torch.manual_seed(0)
    net = M.WPHead((72, 224), False, speed_head=True, stop_input=True).eval()
    with torch.no_grad():
        for p in net.br[1][-1].parameters():
            p.zero_()
        net.br[1][-1].bias[0::4] = -2.0                         # step residual -10 m -> stays stopped
        net.br[1][-1].bias[1::4] = 0.5                          # heading 0.5 rad left
        mu = net(torch.randn(1, 3, 72, 224), torch.zeros(1), M.onehot(torch.tensor([1])), torch.tensor([5.0]))[0]
    assert mu.abs().max() < 1e-3
    with torch.no_grad():
        net.br[1][-1].bias[0::4] = 0.0
        mu = net(torch.randn(1, 3, 72, 224), torch.tensor([8.0]), M.onehot(torch.tensor([1])), torch.tensor([0.0]))[0]
    assert mu[0, 3, 0] == pytest.approx(4 * 4.0 * math.cos(0.5), rel=1e-3) and mu[0, 3, 1] > 0      # 8 m/s, 0.5 rad left
