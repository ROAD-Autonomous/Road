"""M0 command-conditioned waypoint head (NEXT_ARCH candidate C head (f), CIL-style branches). Offline, CARLA 미검증.
Input: 72x224 image (road_vision.perception.lathead.preprocess), speed v (m/s), command one-hot (L, S, R); M1 option
stop_input: + stop state (stopped flag v < 0.3 m/s and seconds stopped, clipped 30 s; odometry only). M1 option
cv_residual: the branches predict the residual to constant-velocity straight extrapolation (forward v * t_k is added to the
output), so the speed input acts on the along-track output by construction; a stopped bus gets 0 + a learned residual.
M1 option speed_head: a separate speed output per branch: travelled distance per 0.5 s step dd_k = softplus(v * 0.5 s +
residual) >= 0, and a path output: heading theta_k of each step (LEFT +); waypoints = cumulative sum of
dd_k (cos theta_k, sin theta_k). A bus that stays stopped (dd = 0) gets no lateral motion either.
Trunk: torchvision ResNet-18 (ImageNet with pretrained=True) + positional 1x1 reduce + flatten (keeps WHERE things are).
Output per command branch: K waypoints (forward, LEFT; metres, bus frame at the camera point) + Laplace scale b each.
Loss: masked Laplace NLL |y - mu| / b + log b (L1 with sigma) on the commanded branch + speed auxiliary (L1 on v from the
image features alone, CIL speed branch).
HYBRID option aux_seg: two auxiliary dense heads on the shared trunk (layer2 features, stride 8, upsampled x4 to
72/2 x 224/2) distilled from YOLOP-320's drivable-area and lane-line masks on the same frames (train/wp/yolop_targets.py),
so one backbone serves the waypoints and the YOLOP outputs at runtime."""
import torch
import torch.nn as nn

from train.wp.traj import K, CMDS, STOP_V, DT_WP

WP_SCALE = 10.0      # m -> network units
SP_BETA = 5.0        # 1/m: softplus sharpness of the speed head's step distance
V_SCALE = 10.0       # m/s -> network units


def _hw(input_hw, n_down):
    h, w = input_hw
    for _ in range(n_down):
        h, w = (h + 1) // 2, (w + 1) // 2
    return h, w


class WPHead(nn.Module):
    def __init__(self, input_hw=(72, 224), pretrained=False, k=K, n_cmd=len(CMDS), hidden=256, stop_input=False, cv_residual=False,
                 speed_head=False, aux_seg=False):
        super().__init__()
        import torchvision
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.f = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        h, w = _hw(input_hw, 5)
        self.red = nn.Sequential(nn.Conv2d(512, 32, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(32 * h * w, hidden), nn.ReLU())
        self.stop_input, self.cv_residual, self.speed_head = bool(stop_input), bool(cv_residual), bool(speed_head)
        self.register_buffer("t_k", torch.arange(1, k + 1, dtype=torch.float32) * DT_WP, persistent=False)
        self.v_in = nn.Sequential(nn.Linear(3 if stop_input else 1, 32), nn.ReLU())
        self.k, self.n_cmd = k, n_cmd
        self.br = nn.ModuleList(nn.Sequential(nn.Linear(hidden + 32, hidden), nn.ReLU(), nn.Linear(hidden, 4 * k))
                                for _ in range(n_cmd))
        self.v_aux = nn.Linear(hidden, 1)
        self.aux_seg = bool(aux_seg)
        if self.aux_seg:                                          # logits: [drivable, lane line]
            self.seg = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                     nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
                                     nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 2, 1))

    def forward(self, img, v, cmd_onehot, t_stop=None):
        """img N x 3 x H x W, v N (m/s), cmd_onehot N x n_cmd, t_stop N (s stopped; stop_input only) -> mu N x K x 2 (m),
        b N x K x 2 (m), v_hat N (m/s)."""
        x2 = self.f[:6](img)                                       # through layer2 (stride 8)
        z = self.red(self.f[6:](x2))
        self.seg_logits = self.seg(x2) if self.aux_seg else None
        sv = v[:, None] / V_SCALE
        if self.stop_input:
            ts = torch.zeros_like(v) if t_stop is None else t_stop
            sv = torch.cat([sv, (v < STOP_V).float()[:, None], ts[:, None] / 10.0], 1)
        zz = torch.cat([z, self.v_in(sv)], 1)
        o = torch.stack([b(zz) for b in self.br], 1)                 # N x n_cmd x 4K
        o = (o * cmd_onehot[:, :, None]).sum(1).view(-1, self.k, 4)
        mu = o[..., :2] * WP_SCALE
        if self.speed_head:                                       # o[..., 0] -> step distance residual, o[..., 1] -> heading
            vt = v[:, None].to(o.dtype) * DT_WP
            dd = nn.functional.softplus(SP_BETA * (vt + o[..., 0] * 5.0)) / SP_BETA
            th = o[..., 1]
            mu = torch.stack([torch.cumsum(dd * torch.cos(th), 1), torch.cumsum(dd * torch.sin(th), 1)], -1)
        elif self.cv_residual:
            mu = torch.stack([mu[..., 0] + v[:, None].to(mu.dtype) * self.t_k.to(mu.dtype), mu[..., 1]], -1)
        b = (nn.functional.softplus(o[..., 2:]) + 1e-3) * WP_SCALE
        return mu, b, self.v_aux(z)[:, 0] * V_SCALE


def loss_fn(mu, b, v_hat, y, v, w_aux=0.1):
    """Masked Laplace NLL in network units (y NaN = no future frame) + w_aux * L1 speed."""
    m = ~torch.isnan(y)
    yy = torch.where(m, y, mu.detach())
    l = (torch.abs(yy - mu) / b + torch.log(b / WP_SCALE)) * m
    return l.sum() / m.sum().clamp(min=1) + w_aux * torch.abs(v_hat - v).mean() / V_SCALE


def seg_loss(logits, da, ll, ok, pos_w_ll=5.0):
    """Aux distillation loss: BCE on the drivable mask + BCE (positive weight pos_w_ll, thin lines) on the lane-line mask,
    frames with ok = 0 (no target) masked out. logits N x 2 x h x w, da / ll N x h x w in {0, 1}."""
    f = nn.functional.binary_cross_entropy_with_logits
    w = ok.float()[:, None, None]
    l_da = (f(logits[:, 0], da.float(), reduction="none") * w).sum() / (w.sum() * da[0].numel()).clamp(min=1)
    l_ll = (f(logits[:, 1], ll.float(), reduction="none", pos_weight=torch.tensor(pos_w_ll, device=logits.device)) * w).sum() \
        / (w.sum() * ll[0].numel()).clamp(min=1)
    return l_da + l_ll


def onehot(cmd, n=len(CMDS)):
    return nn.functional.one_hot(cmd.long(), n).float()
