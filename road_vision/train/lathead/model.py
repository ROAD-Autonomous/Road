"""R35 lateral head models (torch). Output layer: 3 means + 3 Laplace scales in normalised units; Physical() wraps a
model so the exported ONNX gives mu (e m, psi rad, W m) and b (Laplace scale, same units) directly.
  tiny: 4 stride-2 conv blocks + positional head, ~0.2 M params, laptop CPU baseline;
  r18:  torchvision ResNet-18 trunk (ImageNet weights with --pretrained) + positional head, ~11 M params, the DGX model."""
import torch
import torch.nn as nn

SCALE = (1.0, 0.05, 1.0)        # e m, psi rad (~20x smaller), W m
OFFSET = (0.0, 0.0, 3.5)        # W centred on a typical lane-centre -> right edge (half lane + shoulder)


def _hw(input_hw, n_down):
    h, w = input_hw
    for _ in range(n_down):
        h, w = (h + 1) // 2, (w + 1) // 2
    return h, w


class PosHead(nn.Module):
    """1x1 conv to a few channels, then flatten the whole map: keeps WHERE the lane is (a global average pool would throw
    away the horizontal position that e is about)."""

    def __init__(self, c_in, hw, c_mid=16, hidden=128):
        super().__init__()
        self.red = nn.Sequential(nn.Conv2d(c_in, c_mid, 1), nn.BatchNorm2d(c_mid), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_mid * hw[0] * hw[1], hidden), nn.ReLU(), nn.Linear(hidden, 6))

    def forward(self, f):
        return self.fc(self.red(f))


class Tiny(nn.Module):
    def __init__(self, input_hw=(72, 224)):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(c(3, 16), c(16, 32), c(32, 64), c(64, 96))
        self.h = PosHead(96, _hw(input_hw, 4))

    def forward(self, x):
        return self.h(self.f(x))


class R18(nn.Module):
    def __init__(self, input_hw=(72, 224), pretrained=False):
        super().__init__()
        import torchvision
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.f = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        self.h = PosHead(512, _hw(input_hw, 5), c_mid=32, hidden=256)

    def forward(self, x):
        return self.h(self.f(x))


def build(name, pretrained=False, input_hw=(72, 224)):
    if name == "tiny":
        return Tiny(tuple(input_hw))
    if name == "r18":
        return R18(tuple(input_hw), pretrained)
    raise ValueError(f"unknown model {name!r} (tiny | r18)")


def split_out(o):
    """raw 6 -> (mu_n, b_n) normalised."""
    return o[:, :3], nn.functional.softplus(o[:, 3:]) + 1e-3


def nll(o, y_n, w=(1.0, 1.0, 0.5)):
    """Masked heteroscedastic Laplace NLL |y - mu| / b + log b (y_n normalised, NaN = no label)."""
    mu, b = split_out(o)
    m = ~torch.isnan(y_n)
    y = torch.where(m, y_n, mu.detach())
    l = (torch.abs(y - mu) / b + torch.log(b)) * torch.tensor(w, device=o.device)
    return (l * m).sum() / m.sum().clamp(min=1)


def normalise(y):
    return (y - torch.tensor(OFFSET, device=y.device)) / torch.tensor(SCALE, device=y.device)


class Physical(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("scale", torch.tensor(SCALE))
        self.register_buffer("offset", torch.tensor(OFFSET))

    def forward(self, img):
        mu, b = split_out(self.net(img))
        return mu * self.scale + self.offset, b * self.scale
