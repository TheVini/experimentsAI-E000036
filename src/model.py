import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ste(w, q):
    """Straight-through estimator: forward uses q, backward passes the gradient to the latent weight w."""
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w| over the tensor, weights rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


def maybe_q(w, tern):
    return ste(w, quant_absmean(w.float()).to(w.dtype)) if tern else w


def hamilton_weight(r, i, j, k):
    """Block weight of the Hamilton product. Channels are ordered [real | i | j | k], each a contiguous block."""
    rows = [torch.cat([r, -i, -j, -k], dim=1),
            torch.cat([i, r, -k, j], dim=1),
            torch.cat([j, k, r, -i], dim=1),
            torch.cat([k, -j, i, r], dim=1)]
    return torch.cat(rows, dim=0)


class QuatLinear(nn.Module):
    """Quaternion linear layer, 1/4 of the parameters of a real layer of the same width. With tern=True the four component tensors are
    jointly absmean-ternarized (one scale per layer) before the Hamilton block weight is built."""

    def __init__(self, d_in, d_out, init_mult=1.0, tern=False):
        super().__init__()
        assert d_in % 4 == 0 and d_out % 4 == 0
        std = init_mult * math.sqrt(2.0 / d_in)
        self.w = nn.Parameter(torch.randn(4, d_out // 4, d_in // 4) * std)
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.tern = tern

    def forward(self, x):
        return F.linear(x, hamilton_weight(*maybe_q(self.w, self.tern)), self.bias)


class QuatConv(nn.Module):
    def __init__(self, c_in, c_out, k=3, padding=1, tern=False):
        super().__init__()
        assert c_in % 4 == 0 and c_out % 4 == 0
        std = math.sqrt(2.0 / (c_in * k * k))
        self.w = nn.Parameter(torch.randn(4, c_out // 4, c_in // 4, k, k) * std)
        self.padding = padding
        self.tern = tern

    def forward(self, x):
        return F.conv2d(x, hamilton_weight(*maybe_q(self.w, self.tern)), padding=self.padding)


class RealConv(nn.Conv2d):
    def __init__(self, cin, cout, tern=False):
        super().__init__(cin, cout, 3, padding=1, bias=False)
        self.tern = tern

    def forward(self, x):
        return self._conv_forward(x, maybe_q(self.weight, self.tern), self.bias)


class RealLinear(nn.Linear):
    def __init__(self, i, o, init_mult=1.0, tern=False):
        super().__init__(i, o)
        nn.init.normal_(self.weight, std=init_mult * math.sqrt(2.0 / i)); nn.init.zeros_(self.bias)
        self.tern = tern

    def forward(self, x):
        return F.linear(x, maybe_q(self.weight, self.tern), self.bias)


ARMS = {  # (quaternion layers?, ternary weights?, width multiplier)
    "real_half": (False, False, 0.5),
    "quat": (True, False, 1.0),
    "real_half_tern": (False, True, 0.5),
    "quat_tern": (True, True, 1.0),
}


class Net(nn.Module):
    """CNN of E000009: conv 64-64-128-128, 2-layer head of width 256, classifier; convs 2-4 and the two head layers are real or quaternion,
    full precision or ternary, according to the arm (the real arms at half width, 32-32-64-64 and head 128, match the parameter count of
    the quaternion arms); the first conv (3 input channels), the final classifier and all BatchNorm layers stay full-precision real."""

    def __init__(self, arm, init_mult=1.0):
        super().__init__()
        quat, tern, wm = ARMS[arm]
        c = lambda n: int(round(n * wm))

        def conv(cin, cout, pool):
            L = [QuatConv(cin, cout, tern=tern) if quat else RealConv(cin, cout, tern=tern), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return L + ([nn.MaxPool2d(2)] if pool else [])

        first = [nn.Conv2d(3, c(64), 3, padding=1, bias=False), nn.BatchNorm2d(c(64)), nn.ReLU(inplace=True)]
        self.trunk = nn.Sequential(*first, *conv(c(64), c(64), True), *conv(c(64), c(128), True), *conv(c(128), c(128), True),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        w = c(256)
        lin = (lambda i, o: QuatLinear(i, o, init_mult, tern)) if quat else (lambda i, o: RealLinear(i, o, init_mult, tern))
        self.head = nn.Sequential(lin(c(128), w), nn.BatchNorm1d(w), nn.ReLU(inplace=True), lin(w, w), nn.BatchNorm1d(w), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(w, 10)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))


def param_counts(arm):
    """(total parameters, parameters of the swapped layers = convs 2-4 and the two head layers), counting latent weights."""
    m = Net(arm)
    total = sum(p.numel() for p in m.parameters())
    swapped = sum(p.numel() for mod in m.modules() if isinstance(mod, (QuatConv, QuatLinear, RealConv, RealLinear)) for p in mod.parameters() if p.dim() > 1)
    swapped -= 0
    return total, swapped
