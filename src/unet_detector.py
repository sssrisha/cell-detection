import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Conv-BN-ReLU x2 with a skip connection (Unit 1/2 residual block)."""
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.act(y + self.skip(x))


class UNetDetector(nn.Module):
    """Compact U-Net: 3 encoder levels, bottleneck, 3 decoder levels.
    forward() returns LOGITS (use BCEWithLogits for training).
    heatmap() returns sigmoid probabilities (use for inference)."""
    def __init__(self, in_ch=3, base=16):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3 = ResBlock(in_ch, b), ResBlock(b, 2*b), ResBlock(2*b, 4*b)
        self.pool = nn.MaxPool2d(2)
        self.bott = ResBlock(4*b, 8*b)
        self.u3 = nn.ConvTranspose2d(8*b, 4*b, 2, stride=2)
        self.d3 = ResBlock(8*b, 4*b)
        self.u2 = nn.ConvTranspose2d(4*b, 2*b, 2, stride=2)
        self.d2 = ResBlock(4*b, 2*b)
        self.u1 = nn.ConvTranspose2d(2*b, b, 2, stride=2)
        self.d1 = ResBlock(2*b, b)
        self.out = nn.Conv2d(b, 1, 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        z = self.bott(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(z), e3], 1))   # skip connection
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)

    @torch.no_grad()
    def heatmap(self, x):
        return torch.sigmoid(self.forward(x))


if __name__ == "__main__":
    m = UNetDetector()
    print(m(torch.randn(2, 3, 256, 256)).shape)  # expect (2, 1, 256, 256)