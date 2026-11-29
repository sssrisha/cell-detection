import torch
import torch.nn as nn
from src.unet_detector import ResBlock


class CNNClassifier(nn.Module):
    """Residual CNN + MLP head for crops (e.g. 64x64)."""
    def __init__(self, num_classes=2, in_ch=3, base=32, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            ResBlock(base, base), nn.MaxPool2d(2),
            ResBlock(base, 2*base), nn.MaxPool2d(2),
            ResBlock(2*base, 4*base))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(          # MLP head
            nn.Flatten(),
            nn.Linear(4*base, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes))
        self.apply(self._init)

    @staticmethod
    def _init(m):                            # He initialisation
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.gap(self.features(self.stem(x))))


if __name__ == "__main__":
    print(CNNClassifier(3)(torch.randn(4, 3, 64, 64)).shape)  # (4, 3)