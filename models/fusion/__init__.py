from .encoder import *
from .decoder import *


class FusionNet(nn.Module):
    def __init__(self, img_size, model_type="SwinViTLight"):
        super().__init__()
        if model_type == "SwinViTLight":
            self.encoder = SwinViTLight(img_size)
            self.decoder = CNNHead(in_channels=[60, 60, 60])

    def forward(self, x, y):
        out = self.encoder(x, y)
        inputs = [torch.cat([x, y], dim=1)]
        for cp in out:
            inputs.append(cp)
        out = self.decoder(inputs)

        return out


if __name__ == "__main__":
    import torch
    from timm.utils import random_seed
    random_seed(6)

    device = torch.device('cuda')

    model = FusionNet(img_size=(640, 480)).to(device)

    x = torch.randn(1, 3, 640, 480).to(device)
    y = torch.randn(1, 3, 640, 480).to(device)
    out = model(x, y)
    print(out.shape)   

