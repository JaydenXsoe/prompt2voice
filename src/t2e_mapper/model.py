import torch, torch.nn as nn

class MLPProjector(nn.Module):
    def __init__(self, text_dim=384, spk_dim=192, hidden=512, layers=2, dropout=0.1):
        super().__init__()
        mods = []
        in_d = text_dim
        for i in range(layers-1):
            mods += [nn.Linear(in_d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            in_d = hidden
        mods += [nn.Linear(in_d, spk_dim)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):  # x: [B, text_dim]
        return self.net(x)

class CosineLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.cos = nn.CosineEmbeddingLoss()

    def forward(self, pred, target):
        y = pred.new_ones(pred.size(0))
        return self.cos(pred, target, y)
