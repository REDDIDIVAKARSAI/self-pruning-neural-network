import torch
import torch.nn as nn


class PrunableLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_f))
        self.gate_scores = nn.Parameter(torch.randn(out_f, in_f))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        return torch.matmul(x, (self.weight * gates).t()) + self.bias

    def gates(self):
        return torch.sigmoid(self.gate_scores)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = PrunableLinear(3072, 512)
        self.l2 = PrunableLinear(512, 256)
        self.l3 = PrunableLinear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.l1(x))
        x = self.relu(self.l2(x))
        return self.l3(x)

    def all_gates(self):
        return torch.cat([
            self.l1.gates().view(-1),
            self.l2.gates().view(-1),
            self.l3.gates().view(-1)
        ])