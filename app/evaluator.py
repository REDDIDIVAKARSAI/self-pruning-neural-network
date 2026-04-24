import torch

# ✅ FIX for matplotlib thread issue (MUST be before pyplot import)
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from app.utils import compute_sparsity, save_json


def evaluate(model, loader):
    device = next(model.parameters()).device
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)

            total += y.size(0)
            correct += (pred == y).sum().item()

    acc = 100 * correct / total
    gates = model.all_gates()

    sparsity = compute_sparsity(gates)

    # ✅ detach before converting to numpy (critical fix)
    return acc, sparsity, gates.detach().cpu().numpy()


def save_outputs(results, gates):
    save_json(results, "outputs/results.json")

    # ✅ Safe plotting
    plt.figure(figsize=(6, 4))
    plt.hist(gates, bins=50)
    plt.title("Gate Value Distribution")
    plt.xlabel("Gate Value")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("outputs/gate_hist.png")
    plt.close()