import os
import json
import torch
import random
import numpy as np
from datetime import datetime


def ensure_dir(path="outputs"):
    if not os.path.exists(path):
        os.makedirs(path)


def save_model(model, path="outputs/model.pt"):
    ensure_dir()
    torch.save(model.state_dict(), path)


def save_json(data, path):
    ensure_dir()
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_sparsity(gates, threshold=1e-2):
    return (gates < threshold).float().mean().item() * 100