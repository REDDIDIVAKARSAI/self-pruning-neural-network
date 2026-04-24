import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from app.model import Net
from app.config import *
from app.utils import set_seed, log

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data():
    transform = transforms.ToTensor()

    train = torchvision.datasets.CIFAR10(
        './data',
        train=True,
        download=True,
        transform=transform
    )

    test = torchvision.datasets.CIFAR10(
        './data',
        train=False,
        download=True,
        transform=transform
    )

    # ✅ FIX: num_workers = 0 (important for Windows + FastAPI)
    train_loader = torch.utils.data.DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = torch.utils.data.DataLoader(
        test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader


def train_single(lambda_val):
    set_seed()

    train_loader, test_loader = get_data()

    model = Net().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)

            cls_loss = loss_fn(out, y)
            sparse_loss = torch.sum(model.all_gates())

            loss = cls_loss + lambda_val * sparse_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        log(f"[λ={lambda_val}] Epoch {epoch+1} Loss: {total_loss:.2f}")

    return model, test_loader