import torch
import torch.nn as nn
import os
from model import Model
from data import get_mnist_loader as get_dataloader
from utils import start_timer, end_timer, log_gpu_memory



if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print("Using device:", device)

batch_size = 64
train_loader = get_dataloader(batch_size=batch_size)

input_size = 28 * 28
hidden_size = 128
output_size = 10

model = Model(input_size, hidden_size, output_size)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

checkpoint_path = "checkpoints/ckpt.pt"
start_epoch = 0

if os.path.exists(checkpoint_path):
    print("Loading checkpoint...")
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint["epoch"] + 1


num_epochs = 3

for epoch in range(start_epoch, num_epochs):
    print(f"Epoch {epoch+1}/{num_epochs}")

    for batch_idx, (images, labels) in enumerate(train_loader):

        start_time = start_timer()

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        elapsed = end_timer(start_time)

        print(f"Batch {batch_idx} | Loss: {loss.item():.4f} | Time: {elapsed:.4f}s")
        log_gpu_memory()
    os.makedirs("checkpoints", exist_ok=True)

    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict()
    }, checkpoint_path)

    print("Checkpoint saved.")
