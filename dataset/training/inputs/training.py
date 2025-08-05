import os
import json
import torch
import wandb
wandb.login(key="ur-own-key")
import random
from PIL import Image
from torchvision import transforms
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from model import UNetWithConditioning


color_dict = {
    "cyan": 0,
    "purple": 1,
    "magenta": 2,
    "green": 3,
    "red": 4,
    "blue": 5,
    "yellow": 6,
    "orange": 7}

num_colors = len(color_dict)


transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# Dataset
class PolygonDataset(Dataset):
    def __init__(self, data_path, transform):
        with open(os.path.join(data_path, "data.json"), "r") as f:
            self.data = json.load(f)
        self.input_dir = os.path.join(data_path, "inputs")
        self.output_dir = os.path.join(data_path, "outputs")
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        input_img = Image.open(os.path.join(self.input_dir, entry["input_polygon"])).convert("RGB")
        target_img = Image.open(os.path.join(self.output_dir, entry["output_image"])).convert("RGB")
        color_id = torch.tensor(color_dict[entry["colour"]])

        return self.transform(input_img), color_id, self.transform(target_img)

# Hyperparameters
BATCH_SIZE = 16
EPOCHS = 20
LR = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model
model = UNetWithConditioning(color_vocab_size=num_colors, color_embed_dim=32).to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# Data
train_dataset = PolygonDataset(
    "C:/Users/souma/OneDrive/Desktop/Unet/dataset/training", transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# WandB
wandb.init(project="ayna-unet", name="polygon-color-unet")
wandb.config.update({
    "epochs": EPOCHS,
    "lr": LR,
    "batch_size": BATCH_SIZE
})

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for x, c, y in train_loader:
        x, c, y = x.to(DEVICE), c.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x, c)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    wandb.log({"epoch": epoch + 1, "loss": avg_loss})
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

save_path = "C:/Users/souma/OneDrive/Desktop/Unet/unet_model.pth"

try:
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to: {save_path}")
    wandb.save(save_path)  # (Optional) Upload checkpoint to wandb too
except Exception as e:
    print(f"Failed to save model: {e}")



