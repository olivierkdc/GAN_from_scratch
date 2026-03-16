import os
import json
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader

# ----------------------------------------
# Configuration
SAVE_DIR = "GAN_torch_output"
GEN_DIR = os.path.join(SAVE_DIR, "gen")
LOSS_DIR = os.path.join(SAVE_DIR, "loss")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(GEN_DIR, exist_ok=True)
os.makedirs(LOSS_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 128
IMAGE_SIZE = 28 * 28
LATENT_DIM = 100
HIDDEN_DIM = 256
EPOCHS = 250
LR = 2e-4

# ----------------------------------------
# Data Loading and Transformation
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # map MNIST to [-1, 1]
])
dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# ----------------------------------------
# Utility Function for saving loss plots down the line
def save_loss_plot(d_losses, g_losses, epoch, save_dir):
    plt.figure(figsize=(8, 4))
    plt.plot(d_losses, label="Discriminator Loss")
    plt.plot(g_losses, label="Generator Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"GAN Training Losses up to Epoch {epoch + 1}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"loss_epoch_{epoch + 1:03d}.png"), dpi=200)
    plt.close()

# ----------------------------------------
# Create Generator Class
class Generator(nn.Module):
    def __init__(self, latent_dim, image_dim):
        super().__init__()
        # Structure for the Generator will be as follows
        # Input -> HL1 -> HL2 -> HL3 -> Output
        self.model = nn.Sequential(
            nn.Linear(latent_dim, HIDDEN_DIM),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(HIDDEN_DIM, HIDDEN_DIM * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(HIDDEN_DIM * 2, HIDDEN_DIM * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(HIDDEN_DIM * 4, image_dim),
            nn.Tanh()  # output in [-1, 1]
        )

    def forward(self, z):
        return self.model(z)

# ----------------------------------------
# Create Discriminator Class
class Discriminator(nn.Module):
    def __init__(self, image_dim):
        super().__init__()

        # Structure for the Generator will be as follows
        # Input -> HL1 -> HL2 -> HL3 -> Output
        self.model = nn.Sequential(
            nn.Linear(image_dim, HIDDEN_DIM * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(HIDDEN_DIM * 4, HIDDEN_DIM * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(HIDDEN_DIM * 2, HIDDEN_DIM),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(HIDDEN_DIM, 1)
            # Since we will leverage BCEWithLogitsLoss from nn, we do not need a Sigmoid Function
            # https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
        )

    def forward(self, x):
        return self.model(x)

# ----------------------------------------
# Initialization of Models & Params
G = Generator(LATENT_DIM, IMAGE_SIZE).to(DEVICE)
D = Discriminator(IMAGE_SIZE).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer_G = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
optimizer_D = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))

# Fixed noise for consistent samples across epochs
fixed_noise = torch.randn(64, LATENT_DIM, device=DEVICE)

# initialize lists to store losses for the Discriminator and the Generator
d_losses = []
g_losses = []

# ----------------------------------------
# Training! 
for epoch in range(EPOCHS):
    # initialize losses
    epoch_d_loss = 0.0
    epoch_g_loss = 0.0
    num_batches = 0

    for batch_idx, (real_imgs, _) in enumerate(loader):
        real_imgs = real_imgs.view(-1, IMAGE_SIZE).to(DEVICE)
        batch_size = real_imgs.size(0)

        real_labels = torch.ones(batch_size, 1, device=DEVICE)
        fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

        # ---------------------------------
        # Train Discriminator
        noise = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
        fake_imgs = G(noise)

        D_real = D(real_imgs)
        D_fake = D(fake_imgs.detach())

        loss_real = criterion(D_real, real_labels)
        loss_fake = criterion(D_fake, fake_labels)

        # Average the Loss between real and fake samples 
        loss_D = (loss_real + loss_fake) / 2

        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()

        # ---------------------------------
        # Train Generator
        noise = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
        fake_imgs = G(noise)
        output = D(fake_imgs)

        # Generator wants discriminator to predict "real" for fake images
        loss_G = criterion(output, real_labels)

        optimizer_G.zero_grad()
        loss_G.backward()
        optimizer_G.step()

        # Accumulate Loss
        epoch_d_loss += loss_D.item()
        epoch_g_loss += loss_G.item()
        num_batches += 1

        if batch_idx % 200 == 0:
            print(
                f"Epoch [{epoch+1}/{EPOCHS}] "
                f"Batch [{batch_idx}/{len(loader)}] "
                f"Loss D: {loss_D.item():.4f}, Loss G: {loss_G.item():.4f}"
            )
    
    avg_d_loss = epoch_d_loss / num_batches
    avg_g_loss = epoch_g_loss / num_batches

    d_losses.append(avg_d_loss)
    g_losses.append(avg_g_loss)

    # Save samples after each epoch
    with torch.no_grad():
        fake_samples = G(fixed_noise).reshape(-1, 1, 28, 28)
        # map back from [-1, 1] to [0, 1]
        fake_samples = (fake_samples + 1) / 2
        save_image(fake_samples, f"{GEN_DIR}/epoch_{epoch}.png", nrow=8)

    # Save plot of average batch loss
    save_loss_plot(d_losses, g_losses, epoch, LOSS_DIR)

print("Training complete.")