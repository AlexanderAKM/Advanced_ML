# Interactive python script to get an understanding of VAE's, they're actually really simple it seems coding-wise
# Gotten directly from https://github.com/pytorch/examples/blob/main/vae/main.py
# But made a bit more flexible

# %%
import argparse
import torch
import torch.utils.data
from torch import nn, optim, seed
from torch.nn import functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image
import matplotlib.pyplot as plt
import numpy as np
import random

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 4
BATCH_SIZE = 128
SEED = 1992357

# Set random seeds for reproducibility
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)  
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# %%
train_dataset = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())
test_dataset = datasets.MNIST("../data", train=False, download=True, transform=transforms.ToTensor())

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
# %%
# Class of VAE
class VAE(nn.Module):
    def __init__(self, dim_image):
        super().__init__()

        self.layer1 = nn.Linear(dim_image ** 2, 400)
        self.layer21 = nn.Linear(400, 20) # For mean
        self.layer22 = nn.Linear(400, 20) # For variance
        self.layer3 = nn.Linear(20, 400)
        self.layer4 = nn.Linear(400, dim_image ** 2)

    def encode(self, x):
        h1 = F.relu(self.layer1(x))
        return self.layer21(h1), self.layer22(h1)

    def reparametrize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std) # from standard normal distribution
        return mu + eps * std

    def decode(self, z):
        h3 = F.relu(self.layer3(z))
        return torch.sigmoid(self.layer4(h3))

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparametrize(mu, logvar)
        return self.decode(z), mu, logvar

# %%
model = VAE(train_dataset.data[0, :, :].shape[0]).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
# %%
def loss_function(recon_x, x, mu, logvar):
   
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return BCE + KLD
# %%
def train(epoch):
    model.train()
    train_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(DEVICE)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data)
        loss = loss_function(recon_batch, data, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
        if batch_idx % 10 == 0:
                    print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                        epoch, batch_idx * len(data), len(train_loader.dataset),
                        100. * batch_idx / len(train_loader),
                        loss.item() / len(data)))

    print('====> Epoch: {} Average loss: {:.4f}'.format(
          epoch, train_loss / len(train_loader.dataset)))
# %%
for epoch in range(1, EPOCHS + 1):
    train(epoch)
# %%
# Random example picture 
single_image = train_dataset.data[1, :, :].float().unsqueeze(0).to(DEVICE) 
with torch.no_grad():
    reconstruction, mu, logvar = model(single_image)
print(f"Original image shape: {single_image.shape}")
print(f"Reconstruction shape: {reconstruction.shape}")
reconstruction.view(28, 28).shape
# %%
plt.imshow(reconstruction.cpu().detach().view(28, 28), cmap="grey")
# %%
plt.imshow(train_dataset.data[1, :, :], cmap="grey")
# %%
