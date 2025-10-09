# Gotten directly from https://github.com/pytorch/examples/blob/main/vae/main.py
# But made a bit more flexible


import torch
import torch.nn as nn
from torch.nn import functional as F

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
        return self.decode(z), z, mu, logvar

def bce_loss_function(recon_x, x, mu, logvar):

    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return BCE + KLD

def mse_loss_function(recon_x, x, mu, logvar):
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    MSE = F.mse_loss(recon_x, x.view(-1, 784), reduction='sum') 
    
    return MSE + KLD

# %%
def train(epoch, model, train_loader, device, optimizer, loss_function = "mse"):
    model.train()
    train_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        recon_batch, z, mu, logvar = model(data)
        if loss_function == "bce":
            loss = bce_loss_function(recon_batch, data, mu, logvar)
        if loss_function == "mse":
            loss = mse_loss_function(recon_batch, data, mu, logvar)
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