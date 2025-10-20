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

class ConvVAE(nn.Module):
    def __init__(self, latent_dim=20, img_channels=1):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=4, stride=2, padding=1),  # → (32, 14, 14)
            nn.BatchNorm2d(32), 
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # → (64, 7, 7)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # → (128, 7, 7)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        
        self.flatten_size = 128 * 7 * 7
        
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
        self.fc_decode = nn.Linear(latent_dim, self.flatten_size)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # (128, 7, 7) → (64, 14, 14)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # → (32, 28, 28)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, img_channels, kernel_size=3, padding=1),  # → (1, 28, 28)
            nn.Sigmoid()  # Squash to [0, 1] range for pixel values
        )
    
    def encode(self, x):
        h = self.encoder_conv(x)  # (batch, 128, 7, 7)
        h = h.view(-1, self.flatten_size)  # (batch, 6272)
        
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar
    
    def reparametrize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)  # sigma = exp(0.5 * log(sigma^2))
        eps = torch.randn_like(std)     # Sample from N(0, 1)
        return mu + eps * std
    
    def decode(self, z):
        h = self.fc_decode(z)  # (batch, 6272)
        h = h.view(-1, 128, 7, 7)  # (batch, 128, 7, 7)
        reconstruction = self.decoder_conv(h)  # (batch, 1, 28, 28)
        return reconstruction
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, z, mu, logvar

def bce_loss_function(recon_x, x, mu, logvar, beta=1.0):
    # Flatten both to handle spatial (B,C,H,W) or flat (B,D) inputs
    BCE = F.binary_cross_entropy(recon_x.flatten(1), x.flatten(1), reduction='sum')
    
    # KL divergence between q(z|x) and N(0,1)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return BCE + beta * KLD

def mse_loss_function(recon_x, x, mu, logvar, beta=1.0):
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    MSE = F.mse_loss(recon_x.flatten(1), x.flatten(1), reduction='sum') 
    
    return MSE + beta * KLD

# %%
def train(epoch, model, train_loader, device, optimizer, loss_function="mse", beta=1.0, verbose=True):
    """
    Training loop for VAE.
    
    Args:
        epoch: current epoch number
        model: VAE model
        train_loader: DataLoader for training data
        device: device to train on
        optimizer: optimizer (e.g., Adam)
        loss_function: "bce" or "mse"
        beta: weight for KLD term (use <1 for warmup, >1 for disentanglement)
        verbose: whether to print progress
    """
    model.train()
    train_loss = 0
    recon_loss_total = 0
    kld_loss_total = 0
    
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        recon_batch, z, mu, logvar = model(data)
        
        # Compute reconstruction and KLD separately for tracking
        if loss_function == "bce":
            recon_loss = F.binary_cross_entropy(recon_batch.flatten(1), data.flatten(1), reduction='sum')
        elif loss_function == "mse":
            recon_loss = F.mse_loss(recon_batch.flatten(1), data.flatten(1), reduction='sum')
        else:
            raise ValueError(f"Unknown loss function: {loss_function}")
        
        kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Total loss with beta weighting
        loss = recon_loss + beta * kld_loss
        
        loss.backward()
        train_loss += loss.item()
        recon_loss_total += recon_loss.item()
        kld_loss_total += kld_loss.item()
        optimizer.step()
        
        if verbose and batch_idx % 100 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.2f}\tRecon: {:.2f}\tKLD: {:.2f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader),
                loss.item() / len(data),
                recon_loss.item() / len(data),
                kld_loss.item() / len(data)))

    n_samples = len(train_loader.dataset)
    avg_loss = train_loss / n_samples
    avg_recon = recon_loss_total / n_samples
    avg_kld = kld_loss_total / n_samples
    
    if verbose:
        print('====> Epoch: {} | Avg Loss: {:.4f} | Recon: {:.4f} | KLD: {:.4f} | Beta: {:.3f}'.format(
            epoch, avg_loss, avg_recon, avg_kld, beta))
    
    return avg_loss, avg_recon, avg_kld

def train_and_save_model(model, train_loader, device, save_path, epochs=10, lr=1e-3, loss_function="bce", beta=1.0, use_scheduler=False):
    """Train a VAE model and save it.
    
    Args:
        model: VAE or ConvVAE model
        train_loader: DataLoader for training data
        device: device to train on
        save_path: path to save the model
        epochs: number of training epochs
        lr: learning rate
        loss_function: "bce" or "mse"
        beta: KLD weight (can be single value or "warmup" for gradual increase)
        use_scheduler: whether to use ReduceLROnPlateau scheduler
        verbose: whether to print progress
    """
    from torch import optim
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5) if use_scheduler else None
    
    for epoch in range(1, epochs + 1):
        current_beta = min(1.0, epoch / epochs) if beta == "warmup" else beta
        avg_loss, avg_recon, avg_kld = train(epoch, model, train_loader, device, optimizer, loss_function, current_beta, verbose)
        if scheduler:
            scheduler.step(avg_loss)
    
    torch.save(model, save_path)
    print(f"Model saved to {save_path}")
    
    return model