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
