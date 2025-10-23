# Gotten directly from https://github.com/pytorch/examples/blob/main/vae/main.py
# But made a bit more flexible

import torch
from torch.nn import functional as F
import os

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
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5) if use_scheduler else None
    
    for epoch in range(1, epochs + 1):
        current_beta = min(1.0, epoch / epochs) if beta == "warmup" else beta
        avg_loss, avg_recon, avg_kld = train(epoch, model, train_loader, device, optimizer, loss_function, current_beta)
        if scheduler:
            scheduler.step(avg_loss)
    
    torch.save(model, save_path)
    print(f"Model saved to {save_path}")
    
    return model
    