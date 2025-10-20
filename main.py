# Interactive python script to get an understanding of VAE's, they're actually really simple it seems coding-wise

# %%
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.utils.data
from torch import optim
from torchvision import datasets, transforms
from torch.nn import functional as F
import numpy as np
import pandas as pd

from vae_utils import VAE, ConvVAE, train, train_and_save_model
from utils import plot_example, analyze_dataset_diversity
from causality import run_intervention_analysis


# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 10
BATCH_SIZE = 256

# %%
train_dataset = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())
test_dataset = datasets.MNIST("../data", train=False, download=True, transform=transforms.ToTensor())

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# %%
# Dataset Diversity Analysis - higher score = more diverse dataset
mnist_diversity = analyze_dataset_diversity(train_dataset, device=DEVICE, n_samples=10)
print(f"MNIST diversity: {mnist_diversity:.4f}")

# %%
# Compare 5 grayscale datasets
from torchvision.datasets import Omniglot

datasets_to_compare = {
    'MNIST': datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'FashionMNIST': datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'KMNIST': datasets.KMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'EMNIST': datasets.EMNIST("../data", split='balanced', train=True, download=True, transform=transforms.ToTensor()),
    'Omniglot': Omniglot("../data", background=True, download=True, transform=transforms.ToTensor())
}

print("\nDataset Diversity Comparison:")
print("-" * 40)
results = {}
for name, ds in datasets_to_compare.items():
    div = analyze_dataset_diversity(ds, device=DEVICE, n_samples=3)
    print(f"{name:15} {div:.4f}")
    results[name] = div
print("-" * 40)

print(results)

# %%
model = VAE(train_dataset.data[0, :, :].shape[0]).to(DEVICE)
model = train_and_save_model(model, train_loader, DEVICE, "models/mnist_vae_model.pth", epochs=EPOCHS, loss_function="bce")

# %%
# Load model if needed
# model = torch.load('models/mnist_vae_model.pth', map_location=DEVICE, weights_only=False)

# %%
# Plotting test example
plot_example(test_dataset, DEVICE, model)

# %%
# Intervention analysis for MNIST
mean_recon_sample_mnist, mean_recon_mean_mnist, means_intervention_mnist, ratio_per_dim_mnist = run_intervention_analysis(model, test_dataset, DEVICE, n_samples=100)
print(f"MNIST - Sample: {mean_recon_sample_mnist:.4f}, Mean: {mean_recon_mean_mnist:.4f}")
print(f"Ratio sum: {sum(ratio_per_dim_mnist):.4f}, Significant dims (>0.075): {sum([r > 0.075 for r in ratio_per_dim_mnist])}")
# Interestingly, here the sum of the ratios is higher than for fashionmnist,
# could that be because this dataset is simpler so there is less interaction
# in the latent space?
# %%
# Now for FashionMNIST
train_FMNIST = datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor())
test_FMNIST = datasets.FashionMNIST("../data", train=False, download=True, transform=transforms.ToTensor())
train_loader_FMNIST = torch.utils.data.DataLoader(train_FMNIST, batch_size=BATCH_SIZE, shuffle=True)
test_loader_FMNIST = torch.utils.data.DataLoader(test_FMNIST, batch_size=BATCH_SIZE, shuffle=False)

# %%
fmnist_model = VAE(train_FMNIST.data[0, :, :].shape[0]).to(DEVICE)
fmnist_model = train_and_save_model(fmnist_model, train_loader_FMNIST, DEVICE, "models/fmnist_vae_model.pth", epochs=EPOCHS, loss_function="bce")

# %%
# Load model if needed
# fmnist_model = torch.load("models/fmnist_vae_model.pth", map_location=DEVICE, weights_only=False)
# %%
plot_example(test_FMNIST, DEVICE, fmnist_model)

# %%
# Intervention analysis for FashionMNIST
mean_recon_sample_fmnist, mean_recon_mean_fmnist, means_intervention_fmnist, ratio_per_dim_fmnist = run_intervention_analysis(fmnist_model, test_FMNIST, DEVICE, n_samples=100)
print(f"FashionMNIST - Sample: {mean_recon_sample_fmnist:.4f}, Mean: {mean_recon_mean_fmnist:.4f}")
print(f"Ratio sum: {sum(ratio_per_dim_fmnist):.4f}, Significant dims (>0.075): {sum([r > 0.075 for r in ratio_per_dim_fmnist])}")
print(f"Variance comparison - FMNIST: {np.var(means_intervention_fmnist):.6f}, MNIST: {np.var(means_intervention_mnist):.6f}")
# Actually really interesting to see that here we also see that there is interaction
# in the dimensions which reduces reconstruction error, because in this case 
# it's around 0.957 total explanation


# %%
# Now we're trying the better model with better training
conv_model = ConvVAE(latent_dim=20, img_channels=1).to(DEVICE)
conv_model = train_and_save_model(conv_model, train_loader_FMNIST, DEVICE, "models/fmnist_convvae_model.pth", epochs=10, lr=5e-4, loss_function="bce", beta="warmup", use_scheduler=True)

# %%
plot_example(test_FMNIST, DEVICE, conv_model)
# %%
