# Interactive python script to get all the results. Once stuff is developed, it's put in functions.

# %%
import torch
import torch.utils.data
from torchvision import datasets, transforms
import numpy as np

from vae.vae_models import VAE, ConvVAE
from vae.vae_training import train_and_save_model
from utils import plot_example, analyze_dataset_diversity
from archive.causality import run_intervention_analysis
from controlled_experiment import run_controlled_experiment

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 40
BATCH_SIZE = 256

DEVICE


# %%
# CONTROLLED EXPERIMENT - Option 1: Fully deterministic (for debugging)
# Use this to verify everything is reproducible - all runs should give IDENTICAL results
results_debug = run_controlled_experiment(
    device=DEVICE,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    n_diversity_samples=200,
    n_intervention_samples=1000,
    threshold=0.075,
    base_dataset_seed=2810,
    training_seed=2810,
    n_runs=1,  # Few runs since they should all be identical
    vary_dataset_seed=False  # ← Keep everything the same
)

# %%
# CONTROLLED EXPERIMENT - Option 2: Vary dataset samples (for real experiment)
# Each run samples a different dataset (different classes/samples), trains a model, evaluates once
# This measures variance due to which specific dataset samples are chosen
results_controlled, summary_controlled = run_controlled_experiment(
    device=DEVICE,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    n_diversity_samples=200,  # SSIM is expensive
    n_intervention_samples=300,  # Reduced from 2000 - still statistically valid!
    threshold=0.075,
    base_dataset_seed=2810,
    training_seed=2810,
    n_runs=10,  # Number of different dataset samples per configuration
    vary_dataset_seed=True  # ← Vary dataset per run
)



# %%
# In Python or a new cell in main.py
from controlled_experiment import SubsetByClass
from torchvision import datasets, transforms

mnist = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())

# Test with seed 2810
print("=" * 80)
print("Seed 2810:")
print("=" * 80)
subset_1c = SubsetByClass(mnist, n_classes=1, samples_per_class=1000, seed=2810)
subset_5c = SubsetByClass(mnist, n_classes=5, samples_per_class=200, seed=2810)









# %%
# INDIVIDUAL EXPERIMENTS (for development and testing)
# Quick dataset diversity comparison
from torchvision.datasets import Omniglot

datasets_to_compare = {
    'MNIST': datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'FashionMNIST': datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'KMNIST': datasets.KMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'EMNIST': datasets.EMNIST("../data", split='balanced', train=True, download=True, transform=transforms.ToTensor()),
    'Omniglot': Omniglot("../data", background=True, download=True, transform=transforms.ToTensor())
}

print("\nQuick Dataset Diversity Comparison:")
print("-" * 40)
for name, ds in datasets_to_compare.items():
    div = analyze_dataset_diversity(ds, device=DEVICE, n_samples=100)
    print(f"{name:15} {div:.6f}")
print("-" * 40)

# %%
# Single dataset training and analysis (MNIST example)
train_dataset = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())
test_dataset = datasets.MNIST("../data", train=False, download=True, transform=transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

model = VAE(28).to(DEVICE)
model = train_and_save_model(model, train_loader, DEVICE, "models/mnist_vae_model.pth", epochs=EPOCHS, loss_function="bce")
plot_example(test_dataset, DEVICE, model)

mean_sample, mean_mean, means_intervention, ratios = run_intervention_analysis(model, test_dataset, DEVICE, n_samples=100)
print(f"\nMNIST Results:")
print(f"  Sample: {mean_sample:.6f}, Mean: {mean_mean:.6f}, Diff: {mean_sample - mean_mean:.6f}")
print(f"  Ratio sum: {sum(ratios):.4f}, Significant dims: {sum([r > 0.075 for r in ratios])}/20")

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

conv_model = ConvVAE(latent_dim=20, img_channels=1).to(DEVICE)
conv_model = train_and_save_model(conv_model, train_loader_FMNIST, DEVICE, "models/fmnist_convvae_model.pth", epochs=10, lr=5e-4, loss_function="bce", beta="warmup", use_scheduler=True)
plot_example(test_FMNIST, DEVICE, conv_model)

# %%
