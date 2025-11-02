# Advanced ML - VAE Experimentation Framework

A PyTorch-based framework for training Variational Autoencoders (VAEs) and analyzing their latent space properties through controlled experiments and intervention analysis.

## Features

- **Multiple VAE Architectures**: Standard VAE and Convolutional VAE implementations
- **Controlled Experiments**: Run reproducible experiments with varying dataset seeds to measure model variance
- **Intervention Analysis**: Analyze causal structure in latent dimensions
- **Dataset Diversity Metrics**: Compare diversity across multiple image datasets using SSIM
- **Support for Multiple Datasets**: MNIST, FashionMNIST

## Quick Start

```python
import torch
from vae.vae_models import VAE
from vae.vae_training import train_and_save_model
from torchvision import datasets, transforms

# Setup
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 256
EPOCHS = 40

# Load data
train_dataset = datasets.MNIST("../data", train=True, download=True, 
                               transform=transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Train model
model = VAE(28).to(DEVICE)
model = train_and_save_model(model, train_loader, DEVICE, 
                             "models/mnist_vae_model.pth", epochs=EPOCHS)
```

## Main Experiments

### Controlled Experiments
Run multiple trials with controlled randomness to measure variance:

```python
from controlled_experiment import run_controlled_experiment

# Vary dataset samples across runs
results, summary = run_controlled_experiment(
    device=DEVICE,
    batch_size=256,
    epochs=40,
    n_diversity_samples=200,
    n_intervention_samples=300,
    threshold=0.075,
    base_dataset_seed=2810,
    training_seed=2810,
    n_runs=10,
    vary_dataset_seed=True  # Each run uses different dataset samples
)
```

### Dataset Diversity Analysis
Compare dataset diversity using SSIM-based metrics:

```python
from utils import analyze_dataset_diversity

diversity = analyze_dataset_diversity(dataset, device=DEVICE, n_samples=100)
print(f"Dataset diversity: {diversity:.6f}")
```

### Intervention Analysis
Analyze causal effects of latent dimensions:

```python
from archive.causality import run_intervention_analysis

mean_sample, mean_mean, means_intervention, ratios = run_intervention_analysis(
    model, test_dataset, DEVICE, n_samples=100
)
print(f"Significant dimensions: {sum([r > 0.075 for r in ratios])}/20")
```

## Project Structure

```
Advanced_ML/
├── vae/
│   ├── vae_models.py      # VAE architectures
│   └── vae_training.py    # Training utilities
├── archive/
│   └── causality.py       # Intervention analysis
├── controlled_experiment.py  # Controlled experiment framework
├── utils.py               # Visualization and analysis utilities
└── main.py                # Main experimentation script
```

## Dependencies

- PyTorch
- torchvision
- numpy
- (Additional dependencies for visualization and SSIM calculations)

## Usage Notes

- The script uses IPython cell markers (`# %%`) for interactive development
- Models are saved in the `models/` directory
- Dataset files are stored in `../data/`
- CUDA is used automatically if available
