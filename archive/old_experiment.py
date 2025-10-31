"""
Full experiment runner for VAE analysis across multiple datasets.
Trains models, measures diversity, and runs intervention analysis.
"""

import torch
import torch.utils.data
from torchvision import datasets, transforms
import numpy as np
import pandas as pd

from vae.vae_models import VAE
from vae.vae_training import train_and_save_model
from utils import analyze_dataset_diversity
from causality import run_intervention_analysis

def get_standard_transform():
    """Returning standard image transform for 28x28 grayscale datasets"""
    return transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

def get_dataset_configs(data_dir="../data"):
    """Returning dictionary of dataset constructors"""
    t = transforms.ToTensor()
    t_std = get_standard_transform()
    return {
        "MNIST": lambda: (
            datasets.MNIST(data_dir, train=True, download=True, transform=t),
            datasets.MNIST(data_dir, train=False, download=True, transform=t)
        ),
        "FashionMNIST": lambda: (
            datasets.FashionMNIST(data_dir, train=True, download=True, transform=t),
            datasets.FashionMNIST(data_dir, train=False, download=True, transform=t)
        ),
        "KMNIST": lambda: (
            datasets.KMNIST(data_dir, train=True, download=True, transform=t),
            datasets.KMNIST(data_dir, train=False, download=True, transform=t)
        ),
        "EMNIST-Balanced": lambda: (
            datasets.EMNIST(data_dir, split="balanced", train=True, download=True, transform=t),
            datasets.EMNIST(data_dir, split="balanced", train=False, download=True, transform=t)
        ),
        "EMNIST-Letters": lambda: (
            datasets.EMNIST(data_dir, split="letters", train=True, download=True, transform=t),
            datasets.EMNIST(data_dir, split="letters", train=False, download=True, transform=t)
        ),
        "EMNIST-Digits": lambda: (
            datasets.EMNIST(data_dir, split="digits", train=True, download=True, transform=t),
            datasets.EMNIST(data_dir, split="digits", train=False, download=True, transform=t)
        ),
        "QMNIST": lambda: (
            datasets.QMNIST(data_dir, train=True, download=True, transform=t),
            datasets.QMNIST(data_dir, train=False, download=True, transform=t)
        ),
        "Omniglot-BG": lambda: (
            datasets.Omniglot(data_dir, background=True, download=True, transform=t_std),
            datasets.Omniglot(data_dir, background=True, download=True, transform=t_std)
        ),
        "Omniglot-Eval": lambda: (
            datasets.Omniglot(data_dir, background=False, download=True, transform=t_std),
            datasets.Omniglot(data_dir, background=False, download=True, transform=t_std)
        ),
        # 'USPS': lambda: (  # Disabled due to SSL certificate download issues
        #     datasets.USPS("../data", train=True, download=True, transform=standard_transform),
        #     datasets.USPS("../data", train=False, download=True, transform=standard_transform)
        # ),
    }

def process_dataset(name, dataset_fn, device, batch_size, epochs, n_diversity, n_intervention, threshold):
    """Run full pipeline (diversity, training, intervention) for one dataset."""
    print(f"\n{'─'*80}\nProcessing: {name}\n{'─'*80}")

    # Load data
    train_ds, test_ds = dataset_fn()
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # 1. Diversity
    print("[1/3] Computing diversity...")
    diversity, var_diversity = analyze_dataset_diversity(train_ds, device=device, n_samples=n_diversity)
    print(f"      Diversity: {diversity:.6f} and var_diversity: {var_diversity:.6f}")

    # 2. Training
    print("[2/3] Training VAE model...")
    model = VAE(28).to(device)
    model_path = f"models/{name.lower().replace(' ', '_')}_vae_model.pth"
    model = train_and_save_model(model, train_loader, device, model_path, epochs=epochs, loss_function="bce")

    # 3. Intervention
    print("[3/3] Running intervention analysis...")
    mean_sample, mean_mean, means_intervention, ratios = run_intervention_analysis(
        model, test_ds, device, n_samples=n_intervention
    )
    
    # Calculate summary statistics
    ratio_sum = sum(ratios)
    significant_dims = sum(r > threshold for r in ratios)
    ratio_variance = np.var(means_intervention)

    print(f"      Recon Error - Sample: {mean_sample:.6f}, Mean: {mean_mean:.6f}")
    print(f"      Ratio Sum: {ratio_sum:.4f}, Significant Dims: {significant_dims}/20")

    return {
        "Dataset": name,
        "Diversity": diversity,
        "Var_diversity": var_diversity,
        "Recon_Sample": mean_sample,
        "Recon_Mean": mean_mean,
        "Recon_Diff": mean_sample - mean_mean,
        "Ratio_Sum": ratio_sum,
        "Significant_Dims": significant_dims,
        "Intervention_Variance": ratio_variance,
    }

def run_full_experiment(device, batch_size, epochs=10, n_diversity_samples=1000, n_intervention_samples=100, threshold=0.075):
    """
    Run complete analysis on 10 datasets: train models, measure diversity and interventions.
    
    Args:
        device: torch device to use ('cuda' or 'cpu')
        batch_size: batch size for training
        epochs: number of training epochs per model
        n_diversity_samples: number of samples for diversity calculation
        n_intervention_samples: number of images for intervention analysis
        threshold: threshold for counting significant dimensions
    
    Returns:
        DataFrame with results for all datasets
    """
    # Define 10 datasets - each lambda returns (train_dataset, test_dataset)
    # All datasets are resized to 28x28 for consistent VAE training
    dataset_configs = get_dataset_configs()
    results = []

    print(f"\n{'='*80}\nRunning Full Experiment on {len(dataset_configs)} Datasets\n{'='*80}\n")

    for name, fn in dataset_configs.items():
        result = process_dataset(
            name, fn, device, batch_size, epochs,
            n_diversity_samples, n_intervention_samples, threshold
        )
        results.append(result)

    df = pd.DataFrame(results)

    # Summary
    print(f"\n{'='*80}\nFINAL RESULTS\n{'='*80}")
    print(df.to_string(index=False))

    print(f"\n{'='*80}\nCORRELATIONS\n{'='*80}")
    print(f"\nDiversity vs Recon_Diff:        {df['Diversity'].corr(df['Recon_Diff']):.4f}")
    print(f"Diversity vs Ratio_Sum:         {df['Diversity'].corr(df['Ratio_Sum']):.4f}")
    print(f"Diversity vs Significant_Dims:  {df['Diversity'].corr(df['Significant_Dims']):.4f}")

    csv_path = "results_10_datasets.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    return df


"""
def run_full_experiment(device, batch_size, epochs=10, n_diversity_samples=1000, n_intervention_samples=100, threshold=0.075):
    Run complete analysis on 10 datasets: train models, measure diversity and interventions.
    
    Args:
        device: torch device to use ('cuda' or 'cpu')
        batch_size: batch size for training
        epochs: number of training epochs per model
        n_diversity_samples: number of samples for diversity calculation
        n_intervention_samples: number of images for intervention analysis
        threshold: threshold for counting significant dimensions
    
    Returns:
        DataFrame with results for all datasets
    
    # Define 10 datasets - each lambda returns (train_dataset, test_dataset)
    # All datasets are resized to 28x28 for consistent VAE training
    standard_transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((28, 28))])
    
    dataset_configs = {
        'MNIST': lambda: (
            datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
            datasets.MNIST("../data", train=False, download=True, transform=transforms.ToTensor())
        ),
        'FashionMNIST': lambda: (
            datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
            datasets.FashionMNIST("../data", train=False, download=True, transform=transforms.ToTensor())
        ),
        'KMNIST': lambda: (
            datasets.KMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
            datasets.KMNIST("../data", train=False, download=True, transform=transforms.ToTensor())
        ),
        'EMNIST-Balanced': lambda: (
            datasets.EMNIST("../data", split='balanced', train=True, download=True, transform=transforms.ToTensor()),
            datasets.EMNIST("../data", split='balanced', train=False, download=True, transform=transforms.ToTensor())
        ),
        'EMNIST-Letters': lambda: (
            datasets.EMNIST("../data", split='letters', train=True, download=True, transform=transforms.ToTensor()),
            datasets.EMNIST("../data", split='letters', train=False, download=True, transform=transforms.ToTensor())
        ),
        'EMNIST-Digits': lambda: (
            datasets.EMNIST("../data", split='digits', train=True, download=True, transform=transforms.ToTensor()),
            datasets.EMNIST("../data", split='digits', train=False, download=True, transform=transforms.ToTensor())
        ),
        'QMNIST': lambda: (
            datasets.QMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
            datasets.QMNIST("../data", train=False, download=True, transform=transforms.ToTensor())
        ),
        'Omniglot-BG': lambda: (
            datasets.Omniglot("../data", background=True, download=True, transform=standard_transform),
            datasets.Omniglot("../data", background=True, download=True, transform=standard_transform)
        ),
        'Omniglot-Eval': lambda: (
            datasets.Omniglot("../data", background=False, download=True, transform=standard_transform),
            datasets.Omniglot("../data", background=False, download=True, transform=standard_transform)
        ),
        # 'USPS': lambda: (  # Disabled due to SSL certificate download issues
        #     datasets.USPS("../data", train=True, download=True, transform=standard_transform),
        #     datasets.USPS("../data", train=False, download=True, transform=standard_transform)
        # ),
    }
    
    results = []
    
    print(f"\n{'='*80}")
    print(f"Running Full Experiment on {len(dataset_configs)} Datasets")
    print(f"{'='*80}\n")
    
    for dataset_name, dataset_fn in dataset_configs.items():
        print(f"\n{'─'*80}")
        print(f"Processing: {dataset_name}")
        print(f"{'─'*80}")
        
        # Load datasets - function returns (train, test) tuple
        train_ds, test_ds = dataset_fn()
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        
        # 1. Diversity Analysis
        print(f"[1/3] Computing diversity...")
        diversity = analyze_dataset_diversity(train_ds, device=device, n_samples=n_diversity_samples)
        print(f"      Diversity: {diversity:.6f}")
        
        # 2. Train Model
        print(f"[2/3] Training VAE model...")
        model = VAE(28).to(device)
        model_path = f"models/{dataset_name.lower().replace(' ', '_')}_vae_model.pth"
        model = train_and_save_model(model, train_loader, device, model_path, epochs=epochs, loss_function="bce")
        
        # 3. Intervention Analysis
        print(f"[3/3] Running intervention analysis...")
        mean_sample, mean_mean, means_intervention, ratios = run_intervention_analysis(
            model, test_ds, device, n_samples=n_intervention_samples
        )
        
        # Calculate summary statistics
        ratio_sum = sum(ratios)
        significant_dims = sum([r > threshold for r in ratios])
        ratio_variance = np.var(means_intervention)
        
        print(f"      Recon Error - Sample: {mean_sample:.6f}, Mean: {mean_mean:.6f}")
        print(f"      Ratio Sum: {ratio_sum:.4f}, Significant Dims: {significant_dims}/20")
        
        results.append({
            'Dataset': dataset_name,
            'Diversity': diversity,
            'Recon_Sample': mean_sample,
            'Recon_Mean': mean_mean,
            'Recon_Diff': mean_sample - mean_mean,
            'Ratio_Sum': ratio_sum,
            'Significant_Dims': significant_dims,
            'Intervention_Variance': ratio_variance
        })
    
    # Create results DataFrame
    df_results = pd.DataFrame(results)
    
    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}\n")
    print(df_results.to_string(index=False))
    
    # Compute correlations
    print(f"\n{'='*80}")
    print("CORRELATIONS")
    print(f"{'='*80}")
    print(f"\nDiversity vs Recon_Diff:        {df_results['Diversity'].corr(df_results['Recon_Diff']):.4f}")
    print(f"Diversity vs Ratio_Sum:         {df_results['Diversity'].corr(df_results['Ratio_Sum']):.4f}")
    print(f"Diversity vs Significant_Dims:  {df_results['Diversity'].corr(df_results['Significant_Dims']):.4f}")
    
    # Save results to CSV
    csv_path = "results_10_datasets.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    return df_results
"""
