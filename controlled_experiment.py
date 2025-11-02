"""
Controlled diversity experiment using MNIST and FashionMNIST subsets.

Creates datasets with specific class/sample combinations:
- 1 class, 1000 samples
- 5 classes, 200 samples each
- 10 classes, 100 samples each

KEY: Samples datasets 10 times (different random draws), trains separate models,
then runs intervention once per model to measure variance due to dataset composition.
"""

import torch
import torch.utils.data
from torchvision import datasets, transforms
import numpy as np
import pandas as pd
import random

from vae.vae_models import VAE
from vae.vae_training import train_and_save_model
from utils import analyze_dataset_diversity
from archive.causality import run_intervention_analysis


class SubsetByClass(torch.utils.data.Dataset):
    """Creates a subset of a dataset with specific classes and samples per class."""
    
    def __init__(self, dataset, n_classes, samples_per_class, seed=2810):
        """
        Args:
            dataset: Original PyTorch dataset (must have targets attribute)
            n_classes: Number of classes to include
            samples_per_class: Number of samples per class
            seed: Random seed for reproducible class/sample selection
        """
        self.dataset = dataset
        
        rng = np.random.RandomState(seed)
        targets = np.array(dataset.targets)
        unique_classes = np.unique(targets)
        selected_classes = rng.choice(unique_classes, size=n_classes, replace=False)
        
        # For each selected class, sample indices
        self.indices = []
        for cls in selected_classes:
            cls_indices = np.where(targets == cls)[0]
            sampled_indices = rng.choice(cls_indices, samples_per_class, replace=False)
            self.indices.extend(sampled_indices.tolist())
        
        self.indices = np.array(self.indices)
        
        print(f"    Created subset (seed={seed}): {n_classes} classes {list(selected_classes)} × {samples_per_class} samples = {len(self.indices)} total")
        print(f"    First 10 indices: {self.indices[:10].tolist()}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def set_seed(seed=2810):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def process_one_run(base_name, config, base_train, base_test, device, batch_size, epochs,
                    n_diversity, n_intervention, threshold, dataset_seed, training_seed, run_idx):
    """
    Process one run: create dataset, train model, evaluate.
    
    Args:
        base_name: Base dataset name (e.g., "MNIST")
        config: Dict with 'n_classes' and 'samples_per_class'
        base_train, base_test: Full base datasets
        device: torch device
        batch_size, epochs: Training params
        n_diversity, n_intervention, threshold: Evaluation params
        dataset_seed: Seed for dataset sampling (varies per run)
        training_seed: Seed for model training (fixed per run)
        run_idx: Run index for logging
    
    Returns:
        Dict with results
    """
    n_classes = config['n_classes']
    samples_per_class = config['samples_per_class']
    dataset_name = f"{base_name}_{n_classes}c_{samples_per_class}s"
    
    print(f"\n{'─'*80}")
    print(f"{dataset_name} - Run {run_idx+1} (dataset_seed={dataset_seed}, training_seed={training_seed})")
    print(f"{'─'*80}")
    
    # 1. Create dataset subset with this run's seed
    print(f"[1/4] Creating dataset subset...")
    train_ds = SubsetByClass(base_train, n_classes, samples_per_class, seed=dataset_seed)
    test_samples = max(10, samples_per_class // 6)
    test_ds = SubsetByClass(base_test, n_classes, test_samples, seed=dataset_seed)
    
    # 2. Compute diversity
    print(f"[2/4] Computing diversity...")
    set_seed(training_seed)
    diversity, var_diversity = analyze_dataset_diversity(
        train_ds, device=device, n_samples=min(n_diversity, len(train_ds))
    )
    print(f"      Diversity: {diversity:.6f}, Var: {var_diversity:.6f}")
    
    # 3. Train model
    print(f"[3/4] Training VAE...")
    set_seed(training_seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    model = VAE(28).to(device)
    model_path = f"models/controlled_{dataset_name.lower()}_run{run_idx}_vae.pth"
    model = train_and_save_model(model, train_loader, device, model_path, 
                                 epochs=epochs, loss_function="bce")
    
    # 4. Run intervention analysis on TRAINING set to measure latent structure
    # (not generalization - we want to see how the model uses its latent space)
    print(f"[4/4] Running intervention analysis on training set...")
    set_seed(training_seed)
    mean_sample, mean_mean, means_intervention, ratios = run_intervention_analysis(
        model, train_ds, device, n_samples=min(n_intervention, len(train_ds))
    )
    
    ratio_sum = sum(ratios)
    significant_dims = sum(r > threshold for r in ratios)
    ratio_variance = np.var(means_intervention)
    
    print(f"      Ratio_Sum: {ratio_sum:.4f}, Significant_Dims: {significant_dims}")
    
    return {
        "Dataset": dataset_name,
        "Base_Dataset": base_name,
        "N_Classes": n_classes,
        "Samples_Per_Class": samples_per_class,
        "Run": run_idx,
        "Dataset_Seed": dataset_seed,
        "Training_Seed": training_seed,
        "Diversity": diversity,
        "Var_Diversity": var_diversity,
        "Recon_Sample": mean_sample,
        "Recon_Mean": mean_mean,
        "Recon_Diff": mean_sample - mean_mean,
        "Ratio_Sum": ratio_sum,
        "Significant_Dims": significant_dims,
        "Intervention_Variance": ratio_variance,
    }


def run_controlled_experiment(device, batch_size, epochs=40, n_diversity_samples=200, 
                              n_intervention_samples=500, threshold=0.075, 
                              base_dataset_seed=2810, training_seed=2810, n_runs=10, 
                              vary_dataset_seed=True, data_dir="../data"):
    """
    Run controlled experiment with multiple dataset samples.
    
    For each configuration (1c, 5c, 10c) × (MNIST, FashionMNIST):
      - Sample dataset n_runs times with different seeds (if vary_dataset_seed=True)
      - Train separate model for each sample
      - Evaluate each model once
    
    This measures variance due to which specific samples/classes are chosen.
    
    Args:
        device: torch device ('cuda' or 'cpu')
        batch_size: batch size for training
        epochs: number of training epochs
        n_diversity_samples: samples for diversity calculation
        n_intervention_samples: samples for intervention analysis
        threshold: threshold for significant dimensions
        base_dataset_seed: base seed for dataset sampling
        training_seed: fixed seed for model training (same for all)
        n_runs: number of runs per configuration
        vary_dataset_seed: if True, vary dataset seed per run; if False, use same seed (for debugging)
        data_dir: directory for dataset downloads
    
    Returns:
        DataFrame with all results
    """
    print(f"\n{'='*80}")
    print(f"Controlled Diversity Experiment")
    print(f"{'='*80}")
    if vary_dataset_seed:
        print(f"Strategy: Sample {n_runs} different datasets per configuration")
        print(f"Base dataset seed: {base_dataset_seed} (varying: {base_dataset_seed} to {base_dataset_seed + n_runs - 1})")
    else:
        print(f"Strategy: FULLY DETERMINISTIC - same dataset/seeds for all {n_runs} runs")
        print(f"Dataset seed (fixed): {base_dataset_seed}")
    print(f"Training seed (fixed): {training_seed}")
    print(f"{'='*80}\n")
    
    # Load base datasets
    transform = transforms.ToTensor()
    mnist_train = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    mnist_test = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    fmnist_train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
    fmnist_test = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
    
    # Define configurations
    # Keep samples_per_class CONSTANT to isolate effect of diversity
    # Total data increases with more classes (removes confound)
    configs = [
        {'n_classes': 1, 'samples_per_class': 1000},   # 1000 total, low diversity
        {'n_classes': 5, 'samples_per_class': 1000},   # 5000 total, medium diversity
        {'n_classes': 10, 'samples_per_class': 1000},  # 10,000 total, high diversity
    ]
    
    base_datasets = [
        ("MNIST", mnist_train, mnist_test),
        ("FashionMNIST", fmnist_train, fmnist_test),
    ]
    
    print(f"Configurations: {len(configs)}")
    print(f"Base datasets: {len(base_datasets)}")
    print(f"Runs per configuration: {n_runs}")
    print(f"Total runs: {len(configs) * len(base_datasets) * n_runs}")
    print("="*80)
    
    # Run all combinations
    all_results = []
    for base_name, base_train, base_test in base_datasets:
        for config in configs:
            print(f"\n{'='*80}")
            print(f"{base_name} - {config['n_classes']}c_{config['samples_per_class']}s")
            print(f"{'='*80}")
            
            for run_idx in range(n_runs):
                # Vary dataset seed per run (or keep fixed for reproducibility check)
                dataset_seed = base_dataset_seed + run_idx if vary_dataset_seed else base_dataset_seed
                
                result = process_one_run(
                    base_name, config, base_train, base_test, device, 
                    batch_size, epochs, n_diversity_samples, n_intervention_samples,
                    threshold, dataset_seed, training_seed, run_idx
                )
                all_results.append(result)
    
    # Create DataFrame
    df = pd.DataFrame(all_results)
    
    # Print summary statistics
    print(f"\n{'='*80}")
    if vary_dataset_seed:
        print(f"SUMMARY STATISTICS (mean ± std over {n_runs} dataset samples)")
    else:
        print(f"SUMMARY STATISTICS ({n_runs} runs with IDENTICAL seeds - should have std ≈ 0)")
    print(f"{'='*80}")
    summary = df.groupby(['Dataset', 'Base_Dataset', 'N_Classes']).agg({
        'Diversity': ['mean', 'std'],
        'Recon_Sample': ['mean', 'std'],
        'Recon_Mean': ['mean', 'std'],
        'Recon_Diff': ['mean', 'std'],
        'Ratio_Sum': ['mean', 'std'],
        'Significant_Dims': ['mean', 'std'],
        'Intervention_Variance': ['mean', 'std']
    })
    print(summary.to_string())
    
    # Save results
    csv_path = "controlled_experiment_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n{'='*80}")
    print(f"Full results saved to {csv_path}")
    
    summary_path = "controlled_experiment_summary.csv"
    summary.to_csv(summary_path)
    print(f"Summary statistics saved to {summary_path}")
    print(f"{'='*80}\n")
    
    return df, summary


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    df, summary = run_controlled_experiment(
        device=device,
        batch_size=256,
        epochs=40,  # More epochs for better convergence with more data
        n_diversity_samples=200,  # SSIM is expensive
        n_intervention_samples=500,
        threshold=0.075,
        base_dataset_seed=2810,
        training_seed=2810,
        n_runs=10
    )
