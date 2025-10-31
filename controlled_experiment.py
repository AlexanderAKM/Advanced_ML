"""
Controlled diversity experiment using MNIST and FashionMNIST subsets.

Creates datasets with specific class/sample combinations:
- 1 class, 1000 samples
- 5 classes, 200 samples each
- 10 classes, 100 samples each

Trains models with fixed seed, then evaluates with 10 different random seeds.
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
from causality import run_intervention_analysis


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
        targets = np.array(dataset.labels)
        unique_classes = np.unique(targets)
                selected_classes = rng.choice(unique_classes, size=n_classes, replace=False)
        
        # For each selected class, sample indices
        self.indices = []
        for cls in selected_classes:
            cls_indices = np.where(targets == cls)[0]
            # Sample without replacement
            sampled_indices = rng.choice(cls_indices, size=min(samples_per_class, len(cls_indices)), replace=False)
            self.indices.extend(sampled_indices.tolist())
        
        self.indices = np.array(self.indices)
        
        print(f"Created subset: {n_classes} classes × {samples_per_class} samples = {len(self.indices)} total samples")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_controlled_datasets(base_name, base_dataset_train, base_dataset_test, configs):
    """
    Create controlled subsets from a base dataset.
    
    Args:
        base_name: Name of base dataset (e.g., "MNIST")
        base_dataset_train: Training dataset
        base_dataset_test: Test dataset
        configs: List of dicts with 'n_classes' and 'samples_per_class'
    
    Returns:
        List of tuples: (name, train_subset, test_subset)
    """
    datasets = []
    
    for config in configs:
        n_classes = config['n_classes']
        samples_per_class = config['samples_per_class']
        
        name = f"{base_name}_{n_classes}c_{samples_per_class}s"
        
        # Use same seed for train/test to select same classes
        train_subset = SubsetByClass(base_dataset_train, n_classes, samples_per_class, seed=42)
        # For test, use fewer samples per class (proportional to train/test split)
        test_samples = max(10, samples_per_class // 6)  # Roughly maintain 6:1 train/test ratio
        test_subset = SubsetByClass(base_dataset_test, n_classes, test_samples, seed=42)
        
        datasets.append((name, train_subset, test_subset))
    
    return datasets


def process_controlled_dataset(name, train_ds, test_ds, device, batch_size, epochs, 
                               n_diversity, n_intervention, threshold, training_seed, n_eval_runs=10):
    """
    Run full pipeline for one controlled dataset with multiple evaluation runs.
    
    Args:
        name: Dataset name
        train_ds, test_ds: Train/test datasets
        device: torch device
        batch_size: batch size for training
        epochs: number of training epochs
        n_diversity: number of samples for diversity calculation
        n_intervention: number of samples for intervention analysis
        threshold: threshold for significant dimensions
        training_seed: seed for model training (fixed)
        n_eval_runs: number of evaluation runs with different seeds
    
    Returns:
        List of result dicts (one per evaluation run)
    """
    print(f"\n{'─'*80}\nProcessing: {name}\n{'─'*80}")
    
    # 1. Diversity (computed once)
    print("[1/4] Computing diversity...")
    set_seed(training_seed)  # Use fixed seed for diversity calculation
    diversity, var_diversity = analyze_dataset_diversity(train_ds, device=device, n_samples=min(n_diversity, len(train_ds)))
    print(f"      Diversity: {diversity:.6f}, Var: {var_diversity:.6f}")
    
    # 2. Training (with fixed seed for deterministic training)
    print(f"[2/4] Training VAE model (seed={training_seed})...")
    set_seed(training_seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    model = VAE(28).to(device)
    model_path = f"models/controlled_{name.lower().replace(' ', '_')}_vae.pth"
    model = train_and_save_model(model, train_loader, device, model_path, epochs=epochs, loss_function="bce")
    
    # 3. Intervention Analysis (run multiple times with different seeds)
    print(f"[3/4] Running intervention analysis {n_eval_runs} times with different seeds...")
    
    results = []
    for run_idx in range(n_eval_runs):
        eval_seed = training_seed + 1000 + run_idx  # Different seed for each run
        set_seed(eval_seed)
        
        print(f"      Run {run_idx+1}/{n_eval_runs} (seed={eval_seed})...", end=' ')
        
        mean_sample, mean_mean, means_intervention, ratios = run_intervention_analysis(
            model, test_ds, device, n_samples=min(n_intervention, len(test_ds))
        )
        
        # Calculate summary statistics
        ratio_sum = sum(ratios)
        significant_dims = sum(r > threshold for r in ratios)
        ratio_variance = np.var(means_intervention)
        
        print(f"Ratio_Sum: {ratio_sum:.4f}, Sig_Dims: {significant_dims}")
        
        results.append({
            "Dataset": name,
            "Run": run_idx,
            "Eval_Seed": eval_seed,
            "Diversity": diversity,
            "Var_Diversity": var_diversity,
            "Recon_Sample": mean_sample,
            "Recon_Mean": mean_mean,
            "Recon_Diff": mean_sample - mean_mean,
            "Ratio_Sum": ratio_sum,
            "Significant_Dims": significant_dims,
            "Intervention_Variance": ratio_variance,
        })
    
    print(f"[4/4] Completed {n_eval_runs} evaluation runs for {name}")
    
    return results


def run_controlled_experiment(device, batch_size, epochs=10, n_diversity_samples=1000, 
                              n_intervention_samples=100, threshold=0.075, 
                              training_seed=42, n_eval_runs=10, data_dir="../data"):
    """
    Run controlled experiment on MNIST and FashionMNIST subsets.
    
    Args:
        device: torch device ('cuda' or 'cpu')
        batch_size: batch size for training
        epochs: number of training epochs
        n_diversity_samples: samples for diversity calculation
        n_intervention_samples: samples for intervention analysis
        threshold: threshold for significant dimensions
        training_seed: fixed seed for model training
        n_eval_runs: number of evaluation runs with different seeds
        data_dir: directory for dataset downloads
    
    Returns:
        DataFrame with all results (n_eval_runs rows per dataset)
    """
    print(f"\n{'='*80}\nControlled Diversity Experiment\n{'='*80}")
    print(f"Training seed: {training_seed}")
    print(f"Evaluation runs per dataset: {n_eval_runs}")
    print(f"{'='*80}\n")
    
    # Load base datasets
    transform = transforms.ToTensor()
    mnist_train = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    mnist_test = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    fmnist_train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
    fmnist_test = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
    
    # Define configurations
    configs = [
        {'n_classes': 1, 'samples_per_class': 1000},
        {'n_classes': 5, 'samples_per_class': 200},
        {'n_classes': 10, 'samples_per_class': 100},
    ]
    
    # Create controlled subsets
    print("Creating controlled dataset subsets...")
    controlled_datasets = []
    controlled_datasets.extend(create_controlled_datasets("MNIST", mnist_train, mnist_test, configs))
    controlled_datasets.extend(create_controlled_datasets("FashionMNIST", fmnist_train, fmnist_test, configs))
    
    print(f"\nTotal datasets: {len(controlled_datasets)}")
    print("="*80)
    
    # Process each dataset
    all_results = []
    for name, train_ds, test_ds in controlled_datasets:
        results = process_controlled_dataset(
            name, train_ds, test_ds, device, batch_size, epochs,
            n_diversity_samples, n_intervention_samples, threshold,
            training_seed, n_eval_runs
        )
        all_results.extend(results)
    
    # Create DataFrame
    df = pd.DataFrame(all_results)
    
    # Print summary statistics
    print(f"\n{'='*80}\nSUMMARY STATISTICS (averaged over {n_eval_runs} runs)\n{'='*80}")
    summary = df.groupby('Dataset').agg({
        'Diversity': 'first',  # Same for all runs
        'Recon_Sample': ['mean', 'std'],
        'Recon_Mean': ['mean', 'std'],
        'Recon_Diff': ['mean', 'std'],
        'Ratio_Sum': ['mean', 'std'],
        'Significant_Dims': ['mean', 'std'],
        'Intervention_Variance': ['mean', 'std']
    })
    print(summary.to_string())
    
    # Save full results
    csv_path = "controlled_experiment_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n{'='*80}")
    print(f"Full results saved to {csv_path}")
    
    # Save summary
    summary_path = "controlled_experiment_summary.csv"
    summary.to_csv(summary_path)
    print(f"Summary statistics saved to {summary_path}")
    print(f"{'='*80}\n")
    
    return df, summary


if __name__ == "__main__":
    # Quick test
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    df, summary = run_controlled_experiment(
        device=device,
        batch_size=256,
        epochs=10,
        n_diversity_samples=1000,
        n_intervention_samples=100,
        threshold=0.075,
        training_seed=42,
        n_eval_runs=10
    )

