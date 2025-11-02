"""
Analysis and visualization script for controlled experiment results.

Loads results and creates plots showing relationships between:
- Number of classes vs diversity
- Diversity vs latent space usage (ratio_sum, significant_dims)
- Diversity vs reconstruction quality
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def parse_dataset_name(name):
    """Extract base dataset, n_classes, and samples_per_class from dataset name."""
    # Format: MNIST_1c_1000s or FashionMNIST_5c_200s
    parts = name.split('_')
    base = parts[0]
    n_classes = int(parts[1].replace('c', ''))
    samples_per_class = int(parts[2].replace('s', ''))
    return base, n_classes, samples_per_class

def load_and_analyze_results(results_path="controlled_experiment_results(Aalam).csv"):
    """Load results and add parsed columns."""
    df = pd.read_csv(results_path)
    
    # Parse dataset names
    parsed = df['Dataset'].apply(parse_dataset_name)
    df['Base_Dataset'] = parsed.apply(lambda x: x[0])
    df['N_Classes'] = parsed.apply(lambda x: x[1])
    df['Samples_Per_Class'] = parsed.apply(lambda x: x[2])
    df['Total_Samples'] = df['N_Classes'] * df['Samples_Per_Class']
    
    return df

def create_summary_plots(df):
    """Create comprehensive visualization of results."""
    # Create summary with mean and std
    summary = df.groupby(['Dataset', 'Base_Dataset', 'N_Classes', 'Samples_Per_Class']).agg({
        'Diversity': ['mean', 'std'],  # Changed from 'first' to get mean/std
        'Ratio_Sum': ['mean', 'std'],
        'Significant_Dims': ['mean', 'std'],
        'Recon_Diff': ['mean', 'std'],
        'Intervention_Variance': ['mean', 'std']
    }).reset_index()
    
    # Flatten column names - handle multi-level properly
    new_cols = []
    for col in summary.columns:
        if col[1] == '':  # No aggregation (groupby keys)
            new_cols.append(col[0])
        else:  # Has aggregation
            new_cols.append(f"{col[0]}_{col[1]}")
    summary.columns = new_cols
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Diversity vs N_Classes
    plt.subplot(3, 3, 1)
    for base in summary['Base_Dataset'].unique():
        data = summary[summary['Base_Dataset'] == base]
        plt.errorbar(data['N_Classes'], data['Diversity_mean'], yerr=data['Diversity_std'],
                    fmt='o-', label=base, markersize=8, capsize=5)
    plt.xlabel('Number of Classes')
    plt.ylabel('Diversity (SSIM dissimilarity)')
    plt.title('Diversity vs Number of Classes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Diversity vs Ratio_Sum
    plt.subplot(3, 3, 2)
    for base in summary['Base_Dataset'].unique():
        data = summary[summary['Base_Dataset'] == base]
        plt.errorbar(data['Diversity_mean'], data['Ratio_Sum_mean'], 
                    xerr=data['Diversity_std'], yerr=data['Ratio_Sum_std'],
                    fmt='o-', label=base, markersize=8, capsize=5)
    plt.xlabel('Diversity')
    plt.ylabel('Ratio Sum (mean ± std)')
    plt.title('Latent Space Usage vs Diversity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Diversity vs Significant_Dims
    plt.subplot(3, 3, 3)
    for base in summary['Base_Dataset'].unique():
        data = summary[summary['Base_Dataset'] == base]
        plt.errorbar(data['Diversity_mean'], data['Significant_Dims_mean'], 
                    xerr=data['Diversity_std'], yerr=data['Significant_Dims_std'],
                    fmt='o-', label=base, markersize=8, capsize=5)
    plt.xlabel('Diversity')
    plt.ylabel('Significant Dims (mean ± std)')
    plt.title('Active Latent Dimensions vs Diversity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Diversity vs Recon_Diff
    plt.subplot(3, 3, 4)
    for base in summary['Base_Dataset'].unique():
        data = summary[summary['Base_Dataset'] == base]
        plt.errorbar(data['Diversity_mean'], data['Recon_Diff_mean'], 
                    xerr=data['Diversity_std'], yerr=data['Recon_Diff_std'],
                    fmt='o-', label=base, markersize=8, capsize=5)
    plt.xlabel('Diversity')
    plt.ylabel('Recon Diff (mean ± std)')
    plt.title('Reconstruction Difference vs Diversity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: N_Classes vs Ratio_Sum (both datasets)
    plt.subplot(3, 3, 5)
    for base in summary['Base_Dataset'].unique():
        data = summary[summary['Base_Dataset'] == base]
        plt.errorbar(data['N_Classes'], data['Ratio_Sum_mean'], yerr=data['Ratio_Sum_std'],
                    fmt='o-', label=base, markersize=8, capsize=5)
    plt.xlabel('Number of Classes')
    plt.ylabel('Ratio Sum (mean ± std)')
    plt.title('Latent Usage vs Number of Classes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 6: N_Classes vs Significant_Dims
    plt.subplot(3, 3, 6)
    for base in summary['Base_Dataset'].unique():
        data = summary[summary['Base_Dataset'] == base]
        plt.errorbar(data['N_Classes'], data['Significant_Dims_mean'], yerr=data['Significant_Dims_std'],
                    fmt='o-', label=base, markersize=8, capsize=5)
    plt.xlabel('Number of Classes')
    plt.ylabel('Significant Dims (mean ± std)')
    plt.title('Active Dimensions vs Number of Classes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 7: Diversity vs Intervention_Variance
    plt.subplot(3, 3, 7)
    for base in summary['Base_Dataset'].unique():
        data = summary[summary['Base_Dataset'] == base]
        plt.errorbar(data['Diversity_mean'], data['Intervention_Variance_mean'], 
                    xerr=data['Diversity_std'], yerr=data['Intervention_Variance_std'],
                    fmt='o-', label=base, markersize=8, capsize=5)
    plt.xlabel('Diversity')
    plt.ylabel('Intervention Variance (mean ± std)')
    plt.title('Intervention Variance vs Diversity')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Plot 8: Distribution of Ratio_Sum across runs
    plt.subplot(3, 3, 8)
    datasets = df['Dataset'].unique()
    positions = np.arange(len(datasets))
    
    for i, dataset in enumerate(datasets):
        data = df[df['Dataset'] == dataset]['Ratio_Sum']
        plt.boxplot([data], positions=[i], widths=0.6, showfliers=False)
    
    plt.xticks(positions, [d.replace('FashionMNIST', 'FM').replace('MNIST', 'M') for d in datasets], 
               rotation=45, ha='right')
    plt.ylabel('Ratio Sum')
    plt.title('Ratio Sum Distribution Across Runs')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Plot 9: Distribution of Significant_Dims across runs
    plt.subplot(3, 3, 9)
    for i, dataset in enumerate(datasets):
        data = df[df['Dataset'] == dataset]['Significant_Dims']
        plt.boxplot([data], positions=[i], widths=0.6, showfliers=False)
    
    plt.xticks(positions, [d.replace('FashionMNIST', 'FM').replace('MNIST', 'M') for d in datasets], 
               rotation=45, ha='right')
    plt.ylabel('Significant Dims')
    plt.title('Significant Dims Distribution Across Runs')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('controlled_experiment_analysis.png', dpi=300, bbox_inches='tight')
    print("Saved plot to: controlled_experiment_analysis.png")
    plt.show()
    
    return summary

def print_correlations(df):
    """Print correlation analysis."""
    # Compute per-dataset averages for correlation
    avg_df = df.groupby('Dataset').agg({
        'Diversity': 'mean',
        'N_Classes': 'first',
        'Ratio_Sum': 'mean',
        'Significant_Dims': 'mean',
        'Recon_Diff': 'mean',
        'Intervention_Variance': 'mean'
    }).reset_index()
    
    print("\n" + "="*80)
    print("CORRELATIONS (averaged over runs)")
    print("="*80)
    print("NOTE: Diversity computed using SSIM (Structural Similarity Index)")
    print("      Higher diversity = more structurally different images")
    print("="*80)
    
    metrics = ['Ratio_Sum', 'Significant_Dims', 'Recon_Diff', 'Intervention_Variance']
    
    print("\nDiversity (SSIM-based) correlations:")
    for metric in metrics:
        corr = avg_df['Diversity'].corr(avg_df[metric])
        print(f"  Diversity vs {metric:25s}: {corr:7.4f}")
    
    print("\nN_Classes correlations [USE THESE - GROUND TRUTH]:")
    for metric in metrics:
        corr = avg_df['N_Classes'].corr(avg_df[metric])
        print(f"  N_Classes vs {metric:25s}: {corr:7.4f}")
    
    print("\n" + "="*80)

def main():
    """Main analysis function."""
    print("Loading controlled experiment results...")
    df = load_and_analyze_results()
    
    print(f"Loaded {len(df)} rows across {df['Dataset'].nunique()} datasets")
    print(f"Runs per dataset: {df.groupby('Dataset').size().iloc[0]}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("DATASET CONFIGURATIONS")
    print("="*80)
    dataset_info = df.groupby('Dataset').agg({
        'Base_Dataset': 'first',
        'N_Classes': 'first',
        'Samples_Per_Class': 'first',
        'Total_Samples': 'first',
        'Diversity': 'mean'
    })
    print(dataset_info.to_string())
    
    # Print correlations
    print_correlations(df)
    
    # Create plots
    print("\nCreating visualization plots...")
    summary = create_summary_plots(df)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()

