'''
There are **two hypotheses** 
1. Epistemic uncertainty: The encoder is uncertain about the input so the posterior is broad
and sampling gives different plausible outputs and when we average we get blurred reconstructions
2. Likelihood mismatch: Apparently even when the latent is certain, the decoder is forced by its Gaussian assumption to "smear" fine details.

So, we think of the latent vector $z = (z_1, z_2, ..., z_d)$ as the variables of a structured causal model. Then we have two cases:
1. The blur disappears when we fix/intervene on a certain latent $z_i$. Then the blur was caused by uncertainty in that latent. Supports 1.
2. The blur persists even when latents are fixed gives support for hypothesis 2 as the decoder always seems to avergae.

**Methodology**
1. Train a $\beta$-VAE so we get somewhat disentangled latents
2. Pick a test input. We encode it and get $\mu, \sigma$ of latent disteribution
3. Generate reconstructions multiple times by sampling $z \sim q(z|x)$. We measure blur by {idk?} ChatGPT says e.g., SSIM. This is the **baseline**.
4. We do interventions where we replace one latent dimension with its mean value, decode again, generate multiple samples (only other latents)
and measure the blur again.
5. Compare the blurs. If fixing that particular latent reduced the variance of reconstructions and sharpened things it's epistemic uncertainty.

We can repeat across different latents and different inputs. 
All in all, we might show that uncertainty in latents causes the bluriness. 
We can record three runs:
1. baseline: sample $z \sim q(z|x)$ $k$ times -> decode -> compute sharpness + variance
2. mean (ablation rather than intervention): set $z = \mu (x)$ -> decode once -> compute sharpness
3. Counterfactual interventions: for each dim $i$, set $z_i =c$ (keep other dims sampled) -> decode $k$ times -> compute sharpness + variance

If the third increases sharpness and reduces variance significantly (for some $i$), that's evidence blur is caused by uncertainty in that factor
'''

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd

def run_intervention_analysis(model, dataset, device, n_samples=100):
    """Run intervention analysis on VAE latent dimensions.
    
    Returns:
        mean_recon_sample: mean reconstruction error with sampled z
        mean_recon_mean: mean reconstruction error with mean z
        means_intervention: list of mean reconstruction errors per intervention dimension
        ratio_per_dim: ratio of error reduction per dimension
    """
    recon_sample, recon_mean, recon_intervention = [], [], []
    model.eval()
    
    # Limit n_samples to dataset size
    n_samples = min(n_samples, len(dataset))
    
    rng = np.random.RandomState(42)
    indices = rng.choice(len(dataset), size=n_samples, replace=False)
    
    for idx in indices:
        # Get image using random sampling, not sequential
        image, _ = dataset[idx]
        image = image.unsqueeze(0).to(device)
        
        recon_sample_image, z, mu, logvar = model(image)
        recon_mean_image = model.decode(mu)
        
        sample_error = F.mse_loss(recon_sample_image.flatten(1), image.flatten(1), reduction='mean').item()
        mean_error = F.mse_loss(recon_mean_image.flatten(1), image.flatten(1), reduction='mean').item()
        
        recon_sample.append(sample_error)
        recon_mean.append(mean_error)
        
        intervention_errors = []
        for j in range(mu.shape[1]):
            copy_z = z.clone()
            copy_z[0, j] = mu[0, j]
            recon_intervention_image = model.decode(copy_z)
            intervention_error = F.mse_loss(recon_intervention_image.flatten(1), image.flatten(1), reduction='mean').item()
            intervention_errors.append(intervention_error)
        
        recon_intervention.append(intervention_errors)
    
    df = pd.DataFrame(recon_intervention)
    mean_recon_sample = np.mean(recon_sample)
    mean_recon_mean = np.mean(recon_mean)
    means_intervention = [np.mean(df.iloc[:, i]) for i in range(mu.shape[1])]
    
    diff_mean = mean_recon_sample - mean_recon_mean
    
    # Avoid division by zero or near-zero - use more conservative threshold
    # If diff_mean is very small, interventions don't matter much anyway
    if abs(diff_mean) < 1e-4:  # Increased from 1e-10 for stability
        ratio_per_dim = [0.0] * len(means_intervention)
    else:
        ratio_per_dim = [(mean_recon_sample - means_intervention[i]) / diff_mean for i in range(len(means_intervention))]
        # Clip extreme values to avoid outliers from numerical instability
        ratio_per_dim = [max(-2.0, min(2.0, r)) for r in ratio_per_dim]
    
    return mean_recon_sample, mean_recon_mean, means_intervention, ratio_per_dim 
