import torch
import numpy as np
import json
import os
from models.beta_VAE import BetaVAE, beta_vae_loss
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity as ssim


def compute_ssim_variance(original, reconstructions):
    # Compute average SSIM and variance across reconstructions
    scores = []
    orig = original.view(28, 28).cpu().numpy()
    for r in reconstructions:
        rec = r.view(28, 28).cpu().numpy()
        score = ssim(orig, rec, data_range=1.0)
        scores.append(score)
    return float(np.mean(scores)), float(np.var(scores))


def intervention_experiment(model, x, input_dim, k=20):
    # Run baseline, mean, and counterfactual interventions
    model.eval()
    with torch.no_grad():
        x = x.view(-1, input_dim).to(next(model.parameters()).device)
        mu, logvar = model.encode(x)
        mu, logvar = mu[0], logvar[0]

        # baseline: sample all latents
        baseline_recs = []
        for _ in range(k):
            z = model.reparameterize(mu, logvar).unsqueeze(0)     # shape (1, latent_dim)
            rec = model.decode(z).cpu().view(-1, input_dim)[0]    # force (input_dim,)
            baseline_recs.append(rec)
        baseline_mean, baseline_var = compute_ssim_variance(x[0], baseline_recs)

        # mean ablation: use mu only
        z_mean = mu.unsqueeze(0)
        rec_mean = model.decode(z_mean).cpu().view(-1, input_dim)[0]
        mean_score = float(
            ssim(
                x[0].view(28, 28).cpu().numpy(),
                rec_mean.view(28, 28).cpu().numpy(),
                data_range=1.0
            )
        )

        # counterfactual interventions
        counterfactuals = {}
        for i in range(len(mu)):
            cf_recs = []
            for _ in range(k):
                z = model.reparameterize(mu, logvar)
                z[i] = mu[i]  # intervene on latent i
                rec = model.decode(z.unsqueeze(0)).cpu().view(-1, input_dim)[0]
                cf_recs.append(rec)
            cf_mean, cf_var = compute_ssim_variance(x[0], cf_recs)
            counterfactuals[i] = {"mean": cf_mean, "variance": cf_var}

    return {
        "baseline": {"mean": baseline_mean, "variance": baseline_var},
        "mean": mean_score,
        "counterfactuals": counterfactuals,
    }


def causality_experiment():
    results_path="results.json"

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim, hidden_dim, latent_dim = 784, 400, 10
    beta = 4
    epochs = 5
    model = BetaVAE(input_dim, hidden_dim, latent_dim, beta).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Data
    train_dataset = datasets.MNIST('../data', train=True, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    # Train
    for epoch in range(epochs):
        total_loss = 0
        for x, _ in train_loader:
            x = x.view(-1, input_dim).to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            loss = beta_vae_loss(recon, x, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, loss={total_loss/len(train_loader.dataset):.4f}")

    # Get a test sample
    test_dataset = datasets.MNIST('../data', train=False, download=True, transform=transforms.ToTensor())
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)
    x, _ = next(iter(test_loader))

    results = intervention_experiment(model, x, input_dim)

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", results_path), "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    causality_experiment()
