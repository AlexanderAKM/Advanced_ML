import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import numpy as np
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim


def plot_example(dataset, device, model):

    test_image = dataset[1][0].unsqueeze(0).to(device)

    with torch.no_grad():
        reconstruction, z, mu, logvar = model(test_image)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(test_image.squeeze().cpu(), cmap="gray")
    plt.title(f"Original Test Image)")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(reconstruction.cpu().detach().view(28, 28), cmap="gray")
    plt.title("VAE Reconstruction")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    diff = torch.abs(test_image.squeeze().cpu() - reconstruction.cpu().detach().view(28, 28))
    plt.imshow(diff, cmap="hot")
    plt.title("Absolute Difference")
    plt.axis('off')

    plt.tight_layout()
    plt.show()


def analyze_dataset_diversity(dataset, device='cuda', n_samples=1000, seed=2018):
    """Compute dataset diversity using SSIM (Structural Similarity Index).
    
    SSIM measures structural similarity between images. We compute pairwise
    dissimilarity (1 - SSIM) and return the mean as diversity score.
    Higher diversity = more structurally different images.
    """
    
    n_samples = min(n_samples, len(dataset))
    rng = np.random.RandomState(seed)  # Fixed seed for reproducibility
    indices = rng.choice(len(dataset), size=n_samples, replace=False)
    
    # Load images using random indices
    images = []
    for idx in tqdm(indices, desc="Loading images"):
        img = dataset[idx][0].squeeze(0).numpy()
        images.append(img)
    
    # Compute pairwise SSIM dissimilarities
    dissimilarities = []
    total_pairs = (n_samples * (n_samples - 1)) // 2
    
    with tqdm(total=total_pairs, desc="Computing SSIM diversity") as pbar:
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                # SSIM ranges from -1 to 1, where 1 means identical
                # We use data_range=1.0 since images are normalized to [0, 1]
                sim = ssim(images[i], images[j], data_range=1.0)
                dissimilarity = 1 - sim  # Convert to dissimilarity
                dissimilarities.append(dissimilarity)
                pbar.update(1)
    
    dissimilarities = np.array(dissimilarities)
    
    # Return mean dissimilarity (diversity) and variance
    return float(np.mean(dissimilarities)), float(np.var(dissimilarities))