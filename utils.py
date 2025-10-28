import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import numpy as np
from tqdm import tqdm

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


def analyze_dataset_diversity(dataset, device='cuda', n_samples=1000):
    """Compute dataset diversity using ResNet18 embeddings and cosine distance."""
    # Load ResNet18 (pretrained, remove final classification layer)
    base_model = models.resnet18(pretrained=True)
    model = torch.nn.Sequential(*list(base_model.children())[:-1]).to(device).eval()
    
    # ImageNet normalization - these are the RGB channel statistics from ImageNet dataset
    # ResNet18 was pretrained with these values, so we must use them regardless of our dataset
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    # Extract embeddings
    embeddings = []
    n_samples = min(n_samples, len(dataset))
    with torch.no_grad():
        for i in tqdm(range(n_samples), desc="Extracting embeddings"):
            img = dataset[i][0]
            if img.shape[0] == 1:  # Convert grayscale to RGB
                img = img.repeat(3, 1, 1)
            img = F.interpolate(img.unsqueeze(0), size=(224, 224)).squeeze(0) # Needs a batch dim
            img = normalize(img).unsqueeze(0).to(device)
            emb = model(img).squeeze().cpu().numpy()
            embeddings.append(emb)
    
    embeddings = np.array(embeddings)
    
    # Compute pairwise cosine distances
    embeddings_norm = F.normalize(torch.from_numpy(embeddings)) # Uses Euclidean norm over columns
    similarity_matrix = torch.mm(embeddings_norm, embeddings_norm.t()).numpy()
    upper_tri = np.triu_indices(n_samples, k=1) # Disregard main diagonal
    distances = 1 - similarity_matrix[upper_tri]
    
    # Return diversity score (mean distance)
    return float(np.mean(distances)), float(np.var(distances))