import matplotlib.pyplot as plt
import torch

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