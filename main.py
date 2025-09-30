from VAE import VAE, vae_loss
from beta_VAE import beta_vae_loss, BetaVAE
import torch.optim as optim
from torchvision import datasets, transforms
import torch
import matplotlib.pyplot as plt
import os


def save_results(epoch_losses, model, train_loader, input_dim, device, results_dir, model_name):
    os.makedirs(results_dir, exist_ok=True)

    # Training loss curve
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker='o')
    plt.title("VAE Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f"{model_name}_training_loss.png"))
    plt.close()

    # Reconstruction examples
    model.eval()
    with torch.no_grad():
        data, _ = next(iter(train_loader))
        data = data.to(device).view(-1, input_dim)
        recon_batch, _, _ = model(data)

    n = 8  # number of images to display
    plt.figure(figsize=(16, 4))
    for i in range(n):
        # Original
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(data[i].cpu().view(28, 28), cmap="gray")
        plt.axis("off")

        # Reconstruction
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(recon_batch[i].cpu().view(28, 28), cmap="gray")
        plt.axis("off")

    plt.suptitle("Top: Original | Bottom: Reconstruction", fontsize=14)
    plt.savefig(os.path.join(results_dir, f"{model_name}_reconstructions.png"))
    plt.close()


def main():
    results_dir = "results"
    # Hyperparameters
    input_dim = 784
    hidden_dim = 400
    latent_dim = 32
    batch_size = 128
    epochs = 10
    learning_rate = 1e-3

    # Data loading
    train_dataset = datasets.MNIST(
        root='./data', train=True,
        transform=transforms.ToTensor(),
        download=True
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model, optimizer, and loss function
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BetaVAE(input_dim, hidden_dim, latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    epoch_losses = []
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device).view(-1, input_dim)
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(data)
            loss = beta_vae_loss(recon_batch, data, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader.dataset)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs} - Avg Loss: {avg_loss:.4f}")

    # Save results
    if model.__class__.__name__ == "BetaVAE":
        save_results(epoch_losses, model, train_loader, input_dim, device, results_dir, "beta_vae")
    else:
        save_results(epoch_losses, model, train_loader, input_dim, device, results_dir, "vae")


if __name__ == '__main__':
    main()
