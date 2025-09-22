# Interactive python script to get an understanding of VAE's, they're actually really simple it seems coding-wise
# Gotten directly from https://github.com/pytorch/examples/blob/main/vae/main.py
# But made a bit more flexible

# %%
import torch
import torch.utils.data
from torch import optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import random

from vae_utils import VAE, train

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 4
BATCH_SIZE = 128
SEED = 1992357

# Set random seeds for reproducibility
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)  
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# %%
train_dataset = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())
test_dataset = datasets.MNIST("../data", train=False, download=True, transform=transforms.ToTensor())

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
# %%
model = VAE(train_dataset.data[0, :, :].shape[0]).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# %%
if __name__ == "__main__":
    for epoch in range(1, EPOCHS + 1):
        train(epoch, model, train_loader, DEVICE, optimizer, loss_function="mse")
    
    single_image = train_dataset.data[1, :, :].float().unsqueeze(0).to(DEVICE) 
    with torch.no_grad():
        reconstruction, mu, logvar = model(single_image)
    print(f"Original image shape: {single_image.shape}")
    print(f"Reconstruction shape: {reconstruction.shape}")
    
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(train_dataset.data[1, :, :], cmap="grey")
    plt.title("Original")
    plt.subplot(1, 2, 2)
    plt.imshow(reconstruction.cpu().detach().view(28, 28), cmap="grey")
    plt.title("Reconstruction")
    plt.show()
# %%
# Lol funny to run the above and see how crazy blurry the reconstruction is with
# loss_function="mse" compared to loss_function="bce"
# %%
# %%
