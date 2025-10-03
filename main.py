# Interactive python script to get an understanding of VAE's, they're actually really simple it seems coding-wise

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
for epoch in range(1, EPOCHS + 1):
    train(epoch, model, train_loader, DEVICE, optimizer, loss_function="mse")

# %%
# Simple model saving - just save the whole model
torch.save(model, 'models/vae_model.pth')
print("Model saved!")

model = torch.load('models/vae_model.pth', map_location=DEVICE, weights_only=False)
model.eval()

# %%
test_image = test_dataset[1][0].unsqueeze(0).to(DEVICE)

with torch.no_grad():
    reconstruction, mu, logvar = model(test_image)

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

# %%
for epoch in range(1, EPOCHS + 1):
    train(epoch, model, train_loader, DEVICE, optimizer, loss_function="bce")

# %%
test_image = test_dataset[1][0].unsqueeze(0).to(DEVICE)

with torch.no_grad():
    reconstruction, mu, logvar = model(test_image)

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
# %%
# BCE does way better

# %%
