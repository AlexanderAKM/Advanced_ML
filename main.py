# Interactive python script to get an understanding of VAE's, they're actually really simple it seems coding-wise

# %%
import torch
import torch.utils.data
from torch import optim
from torchvision import datasets, transforms
from torch.nn import functional as F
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
    train(epoch, model, train_loader, DEVICE, optimizer, loss_function="bce")

# %%
len(test_dataset)
# %%
# Simple model saving - just save the whole model
torch.save(model, 'models/vae_model.pth')
print("Model saved!")

model = torch.load('models/vae_model.pth', map_location=DEVICE, weights_only=False)
model.eval()

# %%
test_image = test_dataset[1][0].unsqueeze(0).to(DEVICE)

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
# Working on implementing the idea. So roughly:
# TODO: Should we do another loop where we do multiple samples per latent space?
# TODO: Otherwise it might not be robust enough?
# for i in range(len(eval_dataset)):
#   latent variables <- encoder(image)
#   Reconstruction score baseline[i] <- decoder(sample(latent variables))
#   Reconstruction mean ablation[i] <- decoder(mean)
#   for j in range(len(latent_space)):
#       Reconstruction score intervention[i][j] <- decoder(sample(latent variables[set i to mean]))
# TODO: Introduce BCE and SSIM scores as well

recon_sample = []
recon_mean = []
recon_intervention = []
model.eval()

for i, image in enumerate(test_dataset.data[:100]):
    image = image.float().unsqueeze(0).to(DEVICE) / 255.0  
    
    recon_sample_image, z, mu, logvar = model(image)
    recon_mean_image = model.decode(mu)
    
    sample_error = F.mse_loss(recon_sample_image, image.view(-1, 784), reduction='mean').item()
    mean_error = F.mse_loss(recon_mean_image, image.view(-1, 784), reduction='mean').item()
    
    recon_sample.append(sample_error)
    recon_mean.append(mean_error)
    
    intervention_errors = []
    for j in range(mu.shape[1]):  
        copy_z = z.clone()  
        copy_z[0, j] = mu[0, j]  
        recon_intervention_image = model.decode(copy_z)
        
        intervention_error = F.mse_loss(recon_intervention_image, image.view(-1, 784), reduction='mean').item()
        intervention_errors.append(intervention_error)
    
    recon_intervention.append(intervention_errors)

recon_sample, recon_mean, recon_intervention


# %%
len(recon_sample)
np.mean(recon_sample), np.mean(recon_mean), np.mean(recon_intervention)
# %%
for i in range(20):
    print(np.mean(recon_intervention[i]))

# %%
