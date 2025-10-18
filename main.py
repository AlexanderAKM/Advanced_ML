# Interactive python script to get an understanding of VAE's, they're actually really simple it seems coding-wise

# %%
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.utils.data
from torch import optim
from torchvision import datasets, transforms
from torch.nn import functional as F
import numpy as np
import pandas as pd

from vae_utils import VAE, ConvVAE, train
from utils import plot_example, analyze_dataset_diversity


# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 10
BATCH_SIZE = 256

# %%
train_dataset = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())
test_dataset = datasets.MNIST("../data", train=False, download=True, transform=transforms.ToTensor())

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# %%
# Dataset Diversity Analysis - higher score = more diverse dataset
mnist_diversity = analyze_dataset_diversity(train_dataset, device=DEVICE, n_samples=1000)
print(f"MNIST diversity: {mnist_diversity:.4f}")

# %%
# Compare 5 grayscale datasets
from torchvision.datasets import Omniglot

datasets_to_compare = {
    'MNIST': datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'FashionMNIST': datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'KMNIST': datasets.KMNIST("../data", train=True, download=True, transform=transforms.ToTensor()),
    'EMNIST': datasets.EMNIST("../data", split='balanced', train=True, download=True, transform=transforms.ToTensor()),
    'Omniglot': Omniglot("../data", background=True, download=True, transform=transforms.ToTensor())
}

print("\nDataset Diversity Comparison:")
print("-" * 40)
results = {}
for name, ds in datasets_to_compare.items():
    div = analyze_dataset_diversity(ds, device=DEVICE, n_samples=1000)
    print(f"{name:15} {div:.4f}")
    results[name] = div
print("-" * 40)

print(results)

# %%
model = VAE(train_dataset.data[0, :, :].shape[0]).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# %%
for epoch in range(1, EPOCHS + 1):
    train(epoch, model, train_loader, DEVICE, optimizer, loss_function="bce")

# %%
# Saving and loading model
torch.save(model, "models/mnist_vae_model.pth")
model = torch.load('models/mnist_vae_model.pth', map_location=DEVICE, weights_only=False)

# %%
# Plotting test example
plot_example(test_dataset, DEVICE, model)
# %%
# WORKING VERSION OF INTERVENTION 
#  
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
all_logvars = []
model.eval()

for i, image in enumerate(test_dataset.data[:100]):
    image = image.float().unsqueeze(0).to(DEVICE) / 255.0  
    
    recon_sample_image, z, mu, logvar = model(image)
    recon_mean_image = model.decode(mu)
    
    sample_error = F.mse_loss(recon_sample_image, image.view(-1, 784), reduction='mean').item()
    mean_error = F.mse_loss(recon_mean_image, image.view(-1, 784), reduction='mean').item()
    
    recon_sample.append(sample_error)
    recon_mean.append(mean_error)
    all_logvars.append(logvar.detach().cpu().numpy())
    
    intervention_errors = []
    for j in range(mu.shape[1]):  
        copy_z = z.clone()  
        copy_z[0, j] = mu[0, j]  
        recon_intervention_image = model.decode(copy_z)
        
        intervention_error = F.mse_loss(recon_intervention_image, image.view(-1, 784), reduction='mean').item()
        intervention_errors.append(intervention_error)
    
    recon_intervention.append(intervention_errors)

df = pd.DataFrame(recon_intervention)
print(np.mean(recon_sample), np.mean(recon_mean))

for i in range(20):
    print(np.mean(df.iloc[:, i]))
    means_intervention_mnist = [np.mean(df.iloc[:, i]) for i in range(20)]

# %%
# Let's inspect the differences between the interventions of the different datasets
mean_recon_sample_mnist = np.mean(recon_sample)
mean_recon_mean_mnist = np.mean(recon_mean)
diff_mean_mnist = mean_recon_sample_mnist - mean_recon_mean_mnist

ratio_per_dim = [0] * 20
for i in range(20):
    ratio_per_dim[i] = (mean_recon_sample_mnist - means_intervention_mnist[i]) / diff_mean_mnist

print(ratio_per_dim, sum(ratio_per_dim), sum([ratio_per_dim[i] > 0.075 for i in range(len(ratio_per_dim))]))
# Looking how many dimensions contribute significantly more than 1/20th part of the reduction

# Interestingly, here the sum of the ratios is higher than for fashionmnist,
# could that be because this dataset is simpler so there is less interaction
# in the latent space?
# %%
# Now for FashionMNIST
train_FMNIST = datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor())
test_FMNIST = datasets.FashionMNIST("../data", train=False, download=True, transform=transforms.ToTensor())
train_loader_FMNIST = torch.utils.data.DataLoader(train_FMNIST, batch_size=BATCH_SIZE, shuffle=True)
test_loader_FMNIST = torch.utils.data.DataLoader(test_FMNIST, batch_size=BATCH_SIZE, shuffle=False)

# %%
fmnist_model = VAE(train_FMNIST.data[0, :, :].shape[0]).to(DEVICE)
optimizer = optim.Adam(fmnist_model.parameters(), lr=1e-3)

# %%
for epoch in range(1, EPOCHS + 1):
    train(epoch, fmnist_model, train_loader_FMNIST, DEVICE, optimizer, loss_function="bce")

# %%
torch.save(fmnist_model, "models/fmnist_vae_model.pth")
fmnist_model = torch.load("models/fmnist_vae_model.pth", map_location=DEVICE, weights_only=False)
# %%
plot_example(test_FMNIST, DEVICE, fmnist_model)

# %%

recon_sample = []
recon_mean = []
recon_intervention = []
all_logvars = []
fmnist_model.eval()

for i, image in enumerate(test_FMNIST.data[:100]):
    image = image.float().unsqueeze(0).to(DEVICE) / 255.0  
    
    recon_sample_image, z, mu, logvar = fmnist_model(image)
    recon_mean_image = fmnist_model.decode(mu)
    
    sample_error = F.mse_loss(recon_sample_image, image.view(-1, 784), reduction='mean').item()
    mean_error = F.mse_loss(recon_mean_image, image.view(-1, 784), reduction='mean').item()
    
    recon_sample.append(sample_error)
    recon_mean.append(mean_error)
    all_logvars.append(logvar.detach().cpu().numpy())
    
    intervention_errors = []
    for j in range(mu.shape[1]):  
        copy_z = z.clone()  
        copy_z[0, j] = mu[0, j]  
        recon_intervention_image = fmnist_model.decode(copy_z)
        
        intervention_error = F.mse_loss(recon_intervention_image, image.view(-1, 784), reduction='mean').item()
        intervention_errors.append(intervention_error)
    
    recon_intervention.append(intervention_errors)

df = pd.DataFrame(recon_intervention)
print(np.mean(recon_sample), np.mean(recon_mean))

for i in range(20):
    print(np.mean(df.iloc[:, i]))
    means_intervention_fmnist = [np.mean(df.iloc[:, i]) for i in range(20)]

# %%
# Let's inspect the differences between the interventions of the different datasets
print(np.var(means_intervention_fmnist), np.var(means_intervention_mnist))
mean_recon_sample_fmnist = np.mean(recon_sample)
mean_recon_mean_fmnist = np.mean(recon_mean)
diff_mean_fmnist = mean_recon_sample_fmnist - mean_recon_mean_fmnist

ratio_per_dim = [0] * 20
for i in range(20):
    ratio_per_dim[i] = (mean_recon_sample_fmnist - means_intervention_fmnist[i]) / diff_mean_fmnist

print(ratio_per_dim, sum(ratio_per_dim), sum([ratio_per_dim[i] > 0.075 for i in range(len(ratio_per_dim))]))

# Actually really interesting to see that here we also see that there is interaction
# in the dimensions which reduces reconstruction error, because in this case 
# it's around 0.957 total explanation


# %%
# Now we're trying the better model with better training
conv_model = ConvVAE(latent_dim=20, img_channels=1).to(DEVICE)
optimizer = optim.Adam(conv_model.parameters(), lr=5e-4)
scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
# %%
for epoch in range(1, 10):
    beta = min(1.0, epoch / 10)
    avg_loss, avg_recon, avg_kld = train(epoch=epoch, model=conv_model, train_loader=train_loader_FMNIST, beta=beta, loss_function="bce", optimizer=optimizer, device=DEVICE)
    scheduler.step(avg_loss)

torch.save(conv_model, "models/fmnist_convvae_model.pth")
# %%
plot_example(test_FMNIST, DEVICE, conv_model)
# %%
