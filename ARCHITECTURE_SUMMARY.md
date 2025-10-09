# ConvVAE Architecture - Quick Reference

## 📐 Exact Architecture Specifications

### ENCODER

```
Input: (B, 1, 28, 28)  [784 dims total]
    ↓
Conv2d(1→32, k=4, s=2, p=1) + BatchNorm + ReLU
    ↓
(B, 32, 14, 14)  [6,272 dims total] ✓ EXPANSION
    ↓
Conv2d(32→64, k=4, s=2, p=1) + BatchNorm + ReLU
    ↓
(B, 64, 7, 7)  [3,136 dims total] ✓ compression
    ↓
Conv2d(64→128, k=3, s=1, p=1) + BatchNorm + ReLU
    ↓
(B, 128, 7, 7)  [6,272 dims total] ✓ EXPANSION
    ↓
Flatten
    ↓
(B, 6272)
    ↓
Linear(6272 → 20) [mu]
Linear(6272 → 20) [logvar]
    ↓
(B, 20) × 2  ← LATENT DISTRIBUTION PARAMETERS
```

### REPARAMETERIZATION

```
mu, logvar = encoder(x)
std = exp(0.5 * logvar)
epsilon ~ N(0, I)
z = mu + std * epsilon
```

### DECODER

```
z: (B, 20)  ← LATENT CODE
    ↓
Linear(20 → 6272)
    ↓
Reshape
    ↓
(B, 128, 7, 7)
    ↓
ConvTranspose2d(128→64, k=4, s=2, p=1) + BatchNorm + ReLU
    ↓
(B, 64, 14, 14)  [12,544 dims total]
    ↓
ConvTranspose2d(64→32, k=4, s=2, p=1) + BatchNorm + ReLU
    ↓
(B, 32, 28, 28)  [25,088 dims total]
    ↓
Conv2d(32→1, k=3, s=1, p=1) + Sigmoid
    ↓
Output: (B, 1, 28, 28)  [784 dims total]
```

## 🔢 Parameter Count

```python
# Encoder
Conv1:  1×32×4×4 + 32 bias = 544
BN1:    32×2 (γ, β) = 64
Conv2:  32×64×4×4 + 64 bias = 32,832
BN2:    64×2 = 128
Conv3:  64×128×3×3 + 128 bias = 73,856
BN3:    128×2 = 256

FC_mu:     6272×20 + 20 bias = 125,460
FC_logvar: 6272×20 + 20 bias = 125,460

# Decoder
FC_decode: 20×6272 + 6272 bias = 131,712
ConvT1:    128×64×4×4 + 64 bias = 131,136
BN4:       64×2 = 128
ConvT2:    64×32×4×4 + 32 bias = 32,800
BN5:       32×2 = 64
Conv4:     32×1×3×3 + 1 bias = 289

TOTAL: ~654,729 parameters
```

## 📊 Dimensionality Journey

| Stage | Spatial | Channels | Total Dims | Change |
|-------|---------|----------|------------|--------|
| Input | 28×28 | 1 | 784 | - |
| After Conv1 | 14×14 | 32 | 6,272 | ×8.0 ⬆️ |
| After Conv2 | 7×7 | 64 | 3,136 | ×0.5 ⬇️ |
| After Conv3 | 7×7 | 128 | 6,272 | ×2.0 ⬆️ |
| **Latent** | - | - | **20** | **×0.003 ⬇️** |
| After FC_decode | 7×7 | 128 | 6,272 | ×313.6 ⬆️ |
| After ConvT1 | 14×14 | 64 | 12,544 | ×2.0 ⬆️ |
| After ConvT2 | 28×28 | 32 | 25,088 | ×2.0 ⬆️ |
| Output | 28×28 | 1 | 784 | ×0.03 ⬇️ |

**Compression ratio: 784 → 20 = 39.2:1**

## 🎨 What Each Layer "Sees"

### Encoder

**Conv1 (1→32, 14×14):**
- Receptive field: 4×4 pixels
- Learns: Basic edges, corners, simple gradients
- Example: "vertical edge", "diagonal line", "dot"

**Conv2 (32→64, 7×7):**
- Receptive field: ~10×10 pixels
- Learns: Combinations of edges, simple shapes
- Example: "T-junction", "curved corner", "parallel lines"

**Conv3 (64→128, 7×7):**
- Receptive field: ~14×14 pixels (half the image!)
- Learns: Digit parts, complex patterns
- Example: "top of '7'", "loop of '6'", "crossbar"

**FC to latent (20-dim):**
- Receptive field: Entire 28×28 image
- Learns: Global semantic features
- Example: "digit identity", "stroke thickness", "slant angle"

### Decoder

Mirrors encoder but in reverse:
- **Latent→FC**: Expand semantic code to spatial structure seed
- **ConvT1**: Broadcast coarse features spatially
- **ConvT2**: Refine spatial details
- **Conv4**: Final pixel-level reconstruction

## 🧪 Usage Examples

### Basic Training
```python
from vae_utils import ConvVAE, train

model = ConvVAE(latent_dim=20).to('cuda')
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

for epoch in range(30):
    train(epoch, model, train_loader, 'cuda', optimizer, 
          loss_function='bce', beta=1.0)
```

### With KLD Warmup
```python
for epoch in range(1, 31):
    beta = min(1.0, epoch / 10)  # Warmup over 10 epochs
    train(epoch, model, train_loader, 'cuda', optimizer,
          loss_function='bce', beta=beta)
```

### Reconstruction
```python
model.eval()
with torch.no_grad():
    recon, z, mu, logvar = model(test_images)  # test_images: (B, 1, 28, 28)
    
    # Sample from latent
    z_random = torch.randn(16, 20).to('cuda')
    generated = model.decode(z_random)
    
    # Interpolation
    z1, z2 = mu[0], mu[1]
    z_interp = 0.3*z1 + 0.7*z2
    interpolated = model.decode(z_interp.unsqueeze(0))
```

## 🎯 Hyperparameter Recommendations

### MNIST / Fashion-MNIST
```python
latent_dim = 10-20    # Sweet spot
batch_size = 128
learning_rate = 3e-4
epochs = 30
beta_warmup = 10      # epochs
loss_function = 'bce'
```

### CelebA (if scaling up)
```python
latent_dim = 128-256
batch_size = 64
learning_rate = 1e-4
epochs = 50-100
beta_warmup = 20
loss_function = 'bce'
# + Add more conv layers for 64x64 images
```

## 🐛 Common Issues & Fixes

### Issue: Blurry Reconstructions
**Cause:** MSE loss encourages averaging
**Fix:** Use BCE loss or add perceptual loss

### Issue: KLD → 0 (Posterior Collapse)
**Cause:** Decoder ignores latent code
**Fix:** 
- Reduce β or use warmup
- Add "free bits" constraint
- Reduce decoder capacity

### Issue: High KLD, Poor Reconstruction
**Cause:** β too high or model too weak
**Fix:**
- Reduce β
- Increase encoder/decoder capacity
- Train longer

### Issue: All Samples Look Similar
**Cause:** Latent space too constrained
**Fix:**
- Lower β (β-VAE approach)
- Increase latent_dim
- Check if variance is learned (not fixed)

## 📈 Expected Performance (MNIST, 30 epochs)

```
Epoch 1:  Loss: ~180  Recon: ~165  KLD: ~15   (β=0.1)
Epoch 10: Loss: ~105  Recon: ~95   KLD: ~10   (β=1.0)
Epoch 30: Loss: ~95   Recon: ~85   KLD: ~10   (β=1.0)
```

Visual quality:
- Epoch 5: Recognizable but noisy
- Epoch 15: Clear with minor artifacts
- Epoch 30: Sharp, minimal artifacts

## 🔬 Advanced: Making It Even Better

### 1. Residual Connections
```python
class ResBlock(nn.Module):
    def forward(self, x):
        return x + self.conv_block(x)  # Skip connection!
```

### 2. Attention Mechanisms
```python
# Self-attention in latent bottleneck
attention = F.softmax(Q @ K.T / sqrt(d), dim=-1) @ V
```

### 3. Hierarchical VAE
```python
# Multiple latent levels
z_high = encode_high(x)          # Global features
z_low = encode_low(x, z_high)    # Local details
```

### 4. VQ-VAE (Vector Quantized)
```python
# Discrete latent codes instead of continuous
z_discrete = quantize(z_continuous, codebook)
```

These are advanced topics - stick with the base ConvVAE first!

