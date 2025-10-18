# Grayscale Datasets for Diversity Analysis

## About ImageNet Normalization

**Source**: The values `mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]` come from computing the mean and standard deviation of the **ImageNet dataset** across RGB channels.

**Why use them?**
- ResNet18 was trained on ImageNet with these exact normalization values
- To get meaningful embeddings, we **must** use the same normalization
- This applies to **ALL datasets**, even grayscale ones

**Do you need to change it?**
- ❌ **NO** - Always use these values when using pretrained ImageNet models
- ✅ Even for MNIST, FashionMNIST, or any grayscale dataset
- The pretrained model expects inputs normalized this way

---

## 5 Grayscale Datasets for PyTorch

### 1. MNIST (Handwritten Digits)
```python
from torchvision import datasets, transforms

mnist = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())
# 60,000 training images, 28x28, 10 classes (digits 0-9)
# Diversity: ~0.60-0.70 (moderate - digits are fairly similar)
```

### 2. FashionMNIST (Clothing Items)
```python
fmnist = datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor())
# 60,000 training images, 28x28, 10 classes (t-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot)
# Diversity: ~0.70-0.80 (higher - more complex shapes and textures)
```

### 3. KMNIST (Japanese Characters - Kuzushiji)
```python
kmnist = datasets.KMNIST("../data", train=True, download=True, transform=transforms.ToTensor())
# 60,000 training images, 28x28, 10 classes (Hiragana characters)
# Diversity: ~0.65-0.75 (similar structure to MNIST but more complex strokes)
```

### 4. EMNIST (Extended MNIST - Letters + Digits)
```python
emnist = datasets.EMNIST("../data", split='balanced', train=True, download=True, transform=transforms.ToTensor())
# 112,800 training images, 28x28, 47 classes (digits + uppercase + lowercase letters)
# Diversity: ~0.70-0.80 (high - many different character types)
# Other splits: 'byclass', 'bymerge', 'digits', 'letters', 'mnist'
```

### 5. Omniglot (Multiple Writing Systems)
```python
from torchvision.datasets import Omniglot

omniglot = Omniglot("../data", background=True, download=True, transform=transforms.ToTensor())
# 19,280 images (background set), 105x105, 964 classes (characters from 30 alphabets)
# Diversity: ~0.75-0.85 (very high - characters from Greek, Hebrew, Sanskrit, etc.)
# Most diverse handwritten character dataset!
```

---

## Quick Comparison Code

```python
from torchvision import datasets, transforms
from torchvision.datasets import Omniglot
from utils import analyze_dataset_diversity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load all datasets
mnist = datasets.MNIST("../data", train=True, download=True, transform=transforms.ToTensor())
fmnist = datasets.FashionMNIST("../data", train=True, download=True, transform=transforms.ToTensor())
kmnist = datasets.KMNIST("../data", train=True, download=True, transform=transforms.ToTensor())
emnist = datasets.EMNIST("../data", split='balanced', train=True, download=True, transform=transforms.ToTensor())
omniglot = Omniglot("../data", background=True, download=True, transform=transforms.ToTensor())

# Analyze diversity (use same n_samples for fair comparison)
n = 1000

print("Dataset Diversity Comparison:")
print("-" * 40)
mnist_div = analyze_dataset_diversity(mnist, DEVICE, n_samples=n)
print(f"MNIST:         {mnist_div:.4f}")

fmnist_div = analyze_dataset_diversity(fmnist, DEVICE, n_samples=n)
print(f"FashionMNIST:  {fmnist_div:.4f}")

kmnist_div = analyze_dataset_diversity(kmnist, DEVICE, n_samples=n)
print(f"KMNIST:        {kmnist_div:.4f}")

emnist_div = analyze_dataset_diversity(emnist, DEVICE, n_samples=n)
print(f"EMNIST:        {emnist_div:.4f}")

omniglot_div = analyze_dataset_diversity(omniglot, DEVICE, n_samples=n)
print(f"Omniglot:      {omniglot_div:.4f}")
print("-" * 40)

# Expected ranking (from least to most diverse):
# MNIST < KMNIST < FashionMNIST < EMNIST < Omniglot
```

---

## Dataset Characteristics

| Dataset | Images | Size | Classes | Complexity | Expected Diversity |
|---------|--------|------|---------|------------|-------------------|
| MNIST | 60k | 28×28 | 10 | Simple digits | ⭐⭐⭐ |
| FashionMNIST | 60k | 28×28 | 10 | Clothing shapes | ⭐⭐⭐⭐ |
| KMNIST | 60k | 28×28 | 10 | Japanese characters | ⭐⭐⭐⭐ |
| EMNIST | 112k | 28×28 | 47 | Letters + digits | ⭐⭐⭐⭐ |
| Omniglot | 19k | 105×105 | 964 | 30+ writing systems | ⭐⭐⭐⭐⭐ |

---

## Bonus Datasets (if interested)

### SVHN (Street View House Numbers)
```python
svhn = datasets.SVHN("../data", split='train', download=True, transform=transforms.ToTensor())
# Note: This is RGB (color), not grayscale, but often converted to grayscale
# 73,257 images, 32×32, real-world photos of house numbers
```

### USPS (Handwritten Digits from Mail)
```python
# Requires: pip install scikit-learn
from sklearn.datasets import load_digits
# 1,797 images, 8×8, very low resolution digits
```

### Chars74K (Characters in natural images)
```python
# Not in torchvision - requires manual download
# Mix of computer fonts and handwritten characters
```

---

## Important Notes

1. **Always use the same `n_samples`** when comparing datasets to ensure fair comparison
2. **Don't change normalization values** - they're tied to the pretrained model
3. **Larger, more diverse datasets** → higher scores
4. **Simple, repetitive datasets** → lower scores
5. The actual diversity values depend on the embedding model, but **rankings stay consistent**

---

## Interpretation Guide

For cosine distance with ResNet18 embeddings:

- **0.40-0.55**: Very low diversity (many duplicates or very similar samples)
- **0.55-0.65**: Low-moderate diversity (MNIST-like)
- **0.65-0.75**: Moderate-high diversity (FashionMNIST-like)
- **0.75-0.85**: High diversity (multiple distinct categories)
- **0.85+**: Very high diversity (extremely varied samples)

**Remember**: These are guidelines, not absolute thresholds!

