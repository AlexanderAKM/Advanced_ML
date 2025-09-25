# %% [markdown]
# There are **two hypotheses** 
# 1. Epistemic uncertainty: The encoder is uncertain about the input so the posterior is broad
# and sampling gives different plausible outputs and when we average we get blurred reconstructions
# 2. Likelihood mismatch: Apparently even when the latent is certain, the decoder is forced by its Gaussian assumption to "smear" fine details.
# 
# So, we think of the latent vector $z = (z_1, z_2, ..., z_d)$ as the variables of a structured causal model. Then we have two cases:
# 1. The blur disappears when we fix/intervene on a certain latent $z_i$. Then the blur was caused by uncertainty in that latent. Supports 1.
# 2. The blur persists even when latents are fixed gives support for hypothesis 2 as the decoder always seems to avergae.
#
# **Methodology**
# 1. Train a $\beta$-VAE so we get somewhat disentangled latents
# 2. Pick a test input. We encode it and get $\mu, \sigma$ of latent disteribution
# 3. Generate reconstructions multiple times by sampling $z \sim q(z|x)$. We measure blur by {idk?} ChatGPT says e.g., SSIM. This is the **baseline**.
# 4. We do interventions where we replace one latent dimension with its mean value, decode again, generate multiple samples (only other latents)
# and measure the blur again.
# 5. Compare the blurs. If fixing that particular latent reduced the variance of reconstructions and sharpened things it's epistemic uncertainty.
#
# We can repeat across different latents and different inputs. 
# All in all, we might show that uncertainty in latents causes the bluriness. 
# We can record three runs:
# 1. baseline: sample $z \sim q(z|x)$ $k$ times -> decode -> compute sharpness + variance
# 2. mean (ablation rather than intervention): set $z = \mu (x)$ -> decode once -> compute sharpness
# 3. Counterfactual interventions: for each dim $i$, set $z_i =c$ (keep other dims sampled) -> decode $k$ times -> compute sharpness + variance
#
# If the third increases sharpness and reduces variance significantly (for some $i$), that's evidence blur is caused by uncertainty in that factor
# # %%
from dowhy import CausalModel
import dowhy.datasets
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import numpy as np

# %%
np.random.seed(0)
N = 1000
weather = np.random.binomial(1, 0.5, N)
umbrella = (weather + np.random.binomial(1, 0.1, N)) > 0
wetground = (weather | umbrella.astype(int)).astype(int)
# %%
data = pd.DataFrame({"Weather": weather, "Umbrella": umbrella.astype(int), "WetGround": wetground})
data
# %%
model = CausalModel(
    data=data,
    treatment="Umbrella",
    outcome="WetGround",
    common_causes=["Weather"]  
)
model.view_model()

# %%
identified_estimand = model.identify_effect()
estimate = model.estimate_effect(identified_estimand, method_name="backdoor.propensity_score_matching")
print(estimate)
# %%
