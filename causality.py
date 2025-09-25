# %%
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
