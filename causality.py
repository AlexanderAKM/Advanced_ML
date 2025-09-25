# %%
from dowhy import CausalModel
import dowhy.datasets
import matplotlib.pyplot as plt
# %%
data = dowhy.datasets.linear_dataset(
    beta=10,
    num_common_causes=5,
    num_instruments=2,
    num_samples=10000
)
# %%
plt.hist(data["df"]["y"], 50)
data["df"].describe()
# %%
