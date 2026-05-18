import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats

np.random.seed(42)
n = 400

gender = np.random.choice(["Male", "Female"], size=n, p=[0.55, 0.45])
race = np.random.choice(["White", "Black", "Hispanic", "Asian", "Other"], size=n,
                        p=[0.55, 0.18, 0.14, 0.09, 0.04])

x1 = np.round(np.random.normal(50, 10, n)).astype(int)
x2 = np.round(np.random.normal(50, 10, n)).astype(int)
x3 = np.round(np.random.normal(50, 10, n)).astype(int)

x1 = np.clip(x1, 20, 80)
x2 = np.clip(x2, 20, 80)
x3 = np.clip(x3, 20, 80)

cr = np.round(0.35 * x1 + 0.25 * x2 + 0.20 * x3 + np.random.normal(0, 8, n)).astype(int)
cr = np.clip(cr, 1, 100)

d = pd.DataFrame({"gender": gender, "race": race, "x1": x1, "x2": x2, "x3": x3, "cr": cr})

tc = (d["x1"] + d["x2"] + d["x3"]) / 3
cutoff = np.quantile(tc, 0.60)
d["sel"] = (tc >= cutoff).astype(int)

def cronbach_alpha(df):
    k = df.shape[1]
    item_vars = df.var(axis=0, ddof=1)
    total_var = df.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_vars.sum() / total_var)

alpha_data = d[["x1", "x2", "x3"]]
a = cronbach_alpha(alpha_data)
print(f"Cronbach's Alpha: {a:.3f}")

sr_ref = d[d["race"] == "White"]["sel"].mean()

groups = ["Black", "Hispanic", "Asian", "Other"]
ai_res = []
for g in groups:
    sr_g = d[d["race"] == g]["sel"].mean()
    ai_res.append({"group": g, "sr": sr_g, "ratio": sr_g / sr_ref})

ai_res = pd.DataFrame(ai_res)
print(ai_res)

sr_m = d[d["gender"] == "Male"]["sel"].mean()
sr_f = d[d["gender"] == "Female"]["sel"].mean()
ratio_gend = sr_f / sr_m
print(f"Gender AI Ratio (F/M): {ratio_gend:.3f}")

v1 = stats.pearsonr(d["x1"], d["cr"])[0]
v2 = stats.pearsonr(d["x2"], d["cr"])[0]
v3 = stats.pearsonr(d["x3"], d["cr"])[0]

print(f"Validity - x1: {v1:.3f}, x2: {v2:.3f}, x3: {v3:.3f}")

X = d[["x1", "x2", "x3"]]
y = d["cr"]
m1 = LinearRegression().fit(X, y)
y_pred = m1.predict(X)
print(f"R-squared: {r2_score(y, y_pred):.3f}")
print(f"Coefficients - x1: {m1.coef_[0]:.3f}, x2: {m1.coef_[1]:.3f}, x3: {m1.coef_[2]:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].scatter(tc, d["cr"], alpha=0.4)
m_line, b_line, _, _, _ = stats.linregress(tc, d["cr"])
x_line = np.linspace(tc.min(), tc.max(), 100)
axes[0].plot(x_line, m_line * x_line + b_line, color="red")
axes[0].set_xlabel("Total Composite")
axes[0].set_ylabel("Criterion Rating")

d.boxplot(column="cr", by="race", ax=axes[1])
axes[1].set_xlabel("Race/Ethnicity")
axes[1].set_ylabel("Criterion Rating")

axes[2].bar(ai_res["group"], ai_res["ratio"], color="steelblue")
axes[2].axhline(y=0.80, linestyle="--", color="red")
axes[2].set_xlabel("Group")
axes[2].set_ylabel("Adverse Impact Ratio")

plt.tight_layout()
plt.show()
