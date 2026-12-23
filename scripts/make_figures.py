"""Generate README charts from actual stored results (requires matplotlib)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
scores=pd.read_csv(root/"results/forecast_metrics.csv",dtype={"sku":str})
scores=scores[scores.sku=="ALL"]
inv=pd.read_csv(root/"results/inventory_metrics.csv",dtype={"sku":str})
inv=inv[(inv.sku=="ALL")&(inv.split=="test")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
models=["seasonal_naive","sarima","xgboost"]
palette=["#67788a","#2e6786","#38866a"]
test=scores[scores.split=="test"].set_index("method").loc[models]
bars=ax[0].bar(["Seasonal naive","SARIMA","XGBoost"],100*test.wape,color=palette)
ax[0].bar_label(bars,fmt="%.1f%%",padding=4)
ax[0].set_ylim(0,105);ax[0].set_ylabel("Weighted absolute percentage error")
ax[0].set_title("Test forecast error (lower is better)",loc="left",fontweight="bold")
labels=["Fixed baseline","Pooled optimized","SKU optimized"]
policies=["baseline","pooled_optimized","sku_optimized"]
for label,policy,color in zip(labels,policies,palette):
    row=inv[inv.policy==policy].iloc[0]
    ax[1].scatter(row.fill_rate*100,row.total_cost,s=105,color=color,label=label,zorder=3)
ax[1].axvline(95,color="#a45c33",ls="--",lw=1.4,label="95% target")
ax[1].set_ylim(inv.total_cost.min()*.94,inv.total_cost.max()*1.06)
ax[1].set_xlim(92.8,95.8)
ax[1].set_xlabel("Test simulated unit fill rate (%)")
ax[1].set_ylabel("Simulated total cost (£)")
ax[1].set_title("Cost-service trade-off",loc="left",fontweight="bold")
ax[1].legend(fontsize=9,loc="upper left",frameon=False)
fig.savefig(root/"docs/benchmark.png",dpi=160,bbox_inches="tight")
