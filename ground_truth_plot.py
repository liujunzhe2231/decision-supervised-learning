import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from pathlib import Path

# ----------------------------
# Config
# ----------------------------
DATA_PATH = Path("./data/universe2.csv")
RESULT_DIR = Path("./result")

METHODS = ["maxsharpe", "maxsortino", "markowitz", "onehot"]
PICKLE_TMPL = "universe2_weights_{method}.pkl"
RF_MONTHLY = 0.0

# ----------------------------
# Load data
# ----------------------------
data = pd.read_csv(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])
data = data.sort_values(["date", "tradingitemid"])

prices = (
    data.pivot(index="date", columns="tradingitemid", values="div_adj_close")
    .sort_index()
)

tickers = sorted(prices.columns.tolist())
prices = prices[tickers].ffill()

rets = np.log(prices).diff().dropna()
month_key = rets.index.to_period("M").astype(str)

def to_numpy_1d(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    else:
        x = np.asarray(x)
    return x.reshape(-1)

def compute_metrics(weights_dict, method_name):
    any_key = next(iter(weights_dict.keys()))
    w0 = to_numpy_1d(weights_dict[any_key]).astype(float)
    if len(w0) != len(tickers):
        raise ValueError(f"[{method_name}] Weight length mismatch.")

    rows = []
    for m, idx in rets.groupby(month_key).groups.items():
        if m not in weights_dict:
            continue

        w = to_numpy_1d(weights_dict[m]).astype(float)

        daily_port = rets.loc[idx].to_numpy() @ w

        monthly_ret = daily_port.sum()
        monthly_vol = daily_port.std(ddof=1) * np.sqrt(len(daily_port))

        downside = np.minimum(daily_port, 0.0)
        monthly_downside = downside.std(ddof=1) * np.sqrt(len(daily_port))

        sharpe = np.nan if monthly_vol <= 0 else (monthly_ret - RF_MONTHLY) / monthly_vol
        sortino = np.nan if monthly_downside <= 0 else (monthly_ret - RF_MONTHLY) / monthly_downside

        rows.append((m, monthly_ret, monthly_vol, sharpe, sortino))

    df = pd.DataFrame(rows, columns=["month", "ret_log", "vol_month", "sharpe", "sortino"]).sort_values("month")
    df["month"] = pd.to_datetime(df["month"])

    df["ret_simple"] = np.expm1(df["ret_log"])
    df["cum_log"] = df["ret_log"].cumsum()
    df["cum_simple"] = np.exp(df["cum_log"]) - 1
    df["cum_growth"] = np.exp(df["cum_log"])  # strictly positive for log-scale

    df["method"] = method_name
    return df

# ----------------------------
# Load all methods
# ----------------------------
all_dfs = []
for method in METHODS:
    pkl_path = RESULT_DIR / PICKLE_TMPL.format(method=method)
    if not pkl_path.exists():
        print(f"Missing: {pkl_path}")
        continue

    with open(pkl_path, "rb") as f:
        wdict = pickle.load(f)

    dfm = compute_metrics(wdict, method)
    all_dfs.append(dfm)

res = pd.concat(all_dfs, ignore_index=True)

# ----------------------------
# Plot everything in ONE figure
# ----------------------------
fig, axs = plt.subplots(2, 2, figsize=(15, 10))
axs = axs.flatten()

# 1️⃣ Cumulative return (log scale)
for method, g in res.groupby("method"):
    axs[0].plot(g["month"], g["cum_growth"], label=method)

axs[0].set_title("Cumulative Return (Log Scale)")
axs[0].set_yscale("log")
axs[0].set_ylabel("Growth of $1")
axs[0].legend()

# 2️⃣ Monthly return
for method, g in res.groupby("method"):
    axs[1].plot(g["month"], g["ret_simple"], label=method)

axs[1].set_title("Monthly Return")
axs[1].set_ylabel("Return")

# 3️⃣ Monthly Sharpe
for method, g in res.groupby("method"):
    axs[2].plot(g["month"], g["sharpe"], label=method)

axs[2].set_title("Monthly Sharpe")
axs[2].set_ylabel("Sharpe")

# 4️⃣ Monthly Sortino
for method, g in res.groupby("method"):
    axs[3].plot(g["month"], g["sortino"], label=method)

axs[3].set_title("Monthly Sortino")
axs[3].set_ylabel("Sortino")

for ax in axs:
    ax.set_xlabel("Month")

plt.tight_layout()
plt.show()

# ----------------------------
# Summary table
# ----------------------------
summary = (
    res.groupby("method")
      .agg(
          months=("month", "count"),
          avg_monthly_ret=("ret_simple", "mean"),
          vol_of_monthly_ret=("ret_simple", "std"),
          avg_sharpe=("sharpe", "mean"),
          avg_sortino=("sortino", "mean"),
          final_cum_return=("cum_simple", "last"),
      )
      .sort_values("final_cum_return", ascending=False)
)

print("\n=== Summary ===")
print(summary.to_string(float_format=lambda x: f"{x:,.4f}"))