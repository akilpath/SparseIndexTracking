"""Sparse index tracking of SPY with Ridge Regression (fit -> keep top K -> refit).

Run:  .venv/Scripts/python ridge.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

K = 20          # number of stocks to keep in the portfolio
ALPHA = 1.0     # ridge penalty strength (on percent returns)


def load_returns():
    """Simple daily returns for SPY (y) and all stocks (X), plus the membership mask."""
    prices = pd.read_parquet("data/adj_close.parquet")
    mask = pd.read_parquet("data/constituents_mask.parquet")
    returns = prices.pct_change().iloc[1:]
    return returns["SPY"], returns.drop(columns=["SPY"]), mask.loc[returns.index]


def eligible_stocks(X_train, mask):
    """S&P 500 members on the last training day with complete data over the training year."""
    is_member = mask.loc[X_train.index[-1]]
    complete = X_train.notna().all()
    return X_train.columns[is_member & complete]


def constrained_ridge(X, y, alpha):
    """Minimize ||Xw - y||^2 + alpha * ||w||^2 with w >= 0 and sum(w) = 1."""
    n = X.shape[1]
    result = minimize(
        lambda w: (np.sum((X @ w - y) ** 2) + alpha * np.sum(w ** 2),
                   2 * X.T @ (X @ w - y) + 2 * alpha * w),
        x0=np.full(n, 1 / n),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-10, "maxiter": 1000},
    )
    return result.x


def ridge_weights(X, y, k, alpha=ALPHA):
    """Fit ridge on all stocks, keep the k largest weights, refit on those k.

    The refit forces weights to be non-negative (no short selling) and sum to 1.
    """
    # Use percent returns: raw daily returns (~0.01) are so small that the
    # solver stops before converging. Scaling X and y by 100 leaves the weights unchanged.
    X, y = X * 100, y * 100

    # Step 1: rank all stocks with a non-negative ridge fit
    model = Ridge(alpha=alpha, fit_intercept=False, positive=True).fit(X, y)
    top_k = X.columns[np.argsort(model.coef_)[::-1][:k]]

    # Step 2: refit on the top k with the weights summing to 1
    w = constrained_ridge(X[top_k].to_numpy(), y.to_numpy(), alpha)
    return pd.Series(w, index=top_k).sort_values(ascending=False)


def buy_and_hold(X, w):
    """Daily returns of buying the weights on day 1 and never rebalancing."""
    value = ((1 + X.fillna(0.0)).cumprod() * w).sum(axis=1)
    return value.pct_change().fillna(value.iloc[0] - 1)


def rmse(portfolio, target):
    """Daily tracking RMSE (%): root mean squared daily return gap."""
    return np.sqrt(((portfolio - target) ** 2).mean()) * 100


def plot_split(ax, train_year, portfolio, target, train_rmse, test_rmse, portfolio_label):
    """Cumulative return (%) for SPY vs the portfolio, restarting at 0% each year."""
    for year in [train_year, train_year + 1]:
        start = pd.Series([0.0], index=[pd.Timestamp(f"{year - 1}-12-31")])
        for returns, color, label in [(target, "#f47230", "SPY"),
                                      (portfolio, "#257de0", portfolio_label)]:
            cumulative = ((1 + returns.loc[str(year)]).cumprod() - 1) * 100
            ax.plot(pd.concat([start, cumulative]), color=color, lw=2,
                    label=label if year == train_year else None)
    ax.axhline(0, color="#999999", lw=1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    split = pd.Timestamp(f"{train_year + 1}-01-01")
    ax.axvline(split, color="#666666", lw=1, ls="--")
    ax.text(split, 1.0, f"Train  (RMSE {train_rmse:.3f}%)  ", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", color="#666666")
    ax.text(split, 1.0, f"  Test  (RMSE {test_rmse:.3f}%)", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", color="#666666")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title(f"Train {train_year} → Test {train_year + 1}", color="#191919", pad=18)
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#666666")


def plot_results(splits, name="Ridge", k=K):
    """Draw one panel per split and save the figure to results/<name>_K<k>.png.

    Each split is (train_year, portfolio, target, train_rmse, test_rmse).
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, split in zip(axes.flat, splits):
        plot_split(ax, *split, portfolio_label=f"{name} portfolio (K={k})")

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.supylabel("Cumulative return", color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    Path("results").mkdir(exist_ok=True)
    path = f"results/{name.lower().replace(' ', '_')}_K{k}.png"
    fig.savefig(path, dpi=150)
    print(f"Saved plot: {path}")


def main():
    y, X, mask = load_returns()
    splits = []

    # Walk-forward: train on one year, test on the next
    for train_year in [2021, 2022, 2023, 2024]:
        test_year = train_year + 1
        X_train, y_train = X.loc[str(train_year)], y.loc[str(train_year)]
        X_test, y_test = X.loc[str(test_year)], y.loc[str(test_year)]

        stocks = eligible_stocks(X_train, mask)
        w = ridge_weights(X_train[stocks], y_train, K)

        # Buy the portfolio at the start of each year and hold it
        train_port = buy_and_hold(X_train[w.index], w)
        test_port = buy_and_hold(X_test[w.index], w)

        splits.append((
            train_year,
            pd.concat([train_port, test_port]),
            pd.concat([y_train, y_test]),
            rmse(train_port, y_train),
            rmse(test_port, y_test),
        ))

    plot_results(splits)


if __name__ == "__main__":
    main()
