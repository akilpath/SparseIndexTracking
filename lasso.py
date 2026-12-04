"""
Adaptive LASSO index tracking (two-step approach from Dhingra et al.):
  1. Penalties divided by ridge weights; LARS picks the K stocks.
  2. Refit their weights with w >= 0 and sum(w) = 1.

  Run:  .venv/Scripts/python lasso.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, lars_path

from ridge import ALPHA, buy_and_hold, constrained_ridge, eligible_stocks, load_returns, plot_results, rmse

K = 20  # number of stocks to keep in the portfolio


def select_k_lars(X, y, k):
    """
    Non-negative LASSO path via LARS: return the indices of the first k stocks to enter.
    """
    _, _, coefs = lars_path(X, y, method="lasso", positive=True)
    n_selected = (coefs > 0).sum(axis=0)
    step = np.argmax(n_selected >= k)  # first breakpoint with at least k stocks
    return np.argsort(coefs[:, step])[::-1][:k]


def lasso_weights(X, y, k):
    """
    Select k stocks with adaptive non-negative LASSO, then refit with w >= 0 and sum(w) = 1.
    """
    # Percent returns, for the same solver-scaling reason as in ridge.py
    X, y = X * 100, y * 100

    # Step 1: adaptive non-negative LASSO selects the stocks (no sum-to-1 rule here,
    # otherwise the L1 penalty is always exactly 1 and selects nothing).
    # Penalty on stock j is divided by its ridge weight g_j.
    # Equivalent trick: multiply column j by g_j, then run plain LASSO.
    # Stocks with g_j = 0 would get an infinite penalty, so they are dropped.
    g = Ridge(alpha=ALPHA, fit_intercept=False, positive=True).fit(X, y).coef_
    X = X.loc[:, g > 0]
    X_scaled = X * g[g > 0]
    selected = X.columns[select_k_lars(X_scaled.to_numpy(), y.to_numpy(), k)]

    # Step 2: refit the weights with w >= 0 and sum(w) = 1, no penalty
    w = constrained_ridge(X[selected].to_numpy(), y.to_numpy(), alpha=0.0)
    return pd.Series(w, index=selected).sort_values(ascending=False)


def main():
    y, X, mask = load_returns()
    splits = []

    # Walk-forward: train on one year, test on the next
    for train_year in [2021, 2022, 2023, 2024]:
        test_year = train_year + 1
        X_train, y_train = X.loc[str(train_year)], y.loc[str(train_year)]
        X_test, y_test = X.loc[str(test_year)], y.loc[str(test_year)]

        stocks = eligible_stocks(X_train, mask)
        w = lasso_weights(X_train[stocks], y_train, K)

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

    plot_results(splits, name="Adaptive LASSO", k=K)


if __name__ == "__main__":
    main()
