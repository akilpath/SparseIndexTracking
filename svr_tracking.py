from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.optimize import minimize
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


DATA_DIR = Path(__file__).resolve().parent / "data"
K = 25
TRAIN_YEAR = 2023
TEST_YEAR = 2024
HELD_WEIGHT_THRESHOLD = 1e-6


def save_tracking_plot(fold):
    daily = fold["daily"]
    test_year = fold["test_year"]
    rmse = fold["rmse"]
    cumulative = (1 + daily).cumprod() - 1
    start = pd.DataFrame(
        0.0,
        index=[pd.Timestamp(f"{test_year - 1}-12-31")],
        columns=daily.columns,
    )
    cumulative = pd.concat([start, cumulative])

    figure = Figure(figsize=(10.5, 6.4), layout="constrained")
    FigureCanvasAgg(figure)
    top, bottom = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    figure.suptitle(
        f"SVR portfolio vs. SPY in {test_year}",
        fontsize=17,
        fontweight="bold",
    )
    for name, color in [("SPY", "#263c65"), ("Portfolio", "#097c82")]:
        top.plot(
            cumulative.index,
            cumulative[name],
            color=color,
            linewidth=2,
            label=f"{name} ({cumulative[name].iloc[-1]:+.2%})",
        )
    top.set_ylabel("Cumulative return")
    top.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    top.legend(loc="upper left", frameon=False)

    gap = daily["Portfolio"] - daily["SPY"]
    bottom.bar(gap.index, 100 * gap, width=1, color="#097c82")
    bottom.set_title(f"Portfolio minus SPY | Daily RMSE {rmse:.4%}", loc="left")
    bottom.set_ylabel("Daily gap (pp)")
    locator = AutoDateLocator()
    bottom.xaxis.set_major_locator(locator)
    bottom.xaxis.set_major_formatter(ConciseDateFormatter(locator))

    for axis in (top, bottom):
        axis.axhline(0, color="#64748b", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e2e8f0")
        axis.spines[["right", "top"]].set_visible(False)

    plot_path = DATA_DIR.parent / f"svr_vs_spy_{test_year}.png"
    figure.savefig(plot_path, dpi=170, facecolor="white")
    return plot_path


def load_data():
    prices = pd.read_parquet(DATA_DIR / "adj_close.parquet")
    membership = pd.read_parquet(DATA_DIR / "constituents_mask.parquet")
    returns = prices.pct_change(fill_method=None).iloc[1:]
    return returns, membership

# first 200 days: stock selection using RBF(Radial Basis Function) SVR
def select_stocks(X_train, y_train, k):
    if not 1 <= k <= X_train.shape[1]:
        raise ValueError(f"k must be between 1 and {X_train.shape[1]}.")

    # fit SVR on the early part of the training year and rank on the rest
    cutoff = int(0.8 * len(X_train))
    selector = make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=0.1, gamma="scale", epsilon=0.001),
    )
    selector.fit(X_train.iloc[:cutoff], y_train.iloc[:cutoff])

    # last 50 days: shuffles a single stock's returns and measures the impact on model's performance
    importance = permutation_importance(
        selector,
        X_train.iloc[cutoff:],
        y_train.iloc[cutoff:],
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
    )
    ranked = pd.Series(importance.importances_mean, index=X_train.columns)
    return ranked.nlargest(k).index

# weight selection
def fit_weights(X_train, y_train):
    # fit weights that sum to 100% on the full training year
    # use percentage-point returns to give the solver a well-scaled objective
    stock_returns = 100 * X_train.to_numpy()
    benchmark_returns = 100 * y_train.to_numpy()
    n_stocks = X_train.shape[1]

    def tracking_loss(weights):
        residuals = stock_returns @ weights - benchmark_returns
        return (
            0.5 * np.mean(residuals**2),
            stock_returns.T @ residuals / len(residuals),
        )
    # find weights that minimizes squared daily gaps (non-neg & equal to 100%)
    result = minimize(
        tracking_loss,
        x0=np.full(n_stocks, 1 / n_stocks),
        jac=True,
        method="SLSQP", #SciPy Sequential Least Squares Programming
        bounds=[(0, 1)] * n_stocks,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
        options={"ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Portfolio weight fit failed: {result.message}")
    return pd.Series(result.x, index=X_train.columns, name="weight")


def run_fold(returns, membership, train_year, test_year, k):
    if test_year != train_year + 1:
        raise ValueError("The test year must immediately follow the training year.")

    train = returns.loc[str(train_year)]
    test = returns.loc[str(test_year)]

    # eligibility uses membership at year-end and coverage within that year.
    train_stocks = train.drop(columns="SPY")
    members = membership.loc[train.index[-1], train_stocks.columns]
    eligible = train_stocks.columns[members & train_stocks.notna().all()]
    y_train = train["SPY"]
    selected = select_stocks(train_stocks[eligible], y_train, k)
    weights = fit_weights(train_stocks[selected], y_train)

    X_test = test[selected]
    #  let each holding compound independently, no rebalancing
    holding_values = (1 + X_test.fillna(0.0)).cumprod().mul(weights, axis="columns")
    portfolio_value = holding_values.sum(axis=1)
    portfolio_returns = portfolio_value / portfolio_value.shift(fill_value=1.0) - 1
    daily = pd.DataFrame({
        "Portfolio": portfolio_returns,
        "SPY": test["SPY"],
    })
    gap = daily["Portfolio"] - daily["SPY"]
    return {
        "test_year": test_year,
        "eligible": len(eligible),
        "weights": weights,
        "held": weights[weights > HELD_WEIGHT_THRESHOLD].sort_values(ascending=False),
        "missing_test_returns": int(X_test.isna().sum().sum()),
        "daily": daily,
        "rmse": float(np.sqrt(gap.pow(2).mean())),
    }


def main():
    returns, membership = load_data()
    fold = run_fold(returns, membership, TRAIN_YEAR, TEST_YEAR, K)
    held = fold["held"]
    print(f"Eligible stocks: {fold['eligible']}")
    print(f"Selected: {len(fold['weights'])} | Held: {len(held)}")
    print(f"Missing test returns filled with zero: {fold['missing_test_returns']}")
    print(f"{TEST_YEAR} daily tracking RMSE: {fold['rmse']:.4%}")
    print("\nPortfolio weights:")
    print(held.to_string(float_format=lambda weight: f"{weight:.2%}"))
    plot_path = save_tracking_plot(fold)
    print(f"\nSaved tracking plot to {plot_path}")


if __name__ == "__main__":
    main()
