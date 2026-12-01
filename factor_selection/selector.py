"""Factor-based stock selection from Corielli & Marcellino (2006).

Implements the two-stage stock selection procedure described in Sections 5.1 and 5.2
of:
    Corielli, F., & Marcellino, M. (2006). Factor based index tracking.
    Journal of Banking & Finance, 30(8), 2215-2233.

Overview of the procedure:
    1. Estimate common factors from historical price levels via PCA (Section 5.1),
       selecting `r` factors using either an explained-variance threshold
       (`var_threshold`) or an explicit factor count (`n_factors`).
    2. Order the `r` factors by their absolute correlation with the target index.
    3. Greedily reconstruct each ordered factor using OLS regressions on a growing
       set of selected stocks, adding at each step the unselected stock with the
       highest absolute correlation with the current regression residual until
       `R^2 > r2_min` or `n_stocks` stocks have been selected (Section 5.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

StandardizeMode = Literal["none", "zscore", "initial"]
ShortfallMode = Literal["raise", "return", "expand_factors"]


@dataclass
class FactorSelectionResult:
    """Outputs and diagnostics from the factor-based stock selection procedure."""

    selected_tickers: list[str]
    n_factors: int
    explained_variance_ratio: np.ndarray
    factor_order: list[int]
    factor_index_correlations: list[float]
    factor_r2: dict[int, float]
    selection_history: list[dict[str, object]]


def _abs_corr_with_columns(vec: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Compute |corr(vec, mat[:, j])| for every column j of mat."""
    v = vec - vec.mean()
    m = mat - mat.mean(axis=0, keepdims=True)
    v_norm = float(np.sqrt(np.sum(v * v)))
    m_norm = np.sqrt(np.sum(m * m, axis=0))
    denom = v_norm * m_norm
    corr = np.zeros(mat.shape[1], dtype=float)
    valid = denom > 1e-12
    if v_norm > 1e-12:
        corr[valid] = np.abs((v @ m[:, valid]) / denom[valid])
    return corr


def _ols_r2_and_residual(y: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit OLS with an intercept and return (R^2, residual vector)."""
    n_obs = y.shape[0]
    design = np.column_stack([np.ones(n_obs, dtype=float), x])
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    sst = float(np.sum((y - y.mean()) ** 2))
    sse = float(np.sum(resid * resid))
    r2 = 1.0 - sse / sst if sst > 1e-12 else 1.0
    return r2, resid


def _prepare_price_matrix(
    prices: pd.DataFrame,
    standardize: StandardizeMode | bool,
) -> np.ndarray:
    """Convert price DataFrame to a (T, N) float array with optional scaling."""
    if isinstance(standardize, bool):
        mode: StandardizeMode = "zscore" if standardize else "none"
    else:
        mode = standardize

    mat = prices.to_numpy(dtype=float)
    if mode == "none":
        return mat
    if mode == "zscore":
        std = mat.std(axis=0, ddof=1, keepdims=True)
        std = np.where(std > 1e-12, std, 1.0)
        return (mat - mat.mean(axis=0, keepdims=True)) / std
    if mode == "initial":
        p0 = mat[0:1, :]
        if np.any(np.abs(p0) <= 1e-12):
            raise ValueError("Cannot use standardize='initial' when any stock has zero initial price.")
        return mat / p0
    raise ValueError(f"Unsupported standardize mode: {standardize!r}")


def estimate_pca_factors(
    prices: pd.DataFrame,
    var_threshold: float = 0.999,
    n_factors: int | None = None,
    standardize: StandardizeMode | bool = "none",
) -> tuple[np.ndarray, int, np.ndarray]:
    """Estimate price-level factors via PCA (Corielli & Marcellino, Section 5.1).

    Args:
        prices: DataFrame of shape (T, N) containing historical price levels.
        var_threshold: Cumulative variance ratio threshold in (0, 1] used to
            select `r` when `n_factors` is None. Defaults to 0.999 as in the paper.
        n_factors: Optional explicit number of factors `r`. Overrides `var_threshold`.
        standardize: How to scale constituent prices before PCA:
            - "none" (or False): raw price levels, centered only (paper default).
            - "zscore" (or True): zero-mean, unit-variance per stock (correlation PCA).
            - "initial": divide each stock by its initial price p_0 before centering.

    Returns:
        Tuple of (all_factors, r, explained_variance_ratio) where:
            - all_factors: (T, K) array of all principal component scores.
            - r: number of retained factors.
            - explained_variance_ratio: (K,) array of variance shares per component.
    """
    if prices.isna().any().any():
        raise ValueError("`prices` contains NaN values; drop or impute missing data first.")
    n_obs, n_assets = prices.shape
    if n_obs < 2 or n_assets < 1:
        raise ValueError("`prices` must have at least 2 time periods and 1 stock.")

    mat = _prepare_price_matrix(prices, standardize=standardize)
    centered = mat - mat.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    eigvals = (s ** 2) / (n_obs - 1)
    total_var = float(eigvals.sum())
    if total_var <= 1e-12:
        raise ValueError("Total variance of `prices` is zero; cannot extract PCA factors.")

    explained_var_ratio = eigvals / total_var
    all_factors = u * s

    if n_factors is not None:
        if not (1 <= n_factors <= all_factors.shape[1]):
            raise ValueError(
                f"`n_factors` must be between 1 and {all_factors.shape[1]}, got {n_factors}."
            )
        r = int(n_factors)
    else:
        if not (0.0 < var_threshold <= 1.0):
            raise ValueError(f"`var_threshold` must be in (0, 1], got {var_threshold}.")
        cum_var = np.cumsum(explained_var_ratio)
        r = int(np.searchsorted(cum_var, var_threshold, side="left") + 1)
        r = min(r, all_factors.shape[1])

    return all_factors, r, explained_var_ratio


def select_stocks(
    prices: pd.DataFrame,
    index_prices: pd.Series,
    n_stocks: int | None = None,
    var_threshold: float = 0.999,
    n_factors: int | None = None,
    r2_min: float = 0.80,
    standardize: StandardizeMode | bool = "none",
    on_shortfall: ShortfallMode = "raise",
) -> FactorSelectionResult:
    """Select tracking stocks using Corielli & Marcellino (2006) Section 5.2.

    Follows the paper's strict factor-by-factor greedy residual-correlation order:
    factors are ranked by |corr(factor, index_prices)|, and stocks are added
    sequentially until each factor reaches R^2 > r2_min (or `n_stocks` is reached).

    Note on `n_stocks` and stopping behavior:
        In the original paper, the number of selected stocks is endogenous and
        determined by `var_threshold` (or `n_factors`) and `r2_min`. When `n_stocks`
        is specified, selection stops immediately once `n_stocks` tickers are chosen.
        If all `r` factors reach `r2_min` before `n_stocks` tickers are selected,
        behavior is controlled by `on_shortfall`:
            - "raise" (default): raise ValueError so you can increase
              `var_threshold`, `n_factors`, or `r2_min`.
            - "return": return the fewer-than-`n_stocks` tickers selected.
            - "expand_factors": continue through remaining PCA factors (> r) in
              order of index correlation until `n_stocks` is reached.

    Args:
        prices: (T, N) DataFrame of historical constituent price levels.
        index_prices: Length-T Series of index price levels aligned with `prices`.
        n_stocks: Target number of stocks to select. If None, runs the unmodified
            paper stopping rule until all `r` factors satisfy R^2 > r2_min.
        var_threshold: Cumulative PCA variance threshold (default 0.999).
        n_factors: Optional explicit number of PCA factors `r` (overrides `var_threshold`).
        r2_min: Minimum R^2 required per factor before moving to the next (default 0.80).
        standardize: Price scaling before PCA ("none", "zscore", or "initial").
        on_shortfall: Action if all `r` factors finish with fewer than `n_stocks`.

    Returns:
        FactorSelectionResult with selected tickers and step-by-step diagnostics.
    """
    if not prices.index.equals(index_prices.index):
        raise ValueError("`prices` and `index_prices` must have identical indices.")
    if index_prices.isna().any():
        raise ValueError("`index_prices` contains NaN values.")
    if not (0.0 <= r2_min < 1.0):
        raise ValueError(f"`r2_min` must be in [0, 1), got {r2_min}.")

    n_assets = prices.shape[1]
    if n_stocks is not None and not (1 <= n_stocks <= n_assets):
        raise ValueError(f"`n_stocks` must be between 1 and {n_assets}, got {n_stocks}.")

    all_factors, r, explained_var_ratio = estimate_pca_factors(
        prices=prices,
        var_threshold=var_threshold,
        n_factors=n_factors,
        standardize=standardize,
    )

    p_mat = prices.to_numpy(dtype=float)
    index_arr = index_prices.to_numpy(dtype=float)
    tickers = list(prices.columns)

    # Step 1: Order the `r` retained factors by |corr(factor, index)| descending.
    retained_factors = all_factors[:, :r]
    retained_corrs = _abs_corr_with_columns(index_arr, retained_factors)
    factor_order = [int(i) for i in np.argsort(-retained_corrs)]
    factor_index_corrs = [float(retained_corrs[i]) for i in factor_order]

    # Optionally prepare remaining factors (> r) if on_shortfall == "expand_factors".
    extra_order: list[int] = []
    if on_shortfall == "expand_factors" and all_factors.shape[1] > r:
        extra_factors = all_factors[:, r:]
        extra_corrs = _abs_corr_with_columns(index_arr, extra_factors)
        extra_order = [int(r + i) for i in np.argsort(-extra_corrs)]

    selected_idx: list[int] = []
    selected_set: set[int] = set()
    factor_r2: dict[int, float] = {}
    history: list[dict[str, object]] = []

    def _process_factor(rank_pos: int, f_idx: int) -> None:
        f = all_factors[:, f_idx]

        # Step 4-5: For the first factor, rank shares by correlation with the factor
        # and initialize the regression with the highest-correlated share.
        if not selected_idx:
            corrs = _abs_corr_with_columns(f, p_mat)
            best_j = int(np.argmax(corrs))
            selected_idx.append(best_j)
            selected_set.add(best_j)
            r2, resid = _ols_r2_and_residual(f, p_mat[:, selected_idx])
            history.append(
                {
                    "step": len(selected_idx),
                    "factor_rank": rank_pos,
                    "factor_idx": f_idx,
                    "ticker": tickers[best_j],
                    "r2": float(r2),
                }
            )
        else:
            # Step 8: Regress the next factor on all stocks included up to now.
            r2, resid = _ols_r2_and_residual(f, p_mat[:, selected_idx])

        # Step 6-7: Add the stock with highest |corr(price, residual)| until R^2 > r2_min.
        while r2 <= r2_min and len(selected_idx) < n_assets:
            if n_stocks is not None and len(selected_idx) >= n_stocks:
                break
            corrs = _abs_corr_with_columns(resid, p_mat)
            for j in selected_set:
                corrs[j] = -1.0
            best_j = int(np.argmax(corrs))
            selected_idx.append(best_j)
            selected_set.add(best_j)
            r2, resid = _ols_r2_and_residual(f, p_mat[:, selected_idx])
            history.append(
                {
                    "step": len(selected_idx),
                    "factor_rank": rank_pos,
                    "factor_idx": f_idx,
                    "ticker": tickers[best_j],
                    "r2": float(r2),
                }
            )

        factor_r2[f_idx] = float(r2)

    for rank_pos, f_idx in enumerate(factor_order, start=1):
        if n_stocks is not None and len(selected_idx) >= n_stocks:
            break
        _process_factor(rank_pos, f_idx)

    if n_stocks is not None and len(selected_idx) < n_stocks:
        if on_shortfall == "expand_factors":
            for offset, f_idx in enumerate(extra_order, start=len(factor_order) + 1):
                if len(selected_idx) >= n_stocks:
                    break
                _process_factor(offset, f_idx)
        elif on_shortfall == "raise":
            raise ValueError(
                f"Only {len(selected_idx)} stocks were selected across r={r} factors "
                f"(var_threshold={var_threshold}, r2_min={r2_min}), which is fewer than "
                f"n_stocks={n_stocks}. Increase var_threshold/n_factors or r2_min, or "
                f"pass on_shortfall='expand_factors'."
            )
        elif on_shortfall != "return":
            raise ValueError(f"Unsupported on_shortfall mode: {on_shortfall!r}")

    if n_stocks is not None and len(selected_idx) < n_stocks and on_shortfall == "expand_factors":
        raise ValueError(
            f"Exhausted all {all_factors.shape[1]} PCA factors with only "
            f"{len(selected_idx)} stocks selected (< n_stocks={n_stocks})."
        )

    return FactorSelectionResult(
        selected_tickers=[tickers[j] for j in selected_idx],
        n_factors=r,
        explained_variance_ratio=explained_var_ratio[:r],
        factor_order=factor_order,
        factor_index_correlations=factor_index_corrs,
        factor_r2=factor_r2,
        selection_history=history,
    )
