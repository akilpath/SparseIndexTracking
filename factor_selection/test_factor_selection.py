"""Unit and integration tests for Corielli & Marcellino (2006) stock selection."""

import unittest

import numpy as np
import pandas as pd

from factor_selection import estimate_pca_factors, select_stocks


class TestFactorSelectionSynthetic(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 300, 30
        r1, r2 = 3, 2
        # Integrated random-walk factors + stationary factors (paper Eq. 9)
        f1 = np.cumsum(rng.standard_normal((n_obs, r1)), axis=0)
        f2 = rng.standard_normal((n_obs, r2))
        f = np.hstack([f1, f2])
        lam = rng.uniform(0.2, 1.0, size=(n_assets, r1 + r2))
        eps = 0.5 * rng.standard_normal((n_obs, n_assets))
        # Shift prices positive
        p_mat = 50.0 + f @ lam.T + eps

        dates = pd.date_range("2023-01-01", periods=n_obs, freq="B")
        tickers = [f"STK{i:02d}" for i in range(n_assets)]
        self.prices = pd.DataFrame(p_mat, index=dates, columns=tickers)
        self.index_prices = pd.Series(p_mat.mean(axis=1), index=dates, name="IDX")

    def test_select_exact_n_stocks_strict_order(self):
        res = select_stocks(
            self.prices,
            self.index_prices,
            n_stocks=8,
            var_threshold=0.999,
            r2_min=0.80,
        )
        self.assertEqual(len(res.selected_tickers), 8)
        self.assertEqual(len(set(res.selected_tickers)), 8)
        self.assertEqual(len(res.selection_history), 8)
        self.assertGreaterEqual(res.n_factors, 1)
        # Factor correlations should be sorted descending
        corrs = res.factor_index_correlations
        self.assertEqual(corrs, sorted(corrs, reverse=True))

    def test_unmodified_stopping_reaches_r2_min(self):
        res = select_stocks(
            self.prices,
            self.index_prices,
            n_stocks=None,
            var_threshold=0.99,
            r2_min=0.80,
        )
        self.assertGreater(len(res.selected_tickers), 0)
        for f_idx, r2 in res.factor_r2.items():
            self.assertGreater(r2, 0.80, msg=f"Factor {f_idx} did not exceed r2_min")

    def test_shortfall_modes(self):
        # With only 1 factor and r2_min=0.80, fewer than 15 stocks are needed
        with self.assertRaises(ValueError):
            select_stocks(
                self.prices,
                self.index_prices,
                n_stocks=15,
                n_factors=1,
                r2_min=0.80,
                on_shortfall="raise",
            )

        res_ret = select_stocks(
            self.prices,
            self.index_prices,
            n_stocks=15,
            n_factors=1,
            r2_min=0.80,
            on_shortfall="return",
        )
        self.assertLess(len(res_ret.selected_tickers), 15)

        res_exp = select_stocks(
            self.prices,
            self.index_prices,
            n_stocks=15,
            n_factors=1,
            r2_min=0.80,
            on_shortfall="expand_factors",
        )
        self.assertEqual(len(res_exp.selected_tickers), 15)

    def test_standardize_modes(self):
        for mode in ("none", "zscore", "initial"):
            res = select_stocks(
                self.prices,
                self.index_prices,
                n_stocks=6,
                var_threshold=0.999,
                r2_min=0.80,
                standardize=mode,
            )
            self.assertEqual(len(res.selected_tickers), 6)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            select_stocks(self.prices, self.index_prices.iloc[:-1], n_stocks=5)
        with self.assertRaises(ValueError):
            select_stocks(self.prices, self.index_prices, n_stocks=100)
        with self.assertRaises(ValueError):
            estimate_pca_factors(self.prices, var_threshold=1.5)


class TestFactorSelectionSP500(unittest.TestCase):
    def test_sp500_2023_train_window(self):
        adj_close = pd.read_parquet("data/adj_close.parquet")
        mask = pd.read_parquet("data/constituents_mask.parquet")

        train_slice = slice("2023-01-01", "2023-12-31")
        spy_train = adj_close.loc[train_slice, "SPY"]
        p_raw = adj_close.drop(columns=["SPY"]).loc[train_slice]

        last_day = p_raw.index[-1]
        eligible = mask.loc[last_day] & p_raw.notna().all(axis=0)
        p_train = p_raw.loc[:, eligible]

        res = select_stocks(
            p_train,
            spy_train,
            n_stocks=25,
            var_threshold=0.999,
            r2_min=0.80,
            standardize="none",
        )
        self.assertEqual(len(res.selected_tickers), 25)
        self.assertEqual(len(set(res.selected_tickers)), 25)
        self.assertTrue(all(t in p_train.columns for t in res.selected_tickers))


if __name__ == "__main__":
    unittest.main(verbosity=2)
