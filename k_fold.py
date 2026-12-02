from statistics import mean

from svr_tracking import K, load_data, run_fold, save_tracking_plot


FOLDS = (
    (2021, 2022),
    (2022, 2023),
    (2023, 2024),
    (2024, 2025),
)


def main():
    returns, membership = load_data()
    folds = FOLDS
    if 2020 in returns.index.year and 2020 in membership.index.year:
        folds = ((2020, 2021), *folds)
    else:
        print("2020 prices and membership are required for the 2020 → 2021 fold.")
    scores = []

    print(f"{'Train':>5} {'Test':>5} {'Eligible':>8} {'Selected':>8} "
          f"{'Held':>6} {'Missing':>8} {'Daily RMSE':>12}", flush=True)

    for train_year, test_year in folds:
        fold = run_fold(returns, membership, train_year, test_year, K)
        scores.append(fold["rmse"])
        save_tracking_plot(fold)
        print(
            f"{train_year:>5} {test_year:>5} {fold['eligible']:>8} "
            f"{len(fold['weights']):>8} {len(fold['held']):>6} "
            f"{fold['missing_test_returns']:>8} {fold['rmse']:>12.4%}",
            flush=True,
        )

    print(f"\nMean daily tracking RMSE across {len(scores)} folds: {mean(scores):.4%}")
    print("Saved a chart for each test year as svr_vs_spy_<year>.png.")


if __name__ == "__main__":
    main()
