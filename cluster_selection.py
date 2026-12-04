import pandas as pd
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.preprocessing import StandardScaler


# --- Preprocessing ---
def correlation_dist( # (Mantegna 1999)
    rho: np.ndarray # NxN correlation matrix
    ) -> np.ndarray: 
    
    dist = np.sqrt(2 * (1 - rho))
    return dist

def correlation_distance_matrix(X: pd.DataFrame) -> np.ndarray: # (Focardi & Fabozzi 2004) + (Dose & Cincotti 2005)

    correlation_mat = X.corr(method="pearson").clip(-1.0, 1.0) # generate NxN correlation matrix, clipped to avoid rounding errs
    correlation_mat = correlation_mat.to_numpy()

    dist_mat = correlation_dist(correlation_mat) # convert to metric distance matrix

    dist_mat = 0.5 * (dist_mat + dist_mat.T) # force symmetry
    np.fill_diagonal(dist_mat, 0.0) # force 0 diaganol
    return dist_mat

def standardize_returns(X: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X.to_numpy())  # (T, N)
    return X_std.T  # (N, T)



# --- Clustering ---
def cluster_hierarchical_agglomerative( # hierarchical cluster based on correlation distance (Focardi & Fabozzi 2004) + (Dose & Cincotti 2005)
    dist_mat: np.ndarray,     # correlation distance matrix
    k: int = 10,              # number of clusters
    linkage: str = "average"
    ) -> np.ndarray:
    clustering = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage=linkage)

    cluster_labels = clustering.fit_predict(dist_mat)
    
    return cluster_labels

def cluster_kmeans( # non-hierarchical cluster based on euclidian distance (after stocks have been standardized)
    X: np.ndarray,
    k: int = 10,
    random_state: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:

    kmeans = KMeans(n_clusters=k, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X)
    return cluster_labels



# --- Selection ---
def select_by_medoid( # (Dose & Cincotti 2005)
    cluster_labels: np.ndarray,
    dist_mat: np.ndarray,
    tickers: np.ndarray | list[str] | None=None
    ) -> list[str] | list[int]:

    selected_ids = []
    for cluster_id in np.unique(cluster_labels):
        members = np.where(cluster_labels == cluster_id)[0]

        local_dist = dist_mat[np.ix_(members, members)] # distance matrix for the cluster

        local_medoid_idx = np.argmin(local_dist.sum(axis=1))
        global_medoid_idx = int(members[local_medoid_idx])
        selected_ids.append(global_medoid_idx)
    
    if tickers is not None:
        return [str(tickers[i]) for i in selected_ids]
    return selected_ids

def select_by_correlation( # (Dose & Cincotti 2005)
    cluster_labels: np.ndarray,
    X: pd.DataFrame,
    y: pd.Series,
    tickers: np.ndarray | list[str] | None=None
    ) -> list[str] | list[int]:

    corrs = X.corrwith(y).fillna(-np.inf) # correlation of every stock with SPY

    labels = pd.Series(np.asarray(cluster_labels), index=X.columns)

    selected_tickers = []
    for cluster_id in sorted(labels.unique()):
        members = labels[labels == cluster_id].index
        best_ticker = corrs.loc[members].idxmax()
        selected_tickers.append(best_ticker)

    return selected_tickers


# cross validation
def train_test_slice(
    X: pd.DataFrame,
    y: pd.DataFrame,
    mask: pd.DataFrame,
    train_yr: int
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train_slice = slice(f"{train_yr}-01-01", f"{train_yr}-12-31")
    test_slice = slice(f"{train_yr + 1}-01-01", f"{train_yr + 1}-12-31")

    X_train_raw = X.loc[train_slice]
    y_train = y.loc[train_slice]
    X_test_raw = X.loc[test_slice]
    y_test = y.loc[test_slice]


    last_train_day = X_train_raw.index[-1]
    is_member = mask.loc[last_train_day]
    has_complete_train = X_train_raw.notna().all(axis=0)

    eligible_tickers = is_member.index[is_member & has_complete_train]

    X_train = X_train_raw[eligible_tickers]
    X_test = X_test_raw[eligible_tickers].fillna(0.0)  # or drop/handle delistings explicitly
    return X_train, y_train, X_test, y_test

def run_fold_combinations(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k: int = 10,
    linkage: str = "average",
    random_state: int = 42,
) -> dict[str, list[str]]:
    tickers = X_train.columns
    selections: dict[str, list[str]] = {}

    # Hierarchical
    dist_mat = correlation_distance_matrix(X_train)
    hc_labels = cluster_hierarchical_agglomerative(dist_mat, k=k, linkage=linkage)

    selections["hierarchical_medoid"] = select_by_medoid(hc_labels, dist_mat, tickers)
    selections["hierarchical_corr"] = select_by_correlation(hc_labels, X_train, y_train)

    # K-Means
    X_std_stocks = standardize_returns(X_train)
    km_labels = cluster_kmeans(X_std_stocks, k=k, random_state=random_state)

    selections["kmeans_centroid"] = select_by_medoid(km_labels, dist_mat, tickers)
    selections["kmeans_corr"] = select_by_correlation(km_labels, X_train, y_train)

    return selections

if __name__ == "__main__":
    # Load data
    adj_close = pd.read_parquet("data/adj_close.parquet")
    mask = pd.read_parquet("data/constituents_mask.parquet")

    returns = adj_close.pct_change().iloc[1:] # simple returns
    mask = mask.loc[returns.index]

    y = returns["SPY"]
    X_all = returns.drop(columns=["SPY"])
    train_years = [2021, 2022, 2023, 2024]
    k = 10

    all_results: dict[tuple[int, int], dict[str, list[str]]] = {}

    for train_yr in train_years:
        test_yr = train_yr + 1
        X_train, y_train, X_test, y_test = train_test_slice(X_all, y, mask, train_yr)

        fold_selections = run_fold_combinations(X_train, y_train, k=k, linkage="complete")
        all_results[(train_yr, test_yr)] = fold_selections

        print(f"\nFold: Train {train_yr}, Test {test_yr} (Universe: {X_train.shape[1]} stocks)")
        for combo_name, selected_tickers in fold_selections.items():
            print(f"  {combo_name:<32}: {selected_tickers}")