from typing import Optional, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import streamlit as st


# constants shared with the notebook
INDICATORS = {
    "EN.GHG.CO2.PC.CE.AR5": "co2_per_capita",
    "NY.GDP.PCAP.CD": "gdp_per_capita",
    "EG.FEC.RNEW.ZS": "renewable_pct",
    "SP.URB.TOTL.IN.ZS": "urban_pct",
    "EG.ELC.ACCS.ZS": "electricity_access_pct",
    "NV.IND.TOTL.ZS": "industry_pct_gdp",
}
RAW_FEATURES = ["gdp_per_capita", "renewable_pct", "urban_pct",
                "electricity_access_pct", "industry_pct_gdp"]
LOG_FEATURES = ["log_gdp", "renewable_pct", "urban_pct",
                "electricity_access_pct", "industry_pct_gdp"]
TARGET = "log_co2"
PRETTY = {
    "log_gdp": "GDP per capita (log)",
    "gdp_per_capita": "GDP per capita (US$)",
    "renewable_pct": "Renewable energy (% of final energy)",
    "urban_pct": "Urban population (%)",
    "electricity_access_pct": "Access to electricity (%)",
    "industry_pct_gdp": "Industry (% of GDP)",
    "co2_per_capita": "CO2 per capita (t)",
    "log_co2": "CO2 per capita (log t)",
}

# data path for pre cleaned csv with just raw 2019 data
DATA_PATH = os.path.join("data", "wb_2019.csv")

# default settings for model training 
DEFAULTS = {
    "features": LOG_FEATURES,
    "alpha": 0.05,
    "iterations": 3000,
    "test_size": 0.3,
    "seed": 100,
}

# problem-set functions
def normalize_z(array: np.ndarray,
                columns_means: Optional[np.ndarray] = None,
                columns_stds: Optional[np.ndarray] = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if columns_means is None:
        columns_means = np.mean(array, axis=0, keepdims=True)
    if columns_stds is None:
        columns_stds = np.std(array, axis=0, keepdims=True)
    out = (array - columns_means) / columns_stds
    return out, columns_means, columns_stds

def get_features_targets(df: pd.DataFrame,
                         feature_names: list[str],
                         target_names: list[str]
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[feature_names].copy(), df[target_names].copy()

def calc_linreg(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    beta = beta.reshape((-1, 1))
    return np.matmul(X, beta)

def compute_cost_linreg(X: np.ndarray, y: np.ndarray,
                        beta: np.ndarray) -> np.ndarray:
    y = y.reshape((-1, 1))
    beta = beta.reshape((-1, 1))
    m = X.shape[0]
    error = calc_linreg(X, beta) - y
    return np.squeeze(np.matmul(error.T, error) / (2 * m))

def prepare_feature(np_feature: np.ndarray) -> np.ndarray:
    ones = np.ones((np_feature.shape[0], 1))
    return np.concatenate((ones, np_feature), axis=1)

def gradient_descent_linreg(X: np.ndarray, y: np.ndarray, beta: np.ndarray,
                            alpha: float, num_iters: int
                            ) -> tuple[np.ndarray, np.ndarray]:
    y = y.reshape((-1, 1))
    beta = beta.reshape((-1, 1))
    m = X.shape[0]
    J_storage = np.zeros((num_iters, 1))
    for i in range(num_iters):
        error = calc_linreg(X, beta) - y
        beta = beta - alpha * (np.matmul(X.T, error) / m)
        J_storage[i] = compute_cost_linreg(X, y, beta)
    return beta, J_storage

def predict_linreg(array_feature: np.ndarray, beta: np.ndarray) -> np.ndarray:
    X = prepare_feature(array_feature)
    return calc_linreg(X, beta.reshape((-1, 1)))

def split_data(array_features: np.ndarray, array_target: np.ndarray,
               random_state: Optional[int] = None, test_size: float = 0.5
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if random_state is not None:
        np.random.seed(random_state)
    indices = np.arange(array_features.shape[0])
    np.random.shuffle(indices)
    num_test = int(test_size * len(indices))
    test_i, train_i = indices[:num_test], indices[num_test:]
    return (array_features[train_i], array_features[test_i],
            array_target[train_i], array_target[test_i])

def build_model_linreg(array_feature_train: np.ndarray,
                       array_target_train: np.ndarray,
                       beta: Optional[np.ndarray] = None,
                       alpha: float = 0.01,
                       iterations: int = 1500
                       ) -> tuple[dict[str, Any], np.ndarray]:
    if beta is None:
        beta = np.zeros((array_feature_train.shape[1] + 1, 1))
    array_feature_train = np.array(array_feature_train)
    array_target_train = np.array(array_target_train)
    z, means, stds = normalize_z(array_feature_train)
    X = prepare_feature(z)
    beta, J_storage = gradient_descent_linreg(
        X, array_target_train, beta, alpha, iterations)
    return {"beta": beta, "means": means, "stds": stds}, J_storage

# Additions
def predict_model_linreg(model: dict[str, Any],
                         array_feature: np.ndarray) -> np.ndarray:
    array_feature = np.array(array_feature, dtype=float)
    if array_feature.ndim == 1:
        array_feature = array_feature.reshape(1, -1)
    z, _, _ = normalize_z(array_feature, model["means"], model["stds"])
    return predict_linreg(z, model["beta"])


def mean_squared_error(target: np.ndarray, pred: np.ndarray) -> float:
    target = np.array(target).reshape(-1, 1)
    pred = np.array(pred).reshape(-1, 1)
    return float(np.mean((target - pred) ** 2))


def root_mean_squared_error(target: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(target, pred)))


def mean_absolute_error(target: np.ndarray, pred: np.ndarray) -> float:
    target = np.array(target).reshape(-1, 1)
    pred = np.array(pred).reshape(-1, 1)
    return float(np.mean(np.abs(target - pred)))


def r2_score(target: np.ndarray, pred: np.ndarray) -> float:
    target = np.array(target).reshape(-1, 1)
    pred = np.array(pred).reshape(-1, 1)
    ss_res = np.sum((target - pred) ** 2)
    ss_tot = np.sum((target - np.mean(target)) ** 2)
    return float(1 - ss_res / ss_tot)


def k_fold_indices(n_rows: int, k: int = 5,
                   random_state: Optional[int] = None) -> list[np.ndarray]:
    if random_state is not None:
        np.random.seed(random_state)
    indices = np.arange(n_rows)
    np.random.shuffle(indices)
    return np.array_split(indices, k)


def cross_val_rmse(array_features: np.ndarray, array_target: np.ndarray,
                   k: int = 5, alpha: float = 0.1, iterations: int = 3000,
                   random_state: int = 42) -> tuple[float, float]:
    folds = k_fold_indices(array_features.shape[0], k, random_state)
    scores = []
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        m, _ = build_model_linreg(array_features[train_idx],
                                  array_target[train_idx],
                                  alpha=alpha, iterations=iterations)
        p = predict_model_linreg(m, array_features[val_idx])
        scores.append(root_mean_squared_error(array_target[val_idx], p))
    scores = np.array(scores)
    return float(scores.mean()), float(scores.std())


def evaluate_model(y_true_log, y_pred_log, label: str = "") -> dict[str, Any]:
    # score in log space (primary) and tonnes (interpretable)
    y_true_log = np.array(y_true_log).reshape(-1, 1)
    y_pred_log = np.array(y_pred_log).reshape(-1, 1)
    t_true = np.exp(y_true_log)
    t_pred = np.exp(y_pred_log)
    return {
        "model": label,
        "RMSE_log": round(root_mean_squared_error(y_true_log, y_pred_log), 4),
        "R2_log": round(r2_score(y_true_log, y_pred_log), 4),
        "MAE_tonnes": round(mean_absolute_error(t_true, t_pred), 3),
        "RMSE_tonnes": round(root_mean_squared_error(t_true, t_pred), 3),
    }


def add_log_columns(df: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    df = df.copy()
    df["log_gdp"] = np.log(df["gdp_per_capita"].clip(lower=eps))
    df["log_co2"] = np.log(df["co2_per_capita"].clip(lower=eps))
    return df

# functions for Streamlit pages
@st.cache_data(show_spinner="Loading data…")
def load_data() -> tuple[pd.DataFrame, int, str]:
    """
    load the bundled csv and fall back to the World Bank API if absent
    """
    if os.path.exists(DATA_PATH):
        raw = pd.read_csv(DATA_PATH)
        source = "bundled CSV"
    else:
        import wbgapi as wb
        raw = wb.data.DataFrame(
            list(INDICATORS.keys()), economy="all", time=2019,
            index=["economy"], columns="series", labels=True, skipAggs=True,
        ).reset_index()
        raw = raw.rename(columns=INDICATORS).rename(
            columns={"economy": "country_code", "Country": "country"})
        source = "World Bank API (live)"

    before = len(raw)
    df = raw.dropna(subset=["co2_per_capita"] + RAW_FEATURES).copy()
    df = df.drop_duplicates(
        subset=[c for c in ["country_code"] if c in df.columns])
    df = add_log_columns(df).reset_index(drop=True)
    return df, before - len(df), source


@st.cache_data(show_spinner="Training…")
def _train_test_row_indices(n_rows: int, random_state: int, test_size: float):
    """
    reproduce split_data's shuffle to recover which original rows became
    train/test, so predictions can be mapped back to country names.
    """
    np.random.seed(random_state)
    indices = np.arange(n_rows)
    np.random.shuffle(indices)
    num_test = int(test_size * n_rows)
    return indices[num_test:], indices[:num_test]   # train_idx, test_idx


def train(features: tuple[str, ...], alpha: float, iterations: int,
          test_size: float, seed: int, _df: pd.DataFrame):
    """
    train one configuration, cached so pages share the same fitted model
    """
    features = list(features)
    df_f, df_t = get_features_targets(_df, features, [TARGET])
    X_tr, X_te, y_tr, y_te = split_data(
        df_f.to_numpy(), df_t.to_numpy(),
        random_state=seed, test_size=test_size)
    model, J = build_model_linreg(X_tr, y_tr, alpha=alpha,
                                  iterations=iterations)
    pred_te = predict_model_linreg(model, X_te)
    baseline = np.full(y_te.shape, y_tr.mean())

    train_idx, test_idx = _train_test_row_indices(len(_df), seed, test_size)
    name_col = "country" if "country" in _df.columns else (
        "country_code" if "country_code" in _df.columns else None)
    test_countries = (_df.iloc[test_idx][name_col].to_numpy()
                      if name_col else np.array([f"row {i}" for i in test_idx]))

    return {
        "model": model, "J": J,
        "X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te,
        "pred_test": pred_te,
        "test_countries": test_countries,
        "scores": evaluate_model(y_te, pred_te, "Linear regression"),
        "baseline": evaluate_model(y_te, baseline, "Baseline (train mean)"),
    }


def sidebar_controls(df: pd.DataFrame, source: str) -> dict:
    """
    render the shared sidebar
    """
    st.sidebar.title("⚙️ Model settings")
    st.sidebar.caption(f"Data source: {source}")

    features = st.sidebar.multiselect(
        "Features", LOG_FEATURES, default=DEFAULTS["features"],
        format_func=lambda c: PRETTY.get(c, c), key="features")
    alpha = st.sidebar.select_slider(
        "Learning rate (α)", [0.001, 0.005, 0.01, 0.05, 0.1, 0.5],
        value=DEFAULTS["alpha"], key="alpha")
    iterations = st.sidebar.slider(
        "Iterations", 500, 5000, DEFAULTS["iterations"], step=500,
        key="iterations")
    test_size = st.sidebar.slider(
        "Test set size", 0.1, 0.5, DEFAULTS["test_size"], step=0.05,
        key="test_size")
    seed = st.sidebar.number_input(
        "Random seed", value=DEFAULTS["seed"], step=1, key="seed")

    return {"features": features, "alpha": alpha, "iterations": iterations,
            "test_size": test_size, "seed": int(seed)}


def page_setup(title: str, icon: str = "🌍"):
    """
    boilerplate every page repeats: config, data, sidebar, trained model.
    """
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    sns.set_theme(style="whitegrid")

    df, n_dropped, source = load_data()
    settings = sidebar_controls(df, source)

    if not settings["features"]:
        st.error("Select at least one feature in the sidebar.")
        st.stop()

    res = train(tuple(settings["features"]), settings["alpha"],
                settings["iterations"], settings["test_size"],
                settings["seed"], df)
    return df, n_dropped, settings, res
