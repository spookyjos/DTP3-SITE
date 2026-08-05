"""Feature-selection and learning-rate experiments."""
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from library import (page_setup, get_features_targets, split_data,
                     build_model_linreg, cross_val_rmse, LOG_FEATURES, TARGET)

df, n_dropped, settings, res = page_setup("Experiments", "🧪")
chosen = settings["features"]
alpha = settings["alpha"]
iterations = settings["iterations"]
test_size = settings["test_size"]
seed = settings["seed"]

st.title("🧪 Experiments")

st.subheader("Which features earn their place?")
st.caption("5-fold cross-validation on the training set with different number of features. Lower RMSE is better.")

if st.button("Run feature-subset experiment"):
    subsets = {
        "Log GDP only": ["log_gdp"],
        "+ renewable": ["log_gdp", "renewable_pct"],
        "+ urban": ["log_gdp", "renewable_pct", "urban_pct"],
        "+ electricity": ["log_gdp", "renewable_pct", "urban_pct",
                          "electricity_access_pct"],
        "+ industry (all five)": LOG_FEATURES,
    }
    rows = []
    bar = st.progress(0.0)
    for i, (name, feats) in enumerate(subsets.items()):
        f, t = get_features_targets(df, feats, [TARGET])
        X_tr, _, y_tr, _ = split_data(f.to_numpy(), t.to_numpy(),
                                      random_state=seed, test_size=test_size)
        m, s = cross_val_rmse(X_tr, y_tr, alpha=alpha, iterations=iterations)
        rows.append({"features": name, "n": len(feats),
                     "CV RMSE (log)": round(m, 4), "SD": round(s, 4)})
        bar.progress((i + 1) / len(subsets))
    bar.empty()

    out = pd.DataFrame(rows)
    st.dataframe(out, width="stretch", hide_index=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(out["n"], out["CV RMSE (log)"], yerr=out["SD"],
                marker="o", capsize=4, color="#4C72B0")
    ax.set(xlabel="Number of features", ylabel="CV RMSE (log target)",
           xticks=out["n"])
    st.pyplot(fig, width="stretch"); plt.close(fig)

    st.caption("Model had the lowest CV RMSE with all five features. So the effect of adding all features in is positive as RMSE is lower.")

    spread = out["CV RMSE (log)"].max() - out["CV RMSE (log)"].min()
    mean_sd = out["SD"].mean()
    st.caption(f"Spread between best and worst: {spread:.4f}  ·  "
               f"average fold-to-fold SD: {mean_sd:.4f}")

st.markdown("---")
st.subheader("Does the learning rate matter?")
st.caption("Each α is trained for 2000 iterations and its cost curve plotted. "
           "The best α is chosen by cross-validated RMSE. Lower RMSE is better.")

if st.button("Run learning-rate sweep"):
    rows = []
    grid = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
    bar = st.progress(0.0)
    fig, ax = plt.subplots(figsize=(8, 4))

    f, t = get_features_targets(df, chosen, [TARGET])
    X_tr, _, y_tr, _ = split_data(f.to_numpy(), t.to_numpy(),
                                  random_state=seed, test_size=test_size)

    for i, a in enumerate(grid):
        m, J = build_model_linreg(X_tr, y_tr, alpha=a, iterations=2000)
        ax.plot(J, label=f"α={a}")
        cv_m, cv_s = cross_val_rmse(X_tr, y_tr, alpha=a, iterations=2000)
        rows.append({"α": a, "final cost": round(float(J[-1, 0]), 5),
                     "CV RMSE (log)": round(cv_m, 4), "SD": round(cv_s, 4)})
        bar.progress((i + 1) / len(grid))
    bar.empty()

    ax.set(xlabel="Iteration", ylabel="Cost J", xlim=(0, 400))
    ax.legend()
    st.pyplot(fig, width="stretch"); plt.close(fig)

    alpha_results = pd.DataFrame(rows)
    st.dataframe(alpha_results, width="stretch", hide_index=True)

    best_alpha = alpha_results.loc[alpha_results["CV RMSE (log)"].idxmin(), "α"]
    st.success(f"Best learning rate by cross-validated RMSE: α = {best_alpha}",
              icon="✅")
