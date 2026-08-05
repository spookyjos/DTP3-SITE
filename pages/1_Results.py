# model performance against the baseline and diagnostic plots
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from library import page_setup, PRETTY

df, n_dropped, settings, res = page_setup("Results", "📊")
chosen = settings["features"]

st.title("📊 Results")

s, b = res["scores"], res["baseline"]
improve = (1 - s["RMSE_log"] / b["RMSE_log"]) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("R² (log scale)", f"{s['R2_log']:.3f}")
c2.metric("RMSE (log)", f"{s['RMSE_log']:.3f}",
          delta=f"{-(b['RMSE_log'] - s['RMSE_log']):.3f} vs baseline",
          delta_color="inverse") # delta displays red if negative, green if positive
c3.metric("MAE (tonnes)", f"{s['MAE_tonnes']:.2f}")
c4.metric("Beats baseline by", f"{improve:.1f}%")

st.caption("RMSE is measured on log(CO2 per capita) so errors are proportional.")

st.subheader("Model vs baseline")
st.dataframe(pd.DataFrame([b, s]).set_index("model"), width="stretch")
st.caption("Trained model is compared to a baseline that predicts mean log(CO2 per capita) for all countries. The model beats the baseline on all metrics.")

st.subheader("Predicted vs actual")
y_te, p_te = res["y_test"], res["pred_test"]
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    lo = float(min(y_te.min(), p_te.min())) - .3
    hi = float(max(y_te.max(), p_te.max())) + .3
    ax.scatter(y_te, p_te, alpha=.7, s=30, color="#4C72B0")
    ax.plot([lo, hi], [lo, hi], "--", color="#C44E52")
    ax.set(xlabel="Actual log(CO2 pc)", ylabel="Predicted",
           xlim=(lo, hi), ylim=(lo, hi), title="Predicted vs actual")
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption("Dots on the dashed line are perfect predictions. Values above the "
               "line are overpredicted and those below are underpredicted.")

with col2:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(p_te, y_te - p_te, alpha=.7, s=30, color="#55A868")
    ax.axhline(0, ls="--", color="#C44E52")
    ax.set(xlabel="Predicted", ylabel="Residual", title="Residuals vs fitted")
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption("A formless cloud around zero is good. A funnel or curve "
               "means the linear model is missing structure.")

st.subheader("What drives emissions?")
coefs = pd.DataFrame({
    "feature": [PRETTY.get(c, c) for c in chosen],
    "beta": res["model"]["beta"].ravel()[1:],
}).sort_values("beta", key=abs, ascending=False)

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh(coefs.feature, coefs.beta,
        color=["#C44E52" if v < 0 else "#4C72B0" for v in coefs.beta])
ax.axvline(0, color="black", lw=.8)
ax.invert_yaxis()
ax.set(xlabel="Coefficient (log CO2 per 1 SD of feature)")
st.pyplot(fig, width="stretch")
plt.close(fig)
st.caption("Features are z-scored, so coefficients are directly comparable. "
           "Blue raises predicted emissions, red lowers them.")

st.subheader("Where does the model fail?")
errors = pd.DataFrame({
    "country": res["test_countries"],
    "actual_tonnes": np.exp(res["y_test"]).ravel(),
    "pred_tonnes": np.exp(res["pred_test"]).ravel(),
})
errors["abs_error_t"] = (errors.actual_tonnes - errors.pred_tonnes).abs()
errors["direction"] = np.where(errors.actual_tonnes > errors.pred_tonnes,
                               "underpredicted", "overpredicted")
st.dataframe(errors.sort_values("abs_error_t", ascending=False)
             .head(8).round(2), width="stretch", hide_index=True)
st.caption("The largest prediction errors are concentrated in countries " 
           "whose emissions are driven by resource extraction (oil, gas, mining) or an "
           "economic structure the model's five general development indicators cannot distinguish "
           "such as Qatar, Saudi Arabia, Russia, and Trinidad and Tobago, rather than in countries that are more developed.")
