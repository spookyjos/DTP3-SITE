# Interactive prediction: describe a country and get an emissions estimate
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from library import page_setup, predict_model_linreg, PRETTY

df, n_dropped, settings, res = page_setup("Try a prediction", "🎛️")
chosen = settings["features"]

st.title("🎛️ Try a prediction")
st.caption("Move the sliders to describe a hypothetical country and see how "
           "the model responds.")

inputs, cols = {}, st.columns(2)
for i, feat in enumerate(chosen):
    with cols[i % 2]:
        if feat == "log_gdp":
            gdp = st.slider("GDP per capita (US$)", 200, 120_000, 12_000,
                            step=100)
            inputs[feat] = float(np.log(gdp))
        else:
            lo, hi = float(df[feat].min()), float(df[feat].max())
            inputs[feat] = st.slider(PRETTY.get(feat, feat), lo, hi,
                                     float(df[feat].median()))

row = np.array([[inputs[f] for f in chosen]], dtype=float)
pred_log = float(predict_model_linreg(res["model"], row)[0, 0])
pred_t = float(np.exp(pred_log))

st.markdown("---")
c1, c2 = st.columns([1, 2])
c1.metric("Predicted CO2 per capita", f"{pred_t:.2f} t")
pct = float((df["co2_per_capita"] < pred_t).mean() * 100)
c2.metric("Percentile among countries in the dataset", f"{pct:.0f}th")

fig, ax = plt.subplots(figsize=(9, 2.6))
ax.hist(df["co2_per_capita"], bins=45, color="#c9d4e4")
ax.axvline(pred_t, color="#C44E52", lw=2.5,
           label=f"Prediction: {pred_t:.2f} t")
ax.set(xlabel="t CO2 / capita", yticks=[])
ax.legend()
st.pyplot(fig, width="stretch"); plt.close(fig)
