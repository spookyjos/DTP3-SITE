# Gradient descent convergence and the learned coefficients
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from library import page_setup, PRETTY

df, n_dropped, settings, res = page_setup("Training", "📉")
chosen = settings["features"]

st.title("📉 Training")

st.subheader("Gradient descent convergence")
J = res["J"]
col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.plot(J, color="#4C72B0")
    ax.set(xlabel="Iteration", ylabel="Cost J", title="Full run")
    st.pyplot(fig, width="stretch"); plt.close(fig)
with col2:
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.plot(J[:200], color="#C44E52")
    ax.set(xlabel="Iteration", ylabel="Cost J", title="First 200 iterations")
    st.pyplot(fig, width="stretch"); plt.close(fig)

delta = abs(float(J[-1, 0] - J[-101, 0])) if len(J) > 101 else float("nan")
c1, c2, c3 = st.columns(3)
c1.metric("Initial cost", f"{J[0, 0]:.4f}")
c2.metric("Final cost", f"{J[-1, 0]:.4f}")

st.caption(
    "The curve falls steeply then flattens because beta starts at all zeros "
    "(worst possible predictions). Large errors produce large corrections "
    "early, as predictions approach the true values, gradients shrink and "
    "corrections become progressively smaller.")

st.subheader("Learned coefficients")
st.dataframe(pd.DataFrame({
    "term": ["intercept"] + [PRETTY.get(c, c) for c in chosen],
    "beta": res["model"]["beta"].ravel().round(4),
}), width="stretch", hide_index=True)

st.subheader("Train/test split")
c1, c2 = st.columns(2)
c1.metric("Training economies", res["X_train"].shape[0])
c2.metric("Test economies", res["X_test"].shape[0])
st.caption(f"Split at test_size={settings['test_size']}, "
           f"random seed {settings['seed']}.")
