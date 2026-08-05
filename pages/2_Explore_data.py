# Distributions, relationships and correlations in the dataset
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from library import page_setup, LOG_FEATURES, PRETTY

df, n_dropped, settings, res = page_setup("Explore data", "🔍")

st.title("🔍 Explore the data")

c1, c2, c3 = st.columns(3)
c1.metric("Economies used", len(df))
c2.metric("Dropped (missing data)", n_dropped)
c3.metric("Features available", len(LOG_FEATURES))

st.warning(
    f"{n_dropped} economies were dropped for missing indicators. These are "
    "disproportionately low-income countries, so the sample is biased toward "
    "richer nations.", icon="⚠️")

st.subheader("Why we model log CO₂ rather than raw CO₂")
col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(df["co2_per_capita"], bins=40, color="#4C72B0")
    ax.set(xlabel="t CO2 / capita", title="Raw — heavily right-skewed")
    st.pyplot(fig, width="stretch"); plt.close(fig)
with col2:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(df["log_co2"], bins=40, color="#55A868")
    ax.set(xlabel="log t CO2 / capita", title="Logged — near symmetric")
    st.pyplot(fig, width="stretch"); plt.close(fig)

st.caption(
    f"Skewness: raw: {df['co2_per_capita'].skew():.2f}  |  "
    f"logged: {df['log_co2'].skew():.2f}. Values near 0 indicate symmetry.")

st.subheader("Each indicator vs the target")
feat = st.selectbox("Indicator", LOG_FEATURES,
                    format_func=lambda c: PRETTY.get(c, c))
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(df[feat], df["log_co2"], alpha=.55, s=26, color="#4C72B0")
ax.set(xlabel=PRETTY.get(feat, feat), ylabel="log(CO2 per capita)")
st.pyplot(fig, width="stretch"); plt.close(fig)
st.caption("The model is linear, so it can only capture linear relationships. "
           "This helps to visualise the relationship between features and target before any regression or modelling is done.")

st.subheader("Correlation matrix")
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(df[["log_co2"] + LOG_FEATURES].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", center=0, ax=ax)
st.pyplot(fig, width="stretch"); plt.close(fig)
st.caption("Several predictors correlate strongly with each other. GDP, "
           "electricity access and urbanisation all measure 'development'.")

with st.expander("View the cleaned dataset"):
    st.dataframe(df, width="stretch")
    st.download_button("Download CSV", df.to_csv(index=False),
                       "cleaned_data.csv", "text/csv")
