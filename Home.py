# Landing page for the app
import streamlit as st

from library import load_data, LOG_FEATURES, PRETTY

st.set_page_config(page_title="Home", page_icon="🌍", layout="wide")

st.title("🌍 Predicting CO₂ emissions per capita")
st.markdown(
    "#### *How might we predict a nation's CO₂ emissions per capita "
    "based on its stage of development?*")

st.markdown("---")

# loading data to display summary statistics of the dataset used for train / test
df, n_dropped, source = load_data()

# display summary statistics
c1, c2, c3 = st.columns(3)
c1.metric("Economies in dataset", len(df))
c2.metric("Features", len(LOG_FEATURES))
c3.metric("Dropped (missing data)", n_dropped)

st.markdown(
    """
This app trains a linear regression with
NumPy and gradient descent on World Bank development
indicators for 2019.

Use the sidebar to navigate:

| Page | What it shows |
|---|---|
| 📊 **Results** | Model performance against the baseline, plus diagnostics |
| 🔍 **Explore data** | Distributions, relationships and correlations |
| 📉 **Training** | Gradient descent convergence and learned coefficients |
| 🎛️ **Try a prediction** | Describe a country, get an emissions estimate |
| 🧪 **Experiments** | Feature selection and learning-rate sweeps |

Model settings appear in the sidebar on every page — changing them there
updates every page at once.
""")

with st.expander("Features used"):
    for f in LOG_FEATURES:
        st.markdown(f"- `{f}` — {PRETTY.get(f, f)}")
    st.markdown("**Target:** `log_co2` — CO₂ per capita (log tonnes)")

st.caption(f"Data source: {source} · World Bank Development Indicators, 2019")
