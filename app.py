"""
Supermarket Customer Segments (Project 6A) -- STREAMLIT version
----------------------------------------------------------------
Use this file on Streamlit Community Cloud (main file = app.py).
Gradio does NOT run on Streamlit Cloud, so this version uses Streamlit only.

Local run :  pip install -r requirements.txt
             streamlit run app.py

The model is trained when the app starts (takes about 1 second) and cached,
so no .pkl file is needed. All data is SIMULATED, for teaching only.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

SEED = 42
K_CHOSEN = 4
FEATURES = ["annual_spend", "visits_per_month", "avg_basket_value",
            "days_since_last_visit", "discount_share_pct"]

OFFERS = {
    "weekly family shopper": "Loyalty points on weekly groceries and a family-pack bundle discount.",
    "bargain hunter": "Coupons and early access to clearance and festival sales.",
    "occasional big spender": "Free home delivery and a bonus voucher on large baskets.",
    "lapsed customer": "'We miss you' flat 15% off on the next visit within 14 days.",
}


def make_data(n_per_group=100, seed=SEED):
    """Four hidden groups, each with different averages (mean, std)."""
    rng = np.random.default_rng(seed)
    groups = {
        "weekly family shopper":  [(90000, 15000), (12, 2),  (650, 150),  (5, 3),   (15, 8)],
        "bargain hunter":         [(50000, 10000), (6, 2),   (550, 120),  (12, 6),  (70, 10)],
        "occasional big spender": [(90000, 15000), (2, 1),   (3500, 600), (25, 10), (10, 6)],
        "lapsed customer":        [(12000, 5000),  (1, 0.8), (450, 150),  (90, 15), (30, 12)],
    }
    rows = []
    for name, params in groups.items():
        cols = [rng.normal(m, s, n_per_group) for (m, s) in params]
        df = pd.DataFrame(np.column_stack(cols), columns=FEATURES)
        df["hidden_group"] = name
        rows.append(df)
    data = pd.concat(rows, ignore_index=True)
    data["annual_spend"] = data["annual_spend"].clip(5000, 200000)
    data["visits_per_month"] = data["visits_per_month"].clip(0, 20).round()
    data["avg_basket_value"] = data["avg_basket_value"].clip(100, 5000)
    data["days_since_last_visit"] = data["days_since_last_visit"].clip(0, 120).round()
    data["discount_share_pct"] = data["discount_share_pct"].clip(0, 100)
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)


def name_clusters(centers):
    """Name each cluster from its average values (k = 4)."""
    names, left = {}, set(range(len(centers)))
    i = centers.loc[list(left), "days_since_last_visit"].idxmax()
    names[i] = "lapsed customer"; left.remove(i)
    i = centers.loc[list(left), "discount_share_pct"].idxmax()
    names[i] = "bargain hunter"; left.remove(i)
    i = centers.loc[list(left), "avg_basket_value"].idxmax()
    names[i] = "occasional big spender"; left.remove(i)
    names[left.pop()] = "weekly family shopper"
    return names


@st.cache_resource
def train():
    """Create data, scale, run k-means for k = 2..8, fit the chosen model."""
    data = make_data()
    scaler = StandardScaler()
    X = scaler.fit_transform(data[FEATURES])

    ks, inertias, sils, fitted = list(range(2, 9)), [], [], {}
    for k in ks:
        m = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(X)
        fitted[k] = m
        inertias.append(m.inertia_)
        sils.append(silhouette_score(X, m.labels_))

    km = fitted[K_CHOSEN]
    data["cluster"] = km.labels_
    centers = data.groupby("cluster")[FEATURES].mean().round(1)
    names = name_clusters(centers)
    data["segment"] = data["cluster"].map(names)
    centers["name"] = centers.index.map(names)

    pca = PCA(n_components=2, random_state=SEED)
    pts = pca.fit_transform(X)
    return {"data": data, "scaler": scaler, "km": km, "names": names,
            "ks": ks, "inertias": inertias, "sils": sils,
            "sil": float(sils[ks.index(K_CHOSEN)]), "centers": centers,
            "pca": pca, "pts": pts}


def main():
    # Safety guard: if main() is accidentally called twice in one run, do nothing the 2nd time.
    if globals().get("_ALREADY_RAN"):
        return
    globals()["_ALREADY_RAN"] = True

    st.set_page_config(page_title="Supermarket Customer Segments", page_icon="🛒")
    st.title("🛒 Supermarket Customer Segments")
    st.caption("Groups a customer by shopping behaviour and suggests an offer. "
               "Simulated data, for teaching only.")

    b = train()

    tab_app, tab_model = st.tabs(["Predict segment", "How the model works"])

    # ---------------------------- app tab -------------------------------
    with tab_app:
        c1, c2 = st.columns(2)
        spend = c1.number_input("Annual spend (Rs)", 5000, 200000, 60000, step=1000, key="spend")
        visits = c2.slider("Visits per month", 0, 20, 6, key="visits")
        basket = c1.number_input("Average basket value (Rs)", 100, 5000, 800, step=50, key="basket")
        days = c2.slider("Days since last visit", 0, 120, 10, key="days")
        disc = st.slider("Discount share of spend (%)", 0, 100, 30, key="disc")

        if st.button("Predict segment", type="primary", key="predict"):
            row = pd.DataFrame([[spend, visits, basket, days, disc]], columns=FEATURES)
            cluster = int(b["km"].predict(b["scaler"].transform(row))[0])
            seg = b["names"][cluster]
            st.success(f"Segment: **{seg}**")
            st.info(f"Suggested offer: {OFFERS[seg]}")
            st.caption(f"Model silhouette score on training data: {b['sil']:.2f}")

    # --------------------------- model tab ------------------------------
    with tab_model:
        st.subheader("Cluster averages (original units)")
        st.dataframe(b["centers"])

        st.subheader("Elbow curve and silhouette score")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(b["ks"], b["inertias"], "o-"); ax[0].set_title("Elbow curve (inertia)")
        ax[0].set_xlabel("k")
        ax[1].plot(b["ks"], b["sils"], "o-", color="green"); ax[1].set_title("Silhouette score")
        ax[1].set_xlabel("k")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        st.subheader("PCA view of the segments")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for c, name in sorted(b["names"].items()):
            m = (b["data"]["cluster"] == c).to_numpy()
            ax.scatter(b["pts"][m, 0], b["pts"][m, 1], s=16, label=name)
        ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2"); ax.legend()
        st.pyplot(fig); plt.close(fig)
        st.caption(f"Two PCA components explain {b['pca'].explained_variance_ratio_.sum():.0%} "
                   "of the variation.")

        st.subheader("Found segments vs hidden groups")
        st.dataframe(pd.crosstab(b["data"]["hidden_group"], b["data"]["segment"]))
        st.caption("There is no accuracy here because there is no target column. "
                   "We judge the model with inertia, silhouette score and by checking "
                   "that the groups make sense.")


main()


if __name__ == "__main__":
    main()
