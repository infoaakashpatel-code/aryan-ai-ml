"""
Supermarket Customer Segments (Project 6A, Unsupervised Learning)  -- FAST VERSION
-----------------------------------------------------------------------------------
One file does everything:
  1. Creates simulated customer data (400 rows, 4 hidden groups, seed 42)
  2. Explores the data (describe + 2 charts)
  3. Scales the inputs and runs k-means for k = 2..8
  4. Plots elbow (inertia) + silhouette score, picks k
  5. Names each cluster from its column averages
  6. Draws a 2-D PCA plot coloured by cluster
  7. Compares clusters with the hidden groups (cross-table)
  8. Checks stability with different random seeds (stretch)
  9. Saves the model and launches a Gradio app

How to run
  Install : pip install -r requirements.txt
  Train + app      : python customer_segments.py
  App only (fast)  : python customer_segments.py        (2nd time: loads saved model)
  Force retrain    : python customer_segments.py --retrain
  Train, no app    : python customer_segments.py --no-app
  Colab            : !pip install -q -r requirements.txt  then  !python customer_segments.py

Why this version is faster
  * Limits CPU threads BEFORE importing numpy/sklearn (stops very slow k-means
    on many Windows/Colab machines caused by thread over-subscription).
  * Uses n_init=3 instead of 10 (plenty for 400 rows).
  * Imports Gradio only when the app is needed.
  * Skips training completely on later runs if the saved model already exists.
  * Prints how long each step takes, so you can see where time goes.

Note: all numbers are SIMULATED teaching choices, not findings about a real shop.
"""

import os
import sys
import time

# Must be set before numpy / scikit-learn are imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # plots are saved as PNG files, no window needed
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

SEED = 42
np.random.seed(SEED)

FEATURES = ["annual_spend", "visits_per_month", "avg_basket_value",
            "days_since_last_visit", "discount_share_pct"]

# Choose k yourself after looking at the elbow/silhouette plots.
# The data has 4 hidden groups, so 4 is the expected answer.
K_CHOSEN = 4
N_INIT = 3          # number of k-means restarts (3 is enough for 400 rows)
MODEL_FILE = "segment_model.pkl"

OFFERS = {
    "weekly family shopper": "Offer: loyalty points on weekly groceries and a family-pack bundle discount.",
    "bargain hunter": "Offer: coupons and early access to clearance and festival sales.",
    "occasional big spender": "Offer: free home delivery and a bonus voucher on large baskets.",
    "lapsed customer": "Offer: 'We miss you' flat 15% off on the next visit within 14 days.",
}


class Timer:
    """Tiny helper that prints how long each step takes."""
    def __init__(self):
        self.t = time.time()

    def lap(self, label):
        now = time.time()
        print(f"   [{now - self.t:5.1f}s] {label}")
        self.t = now


# ------------------------- 1. create the data ---------------------------
def make_data(n_per_group=100, seed=SEED):
    """Four hidden groups, each with different averages (mean, std)."""
    rng = np.random.default_rng(seed)
    groups = {
        # name: (spend, visits, basket, days_since, discount_share)
        "weekly family shopper":  [(90000, 15000), (12, 2),   (650, 150),  (5, 3),   (15, 8)],
        "bargain hunter":         [(50000, 10000), (6, 2),    (550, 120),  (12, 6),  (70, 10)],
        "occasional big spender": [(90000, 15000), (2, 1),    (3500, 600), (25, 10), (10, 6)],
        "lapsed customer":        [(12000, 5000),  (1, 0.8),  (450, 150),  (90, 15), (30, 12)],
    }
    rows = []
    for name, params in groups.items():
        cols = [rng.normal(m, s, n_per_group) for (m, s) in params]
        df = pd.DataFrame(np.column_stack(cols), columns=FEATURES)
        df["hidden_group"] = name
        rows.append(df)
    data = pd.concat(rows, ignore_index=True)

    # keep values inside the ranges given in the project statement
    data["annual_spend"] = data["annual_spend"].clip(5000, 200000)
    data["visits_per_month"] = data["visits_per_month"].clip(0, 20).round()
    data["avg_basket_value"] = data["avg_basket_value"].clip(100, 5000)
    data["days_since_last_visit"] = data["days_since_last_visit"].clip(0, 120).round()
    data["discount_share_pct"] = data["discount_share_pct"].clip(0, 100)
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle


# ------------------------- 5. name the clusters -------------------------
def name_clusters(centers_df):
    """Name each cluster from its average values (works when k = 4)."""
    k = len(centers_df)
    if k != 4:
        return {i: f"Segment {i}" for i in range(k)}
    names, left = {}, set(range(k))
    i = centers_df.loc[list(left), "days_since_last_visit"].idxmax()
    names[i] = "lapsed customer"; left.remove(i)
    i = centers_df.loc[list(left), "discount_share_pct"].idxmax()
    names[i] = "bargain hunter"; left.remove(i)
    i = centers_df.loc[list(left), "avg_basket_value"].idxmax()
    names[i] = "occasional big spender"; left.remove(i)
    names[left.pop()] = "weekly family shopper"
    return names


# ------------------------- training pipeline ----------------------------
def train():
    tm = Timer()
    data = make_data()
    X = data[FEATURES]
    tm.lap("data created")

    # ----------------------------- 2. explore ---------------------------
    print("\n=== Data preview ===")
    print(data.head())
    print("\n=== Summary ===")
    print(data[FEATURES].describe().round(1))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(data["annual_spend"], bins=30, color="steelblue")
    ax[0].set_title("Distribution of annual spend"); ax[0].set_xlabel("Rs per year")
    data.groupby("hidden_group")["discount_share_pct"].mean().plot.bar(ax=ax[1], color="orange")
    ax[1].set_title("Average discount share by (hidden) group"); ax[1].set_ylabel("%")
    plt.tight_layout(); plt.savefig("explore.png", dpi=100); plt.close()
    tm.lap("explore.png saved")

    # ----------------------------- 3. scale -----------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)  # k-means uses distance, so scale first

    # ----------------------- k-means for k = 2..8 -----------------------
    ks = list(range(2, 9))
    inertias, sils, fitted = [], [], {}
    for k in ks:
        km_k = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X_scaled)
        fitted[k] = km_k                       # keep it, so we never fit the same k twice
        inertias.append(km_k.inertia_)
        sils.append(silhouette_score(X_scaled, km_k.labels_))
    tm.lap("k-means for k = 2..8 done")

    print("\n=== k   inertia   silhouette ===")
    for k, i, s in zip(ks, inertias, sils):
        print(f"{k}   {i:9.1f}   {s:.3f}")

    # ----------------------------- 4. plots -----------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ks, inertias, "o-"); ax[0].set_title("Elbow curve (inertia)")
    ax[0].set_xlabel("k"); ax[0].set_ylabel("inertia")
    ax[1].plot(ks, sils, "o-", color="green"); ax[1].set_title("Silhouette score")
    ax[1].set_xlabel("k"); ax[1].set_ylabel("score")
    plt.tight_layout(); plt.savefig("elbow_silhouette.png", dpi=100); plt.close()
    print("Saved elbow_silhouette.png")
    print(f"Best silhouette at k = {ks[int(np.argmax(sils))]}; you chose k = {K_CHOSEN}")

    # ------------------------- chosen model -----------------------------
    km = fitted[K_CHOSEN]                      # already trained above
    sil = float(sils[ks.index(K_CHOSEN)])
    data["cluster"] = km.labels_
    print(f"\nChosen k = {K_CHOSEN} | inertia = {km.inertia_:.1f} | silhouette = {sil:.3f}")

    # ------------------- 5. cluster averages and names ------------------
    centers = data.groupby("cluster")[FEATURES].mean().round(1)
    names = name_clusters(centers)
    centers["name"] = centers.index.map(names)
    print("\n=== Cluster averages (original units) ===")
    print(centers)
    data["segment"] = data["cluster"].map(names)

    # ----------------------------- 6. PCA plot --------------------------
    pca = PCA(n_components=2, random_state=SEED)
    pts = pca.fit_transform(X_scaled)
    plt.figure(figsize=(7, 5))
    for c in sorted(names):
        m = (data["cluster"] == c).to_numpy()
        plt.scatter(pts[m, 0], pts[m, 1], s=18, label=names[c])
    plt.xlabel("PCA 1"); plt.ylabel("PCA 2"); plt.legend()
    plt.title("Customer segments (PCA view)")
    plt.savefig("pca_clusters.png", dpi=100, bbox_inches="tight"); plt.close()
    print("Saved pca_clusters.png  (variance explained by 2 PCs: "
          f"{pca.explained_variance_ratio_.sum():.0%})")
    tm.lap("plots saved")

    # ------------------- 7. compare with hidden groups ------------------
    print("\n=== Cross-table: hidden group (rows) vs found segment (columns) ===")
    print(pd.crosstab(data["hidden_group"], data["segment"]))
    print("\nWhy no accuracy? There is no target column. The model found groups itself,")
    print("so we judge it with inertia, silhouette score and by checking the groups make sense.")

    # ------------------- 8. stability (stretch) -------------------------
    print("\n=== Stability with different random seeds (1.0 = identical groups) ===")
    for s in (1, 2, 3):
        other = KMeans(n_clusters=K_CHOSEN, n_init=N_INIT, random_state=s).fit(X_scaled)
        print(f"seed {s}: agreement with main model = "
              f"{adjusted_rand_score(km.labels_, other.labels_):.3f}")

    # ----------------------------- 9. save ------------------------------
    bundle = {"scaler": scaler, "kmeans": km, "names": names, "silhouette": sil}
    joblib.dump(bundle, MODEL_FILE)
    tm.lap(f"model saved as {MODEL_FILE}")
    return bundle


# ------------------------------- app ------------------------------------
def build_app(bundle):
    import gradio as gr   # imported here so training never waits for Gradio

    scaler, km = bundle["scaler"], bundle["kmeans"]
    names, sil = bundle["names"], bundle["silhouette"]

    def predict(annual_spend, visits, basket, days_since, discount_share):
        row = pd.DataFrame([[annual_spend, visits, basket, days_since, discount_share]],
                           columns=FEATURES)
        cluster = int(km.predict(scaler.transform(row))[0])
        seg = names[cluster]
        offer = OFFERS.get(seg, "Offer: write a suitable offer for this segment.")
        return (f"Segment: {seg}\n{offer}\n\n"
                f"(Model silhouette score on training data: {sil:.2f}. "
                f"Simulated data, for teaching only.)")

    return gr.Interface(
        fn=predict,
        inputs=[gr.Number(label="Annual spend (Rs)", value=60000),
                gr.Slider(0, 20, step=1, value=6, label="Visits per month"),
                gr.Number(label="Average basket value (Rs)", value=800),
                gr.Slider(0, 120, step=1, value=10, label="Days since last visit"),
                gr.Slider(0, 100, step=1, value=30, label="Discount share of spend (%)")],
        outputs=gr.Textbox(label="Segment and suggested offer"),
        title="Supermarket Customer Segments",
        description="Groups a customer by shopping behaviour and suggests an offer.",
        flagging_mode="never",
    )


def main():
    retrain = "--retrain" in sys.argv
    no_app = "--no-app" in sys.argv

    if os.path.exists(MODEL_FILE) and not retrain:
        print(f"Found {MODEL_FILE}: skipping training (use --retrain to train again).")
        bundle = joblib.load(MODEL_FILE)
    else:
        bundle = train()

    if no_app:
        print("\nDone (--no-app given, app not launched).")
        return

    print("\nLaunching the app ...")
    app = build_app(bundle)
    # share=True gives a temporary public link (needed in Colab). Locally you can use
    # share=False. If the link cannot be created, the local address still works.
    app.launch(share=True)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
