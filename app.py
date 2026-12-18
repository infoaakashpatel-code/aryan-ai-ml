"""
Household Waste Sorter (Project 7B, Computer Vision)
----------------------------------------------------
One file does everything:
  1. Reads your photos from  data/wet , data/dry , data/recyclable
  2. Turns each photo into 1,280 numbers with MobileNetV2 (pretrained)
  3. Trains a baseline and a Logistic Regression model
  4. Prints accuracy, confusion matrix, recall, worst 3 photos
  5. Saves the model and launches a Gradio web app

Folder layout (put this file next to the "data" folder):
    waste_sorter.py
    data/
        wet/         (about 40+ photos)
        dry/         (about 40+ photos)
        recyclable/  (about 40+ photos)

Run locally :  python waste_sorter.py
Run in Colab:  upload the zip, unzip it so a "data" folder exists, then
               !pip install -q -r requirements.txt   and   %run waste_sorter.py
Retrain      :  delete waste_model.pkl and run again (or use --retrain)
"""

import os
import sys
import argparse
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")  # save plots as files; works without a screen
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

np.random.seed(42)

# ----------------------------- settings ---------------------------------
DATA_DIR = "data"
CLASSES = ["wet", "dry", "recyclable"]
MODEL_FILE = "waste_model.pkl"
IMG_SIZE = (224, 224)
CONFIDENCE_LIMIT = 0.6   # below this, the app says "Not sure"
VALID_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ------------------------ feature extractor -----------------------------
_extractor = None


def get_extractor():
    """MobileNetV2 without its last layer: photo -> 1,280 numbers."""
    global _extractor
    if _extractor is None:
        from tensorflow.keras.applications import MobileNetV2
        _extractor = MobileNetV2(weights="imagenet", include_top=False,
                                 pooling="avg", input_shape=(224, 224, 3))
    return _extractor


def features_from_pil(img):
    """Convert one PIL image into a (1, 1280) feature array."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype="float32"), axis=0)
    arr = preprocess_input(arr)
    return get_extractor().predict(arr, verbose=0)


# ----------------------------- training ---------------------------------
def load_dataset():
    X, y, paths = [], [], []
    for label, cname in enumerate(CLASSES):
        folder = os.path.join(DATA_DIR, cname)
        if not os.path.isdir(folder):
            sys.exit(f"Folder not found: {folder}\n"
                     f"Create data/wet, data/dry and data/recyclable with your photos.")
        files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(VALID_EXT)]
        print(f"{cname:11s}: {len(files)} photos")
        for f in files:
            p = os.path.join(folder, f)
            try:
                X.append(features_from_pil(Image.open(p))[0])
                y.append(label)
                paths.append(p)
            except Exception as e:  # skip broken files
                print("  skipped", p, "->", e)
    if len(X) < 30:
        sys.exit("Too few photos. Collect at least 40 per class.")
    return np.array(X), np.array(y), paths


def train_and_evaluate():
    print("\n=== Step 1: extracting features (first run downloads MobileNetV2) ===")
    X, y, paths = load_dataset()
    print("Feature table shape:", X.shape)

    print("\n=== Step 2: split 80% train / 20% test ===")
    X_tr, X_te, y_tr, y_te, p_tr, p_te = train_test_split(
        X, y, paths, test_size=0.2, random_state=42, stratify=y)
    print("Train:", len(y_tr), " Test:", len(y_te))

    print("\n=== Step 3: baseline (always predicts the most common class) ===")
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    print("Baseline accuracy: %.3f" % accuracy_score(y_te, base.predict(X_te)))

    print("\n=== Step 4: main model (Logistic Regression on MobileNetV2 features) ===")
    clf = LogisticRegression(max_iter=3000).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    print("Model accuracy: %.3f" % accuracy_score(y_te, pred))
    print("\nPer-class precision / recall / F1 (recall is what matters per bin):")
    print(classification_report(y_te, pred, target_names=CLASSES, zero_division=0))

    cm = confusion_matrix(y_te, pred, labels=range(len(CLASSES)))
    print("Confusion matrix (rows = true, columns = predicted):\n", cm)
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues")
    plt.title("Waste sorter: confusion matrix")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved confusion_matrix.png")

    print("\n=== Step 5: repeat the split 3 times (small test set, so say 'about') ===")
    scores = []
    for seed in (1, 2, 3):
        a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        m = LogisticRegression(max_iter=3000).fit(a, c)
        s = accuracy_score(d, m.predict(b))
        scores.append(s)
        print(f"  seed {seed}: accuracy {s:.3f}")
    print("  average: %.3f" % np.mean(scores))

    print("\n=== Step 6: the 3 photos the model got most wrong ===")
    probs = clf.predict_proba(X_te)
    true_conf = probs[np.arange(len(y_te)), y_te]
    worst = np.argsort(true_conf)[:3]
    fig, axes = plt.subplots(1, len(worst), figsize=(4 * len(worst), 4))
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, worst):
        print(f"  {p_te[i]} | true: {CLASSES[y_te[i]]} | predicted: {CLASSES[pred[i]]} "
              f"| confidence in true class: {true_conf[i]:.2f}")
        ax.imshow(Image.open(p_te[i]).convert("RGB"))
        ax.set_title(f"true: {CLASSES[y_te[i]]}\npred: {CLASSES[pred[i]]}")
        ax.axis("off")
    plt.savefig("worst_3.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved worst_3.png  -> write a one-line guess for why each failed in your report.")

    joblib.dump(clf, MODEL_FILE)
    print(f"\nModel saved as {MODEL_FILE}")
    return clf


# ------------------------------- app ------------------------------------
def build_app(clf):
    import gradio as gr

    def predict_bin(img):
        if img is None:
            return "Please upload a photo."
        probs = clf.predict_proba(features_from_pil(img))[0]
        best = int(np.argmax(probs))
        if probs[best] < CONFIDENCE_LIMIT:
            return "Not sure, please check the ward guide"
        detail = ", ".join(f"{c}: {p:.2f}" for c, p in zip(CLASSES, probs))
        return f"{CLASSES[best].upper()} bin (probability {probs[best]:.2f})\n[{detail}]"

    return gr.Interface(
        fn=predict_bin,
        inputs=gr.Image(type="pil", label="Upload a photo of the household item"),
        outputs=gr.Textbox(label="Suggested bin"),
        title="Household Waste Sorter",
        description="Suggests wet, dry or recyclable. Trained on a small team-made photo set, "
                    "so it can be wrong. Check the ward guide when unsure.",
    )


# ------------------------------- main -----------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="train again even if a saved model exists")
    args, _ = parser.parse_known_args()  # parse_known_args keeps Colab/Jupyter happy

    if os.path.exists(MODEL_FILE) and not args.retrain:
        print("Loading saved model:", MODEL_FILE)
        model = joblib.load(MODEL_FILE)
    else:
        model = train_and_evaluate()

    # share=True gives a temporary public link (useful in Colab).
    # Record a screen demo as backup because the link expires.
    build_app(model).launch(share=True)
