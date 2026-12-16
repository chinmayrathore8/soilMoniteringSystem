"""
train.py - trains a model that says whether soil conditions are IDEAL for a crop.

Inputs : N, P, K, temperature, moisture, crop (categorical)
Output : soil_model.joblib  (pipeline + metadata used by app.py)

Dataset: Kaggle "Crop Recommendation Dataset" -> Crop_recommendation.csv
Note   : the CSV has a `humidity` column and no soil-moisture column, so
         `humidity` is used as the moisture proxy (renamed below).
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "data.csv"
MODEL_PATH = "soil_model.joblib"
SEED = 42
NUM = ["N", "P", "K", "temperature", "moisture"]
CAT = ["crop"]

# ---------------------------------------------------------------- 1. load
df = pd.read_csv(DATA_PATH).rename(columns={"humidity": "moisture", "label": "crop"})
df = df[NUM + CAT].dropna().reset_index(drop=True)
crops = sorted(df["crop"].unique())
print(f"Loaded {len(df)} rows, {len(crops)} crops")

# Every row in the original data is an IDEAL (positive) example for its crop.
# The dataset has no negatives, so we create them (see below).
lo = df.groupby("crop")[NUM].quantile(0.02)   # "valid" range per crop
hi = df.groupby("crop")[NUM].quantile(0.98)


def inside_range(values, crop):
    """True if every feature lies inside the crop's observed range."""
    return bool(((values[NUM] >= lo.loc[crop]) & (values[NUM] <= hi.loc[crop])).all())


# ------------------------------------------------- 2. build ideal / not ideal
rng = np.random.default_rng(SEED)
rows = []
for gid, r in df.iterrows():
    base = r[NUM].astype(float)
    # positive: the row with its own crop
    rows.append({**base.to_dict(), "crop": r["crop"], "ideal": 1, "group": gid})

    # negatives type 1: same soil, a different crop it does NOT suit
    others = [c for c in crops if c != r["crop"]]
    rng.shuffle(others)
    added = 0
    for c in others:
        if not inside_range(base, c):
            rows.append({**base.to_dict(), "crop": c, "ideal": 0, "group": gid})
            added += 1
        if added == 2:
            break

    # negative type 2: right crop, but 1-2 values pushed outside its range
    p = base.copy()
    for f in rng.choice(NUM, size=rng.integers(1, 3), replace=False):
        span = max(hi.loc[r["crop"], f] - lo.loc[r["crop"], f], 5.0)
        margin = rng.uniform(0.15, 0.8) * span
        if rng.random() < 0.5:
            p[f] = hi.loc[r["crop"], f] + margin
        else:
            p[f] = max(lo.loc[r["crop"], f] - margin, 0.0)
    if not inside_range(p, r["crop"]):
        rows.append({**p.to_dict(), "crop": r["crop"], "ideal": 0, "group": gid})

data = pd.DataFrame(rows)
print("Class balance (1 = ideal):")
print(data["ideal"].value_counts().to_string(), "\n")

X, y, groups = data[NUM + CAT], data["ideal"], data["group"]

# -------------------------------------------------------------- 3. split
# Split by original row so a soil sample never appears in both train and test.
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# -------------------------------------------------------------- 4. model
pipeline = Pipeline([
    ("prep", ColumnTransformer([
        ("crop", OneHotEncoder(handle_unknown="ignore"), CAT),
    ], remainder="passthrough")),
    ("clf", RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1)),
])
pipeline.fit(X_train, y_train)

# ------------------------------------------------------------ 5. testing
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")

print("=" * 55)
print("MODEL EVALUATION (held-out test set)")
print("=" * 55)
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-score  : {f1:.4f}\n")
print("Confusion matrix (rows = actual, cols = predicted):")
cm = confusion_matrix(y_test, y_pred)
print(pd.DataFrame(cm, index=["actual: not ideal", "actual: ideal"],
                   columns=["pred: not ideal", "pred: ideal"]).to_string(), "\n")
print("Classification report:")
print(classification_report(y_test, y_pred, target_names=["not ideal", "ideal"]))

cv = cross_val_score(pipeline, X, y, groups=groups, cv=GroupKFold(n_splits=5),
                     scoring="accuracy")
print(f"5-fold cross-validated accuracy: {cv.mean():.4f} (+/- {cv.std():.4f})\n")

# --------------------------------------------------------------- 6. save
# Refit on all data for the final model, and store metadata for the app.
pipeline.fit(X, y)
crop_ranges = {
    c: {f: [float(df[df.crop == c][f].quantile(0.05)),
            float(df[df.crop == c][f].quantile(0.95))] for f in NUM}
    for c in crops
}
joblib.dump({
    "model": pipeline,
    "crops": crops,
    "features": NUM + CAT,
    "feature_limits": {f: [float(df[f].min()), float(df[f].max())] for f in NUM},
    "crop_ranges": crop_ranges,
}, MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")
