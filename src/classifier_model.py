"""Topic classifier (TF-IDF + Logistic Regression)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import joblib

SEED = 0
N_JOBS = 2  # parallel trainings during cross-validation; keep low so the laptop stays usable


def build_pipeline() -> Pipeline:
    """Baseline: TF-IDF on words and word pairs, then Logistic Regression."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=200_000)
    return Pipeline([("tfidf", tfidf), ("clf", LogisticRegression(max_iter=2000))])


def train(texts, labels):
    """Chooses alpha (regularisation strength) with 5-fold CV on TRAIN ONLY. The test split is never used here."""
    search = GridSearchCV(
        build_pipeline(),
        # param_grid={"clf__alpha": [1.0, 0.25, 0.0625]},  # = C of 1, 4, 16 in older scikit-learn
        param_grid={"clf__alpha": [0.25, 0.0625, 0.015]},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=N_JOBS,
    )
    search.fit(texts, labels)
    return search.best_estimator_, {"best_alpha": search.best_params_["clf__alpha"], "cv_macro_f1": search.best_score_}

#Evaluation function to assess the performance of the trained model
def bootstrap_ci(y_true, y_pred, metric, n: int = 1000, seed: int = SEED):
    """95% Confidence Interval: resample the test predictions with replacement n times, take the 2.5th/97.5th percentiles."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(metric(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return {"value": float(metric(y_true, y_pred)), "ci95": [float(lo), float(hi)]}


def evaluate(model, texts, labels, label_names):
    """Test split only: accuracy and macro-F1 with 95% CIs, per-class precision/recall/F1, confusion matrix."""
    pred = model.predict(texts)
    return {
        "n_test": len(labels),
        "accuracy": bootstrap_ci(labels, pred, accuracy_score),
        "macro_f1": bootstrap_ci(labels, pred, lambda t, p: f1_score(t, p, average="macro")),
        "per_class": classification_report(labels, pred, target_names=label_names, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, pred).tolist(),  # rows = true topic, columns = predicted, in label_names order
    }
    

#Save the trained model
MODEL_PATH = "models/classifier.joblib"


def classify(text: str) -> dict:
    """Agent tool: predicts the topic of a text, with the model's probability as confidence."""
    bundle = joblib.load(MODEL_PATH)
    probs = bundle["model"].predict_proba([text])[0]
    best = int(probs.argmax())
    return {"label": bundle["label_names"][best], "confidence": round(float(probs[best]), 3)}