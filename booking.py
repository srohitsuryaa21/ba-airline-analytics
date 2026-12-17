"""Cross-validated booking propensity and grouped permutation importance."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

FIELDS = """num_passengers sales_channel trip_type purchase_lead length_of_stay
flight_hour flight_day route booking_origin wants_extra_baggage wants_preferred_seat
wants_in_flight_meals flight_duration""".split()
TARGET = "booking_complete"
CATEGORIES = ["sales_channel", "trip_type", "flight_day", "route",
              "booking_origin", "airport_a", "airport_b"]


def prepare(raw):
    data = raw[FIELDS + [TARGET]].drop_duplicates().reset_index(drop=True)
    if data.isna().any().any() or set(data[TARGET]) != {0, 1}:
        raise ValueError("Expected complete records and a binary target with both classes")
    x = data[FIELDS].copy()
    groups = pd.util.hash_pandas_object(x, index=False)
    if not x.route.str.fullmatch("[A-Z]{6}").all():
        raise ValueError("Expected a pair of three-letter airport codes")
    x["airport_a"], x["airport_b"] = x.route.str[:3], x.route.str[3:]
    return x, data[TARGET], groups


def evaluate(raw, iterations=280, repeats=4):
    x, y, groups = prepare(raw)
    top = np.zeros(len(y), dtype=bool)
    metrics, drops = [], []
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for fold, (train, valid) in enumerate(cv.split(x, y, groups)):
        model = CatBoostClassifier(iterations=iterations, depth=6, learning_rate=.09,
                                   random_seed=42 + fold, verbose=False,
                                   allow_writing_files=False, thread_count=5)
        model.fit(x.iloc[train], y.iloc[train], cat_features=CATEGORIES)
        test, actual = x.iloc[valid], y.iloc[valid]
        pred = model.predict_proba(test, thread_count=5)[:, 1]
        top[valid[np.argsort(-pred)[:round(len(valid) * .10)]]] = True
        auc = roc_auc_score(actual, pred)
        metrics.append([auc, average_precision_score(actual, pred),
                        brier_score_loss(actual, pred)])
        rng = np.random.default_rng(400 + fold)
        losses = {}
        for name in FIELDS:
            # One permutation preserves the route and both airport codes as a unit.
            cols = ["route", "airport_a", "airport_b"] if name == "route" else [name]
            changes = []
            for _ in range(repeats):
                shuffled = test.copy()
                shuffled[cols] = test[cols].iloc[rng.permutation(len(test))].to_numpy()
                scores = model.predict_proba(shuffled, thread_count=5)[:, 1]
                changes.append(auc - roc_auc_score(actual, scores))
            losses[name] = float(np.mean(changes))
        drops.append(losses)
    results = pd.DataFrame(metrics, columns=["roc_auc", "average_precision", "brier"])
    importance = pd.DataFrame(drops).mean().sort_values(ascending=False)
    return dict(records=len(y), duplicates_removed=len(raw)-len(y), positives=int(y.sum()),
                prevalence=y.mean(), top_count=int(top.sum()), top_booked=int(y[top].sum()),
                precision_at_10=y[top].mean(), lift=y[top].mean()/y.mean(),
                recall_at_10=y[top].sum()/y.sum(), mean=results.mean().to_dict(),
                folds=results.to_dict("records"), importance=importance.to_dict())
