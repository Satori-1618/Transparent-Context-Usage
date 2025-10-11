import json
import pandas as pd
import numpy as np
import random
import math
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import argparse
from tqdm import tqdm

NUM_RUNS = 10  # number of random runs to average over the prequential coding results


def run_once(df: pd.DataFrame, random_state: int, num_features: int, clf: SGDClassifier | MLPClassifier, rq: str) -> dict:
    """Run prequential coding once on the given dataframe. Optionally provide a classifier to use instead of SGDClassifier."""
    df = df.sample(frac=1, random_state=random_state, ignore_index=True)  # shuffle the data
    label_col = "label"
    if rq == "rq2":
        feat_cols = [
            c
            for c in [f"c1_score_{i}" for i in range(1, num_features + 1)]
            + [f"c2_score_{i}" for i in range(1, num_features + 1)]
            if c in df.columns
        ]
    else:
        feat_cols = [c for c in [f"score_{i}" for i in range(1, num_features + 1)] if c in df.columns]  # score_1..score_10
    # print(f"Using features: {feat_cols} for rq={rq}") : used for debugging, but if used here, will interfere with output parsing
    if not feat_cols:
        if rq == "rq2":
            raise ValueError("No c1_score_1..c1_score_10 or c2_score_1..c2_score_10 columns found.")
        else:
            raise ValueError("No score_1..score_10 columns found.")
    uniq = sorted(pd.unique(df[label_col].dropna()))
    if len(uniq) != 2:
        raise ValueError(f"Label column must be binary; found {uniq}")
    mapping = {uniq[0]: 0, uniq[1]: 1}
    y = df[label_col].map(mapping).to_numpy()
    X = df[feat_cols].to_numpy()

    # the warmup model is a base model we will start off, but needs to have access to both 0 and 1 labels.
    n = len(y)
    warmup = max(100, int(0.1 * n))
    warmup = min(warmup, n - 2)
    present = set(y[:warmup].tolist())
    if present != {0, 1}:
        for i in range(warmup, n):
            present.add(int(y[i]))
            if present == {0, 1}:
                warmup = i + 1
                break
    if warmup >= n:
        raise ValueError("Not enough data after warm-up.")

    scaler = StandardScaler()
    scaler.partial_fit(X[:warmup])
    Xw = scaler.transform(X[:warmup])

    clf.partial_fit(Xw, y[:warmup], classes=np.array([0, 1]))

    bits_total = 0.0
    correct = 0
    coded = 0
    bufX, bufy = [], []
    for i in range(warmup, n):
        xi_raw = X[i : i + 1]
        xi = scaler.transform(xi_raw)
        p = float(max(1e-12, clf.predict_proba(xi)[0, int(y[i])]))
        bits_total += -math.log(p, 2)
        coded += 1
        pred = int(np.argmax(clf.predict_proba(xi)[0]))
        correct += int(pred == int(y[i]))
        bufX.append(xi_raw[0])
        bufy.append(int(y[i]))
        if len(bufX) >= 128:  # we are using a batch size of x for prequential coding
            arr = np.vstack(bufX)
            scaler.partial_fit(arr)
            clf.partial_fit(scaler.transform(arr), np.array(bufy))
            bufX, bufy = [], []
    if bufX:
        arr = np.vstack(bufX)
        scaler.partial_fit(arr)
        clf.partial_fit(scaler.transform(arr), np.array(bufy))

    return {
        "features_used": json.dumps(feat_cols),
        "coded_examples": coded,
        "total_bits": bits_total,
        "avg_bits_per_example": bits_total / coded if coded else float("nan"),
        "accuracy": correct / coded if coded else float("nan"),
        "warmup_used": warmup,
    }


argparser = argparse.ArgumentParser()
argparser.add_argument(
    "--input_path", type=str, required=True, help="input CSV file, must have label and score_0..score_10 columns"
)
argparser.add_argument("--num_features", type=int, default=10, help="number of score features to expect")
argparser.add_argument("--num_runs", type=int, default=NUM_RUNS, help="number of random runs to average over")
argparser.add_argument("--classifier", type=str, default="Logistic", choices=["Logistic", "MLP"], help="classifier to use")
argparser.add_argument(
    "--rq", type=str, default="rq1", choices=["rq1", "rq2"], help="which research question (affects feature names)"
)
parsed_args = argparser.parse_args()


df = pd.read_csv(parsed_args.input_path)
if df.isnull().values.any():
    print("Input CSV contains NaN values. Please clean your data.")
    raise ValueError("Input CSV contains NaN values. Please clean your data.")
assert "label" in df.columns, "input CSV must have a 'label' column"
random_states = [random.randint(0, 2**31 - 1) for _ in range(parsed_args.num_runs)]
if parsed_args.classifier == "MLP":
    base_clf = MLPClassifier(hidden_layer_sizes=(100,), activation="relu", solver="adam", alpha=0.0001)
else:
    base_clf = SGDClassifier(
        loss="log_loss", penalty="l2", alpha=1e-4, learning_rate="optimal", max_iter=1, warm_start=True, random_state=0
    )  # this is effectively an online logistic regression
results = [
    run_once(df, int(rs), parsed_args.num_features, clf=base_clf, rq=parsed_args.rq) for rs in tqdm(random_states, desc="Runs")
]


avg_bits = float(np.mean([r["avg_bits_per_example"] for r in results if not math.isnan(r["avg_bits_per_example"])]))
std_bits = float(np.std([r["avg_bits_per_example"] for r in results if not math.isnan(r["avg_bits_per_example"])]))
avg_acc = float(np.mean([r["accuracy"] for r in results if not math.isnan(r["accuracy"])]))
std_acc = float(np.std([r["accuracy"] for r in results if not math.isnan(r["accuracy"])]))
avg_total_bits = float(np.mean([r["total_bits"] for r in results if not math.isnan(r["total_bits"])]))
std_total_bits = float(np.std([r["total_bits"] for r in results if not math.isnan(r["total_bits"])]))
avg_coded = float(np.mean([r["coded_examples"] for r in results if not math.isnan(r["coded_examples"])]))
std_coded = float(np.std([r["coded_examples"] for r in results if not math.isnan(r["coded_examples"])]))
print(f"Average bits per example: {avg_bits:.4f} +/- {std_bits:.4f}")
print(f"Average accuracy: {avg_acc:.4f} +/- {std_acc:.4f}")
print(f"Average total bits: {avg_total_bits:.4f} +/- {std_total_bits:.4f}")
print(f"Average coded examples: {avg_coded:.4f} +/- {std_coded:.4f}")
