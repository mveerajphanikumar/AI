import math
from typing import Dict, List, Tuple

try:
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# Toy dataset: [study_hours, practice_problems_solved, attendance_ratio] -> pass_exam (0 or 1)
DATASET: List[Tuple[List[float], int]] = [
    ([1.0, 5.0, 0.55], 0),
    ([1.5, 8.0, 0.60], 0),
    ([2.0, 10.0, 0.65], 0),
    ([2.5, 12.0, 0.62], 0),
    ([3.0, 15.0, 0.70], 0),
    ([3.2, 18.0, 0.68], 0),
    ([4.5, 28.0, 0.78], 1),
    ([5.0, 32.0, 0.82], 1),
    ([5.5, 35.0, 0.85], 1),
    ([6.0, 40.0, 0.88], 1),
    ([6.5, 45.0, 0.90], 1),
    ([7.0, 50.0, 0.95], 1),
    ([4.0, 22.0, 0.75], 0),
    ([4.8, 30.0, 0.80], 1),
    ([2.2, 14.0, 0.58], 0),
    ([5.8, 38.0, 0.86], 1),
]

TEST_SET: List[Tuple[List[float], int]] = [
    ([1.8, 9.0, 0.60], 0),
    ([3.5, 16.0, 0.72], 0),
    ([5.2, 34.0, 0.84], 1),
    ([6.8, 48.0, 0.92], 1),
]


def _normalize_features(
    train_x: List[List[float]],
    test_x: List[List[float]],
) -> Tuple[List[List[float]], List[List[float]]]:
    """Min-max feature scaling fitted strictly on training features."""
    num_features = len(train_x[0])
    mins = [min(row[j] for row in train_x) for j in range(num_features)]
    maxs = [max(row[j] for row in train_x) for j in range(num_features)]

    def scale(rows: List[List[float]]) -> List[List[float]]:
        scaled: List[List[float]] = []
        for row in rows:
            new_row = []
            for j, val in enumerate(row):
                span = maxs[j] - mins[j]
                new_row.append((val - mins[j]) / span if span > 0 else 0.0)
            scaled.append(new_row)
        return scaled

    return scale(train_x), scale(test_x)


def train_and_predict_perceptron(
    train_x: List[List[float]],
    train_y: List[int],
    test_x: List[List[float]],
    lr: float = 0.1,
    epochs: int = 200,
) -> List[int]:
    """Simple binary Perceptron trained with the perceptron learning rule."""
    n_features = len(train_x[0])
    weights = [0.0] * n_features
    bias = 0.0

    for _ in range(epochs):
        errors = 0
        for x, y in zip(train_x, train_y):
            activation = sum(w * xi for w, xi in zip(weights, x)) + bias
            pred = 1 if activation >= 0.0 else 0
            error = y - pred
            if error != 0:
                errors += 1
                for j in range(n_features):
                    weights[j] += lr * error * x[j]
                bias += lr * error
        if errors == 0:
            break

    preds: List[int] = []
    for x in test_x:
        activation = sum(w * xi for w, xi in zip(weights, x)) + bias
        preds.append(1 if activation >= 0.0 else 0)
    return preds


def knn_predict_fallback(
    train_x: List[List[float]],
    train_y: List[int],
    test_x: List[List[float]],
    k: int = 3,
) -> List[int]:
    preds: List[int] = []
    for tx in test_x:
        distances = []
        for sx, label in zip(train_x, train_y):
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(tx, sx)))
            distances.append((dist, label))
        distances.sort(key=lambda pair: pair[0])
        top_k = [label for _, label in distances[:k]]
        preds.append(1 if sum(top_k) > len(top_k) / 2 else 0)
    return preds


def gaussian_nb_predict_fallback(
    train_x: List[List[float]],
    train_y: List[int],
    test_x: List[List[float]],
) -> List[int]:
    n_features = len(train_x[0])
    classes = sorted(set(train_y))
    total = len(train_y)

    priors: Dict[int, float] = {}
    means: Dict[int, List[float]] = {}
    vars_: Dict[int, List[float]] = {}

    for c in classes:
        c_rows = [x for x, y in zip(train_x, train_y) if y == c]
        priors[c] = len(c_rows) / total
        c_means = [sum(row[j] for row in c_rows) / len(c_rows) for j in range(n_features)]
        c_vars = [
            max(
                sum((row[j] - c_means[j]) ** 2 for row in c_rows) / max(len(c_rows), 1),
                1e-6,
            )
            for j in range(n_features)
        ]
        means[c] = c_means
        vars_[c] = c_vars

    preds: List[int] = []
    for tx in test_x:
        best_c = classes[0]
        best_log_post = float("-inf")
        for c in classes:
            log_p = math.log(priors[c])
            for j in range(n_features):
                var = vars_[c][j]
                mean = means[c][j]
                log_lik = -0.5 * math.log(2 * math.pi * var) - ((tx[j] - mean) ** 2) / (2 * var)
                log_p += log_lik
            if log_p > best_log_post:
                best_log_post = log_p
                best_c = c
        preds.append(best_c)
    return preds


def decision_stump_predict_fallback(
    train_x: List[List[float]],
    train_y: List[int],
    test_x: List[List[float]],
) -> List[int]:
    """Single-split decision tree (decision stump) minimizing Gini impurity."""
    n_features = len(train_x[0])
    best_gini = float("inf")
    best_feat = 0
    best_thresh = 0.0
    best_left_label = 0
    best_right_label = 1

    for feat in range(n_features):
        vals = sorted({row[feat] for row in train_x})
        for i in range(len(vals) - 1):
            thresh = (vals[i] + vals[i + 1]) / 2.0
            left_y = [y for x, y in zip(train_x, train_y) if x[feat] <= thresh]
            right_y = [y for x, y in zip(train_x, train_y) if x[feat] > thresh]
            if not left_y or not right_y:
                continue

            def gini(labels: List[int]) -> float:
                p1 = sum(labels) / len(labels)
                p0 = 1.0 - p1
                return 1.0 - (p1 ** 2 + p0 ** 2)

            weighted_gini = (len(left_y) * gini(left_y) + len(right_y) * gini(right_y)) / len(train_y)
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feat = feat
                best_thresh = thresh
                best_left_label = 1 if sum(left_y) > len(left_y) / 2 else 0
                best_right_label = 1 if sum(right_y) > len(right_y) / 2 else 0

    return [
        best_left_label if row[best_feat] <= best_thresh else best_right_label
        for row in test_x
    ]


def compute_accuracy(y_true: List[int], y_pred: List[int]) -> float:
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true) if y_true else 0.0


def run_model_comparison() -> None:
    train_x = [x for x, _ in DATASET]
    train_y = [y for _, y in DATASET]
    test_x = [x for x, _ in TEST_SET]
    test_y = [y for _, y in TEST_SET]

    scaled_train_x, scaled_test_x = _normalize_features(train_x, test_x)

    print("=== Practical 12: ML Learning Models Comparison on Toy Dataset ===")
    print(f"Training Samples: {len(train_x)} | Test Samples: {len(test_x)}\n")

    results: Dict[str, List[int]] = {}

    if SKLEARN_AVAILABLE:
        knn = KNeighborsClassifier(n_neighbors=3)
        knn.fit(scaled_train_x, train_y)
        results["k-NN (k=3)"] = list(knn.predict(scaled_test_x))

        dt = DecisionTreeClassifier(max_depth=3, random_state=42)
        dt.fit(train_x, train_y)
        results["Decision Tree"] = list(dt.predict(test_x))

        gnb = GaussianNB()
        gnb.fit(scaled_train_x, train_y)
        results["Gaussian Naive Bayes"] = list(gnb.predict(scaled_test_x))
    else:
        results["k-NN (k=3)"] = knn_predict_fallback(scaled_train_x, train_y, scaled_test_x, k=3)
        results["Decision Tree"] = decision_stump_predict_fallback(train_x, train_y, test_x)
        results["Gaussian Naive Bayes"] = gaussian_nb_predict_fallback(scaled_train_x, train_y, scaled_test_x)

    results["Perceptron"] = train_and_predict_perceptron(scaled_train_x, train_y, scaled_test_x)

    print(f"{'Model':<22} | {'Accuracy':<9} | {'Predictions':<18} | {'Actual'}")
    print("-" * 78)
    for model_name, preds in results.items():
        acc = compute_accuracy(test_y, preds) if not SKLEARN_AVAILABLE else float(accuracy_score(test_y, preds))
        print(f"{model_name:<22} | {acc:>7.1%}  | {str(preds):<18} | {test_y}")

    if SKLEARN_AVAILABLE:
        print("\nDetailed Classification Report (k-NN):")
        print(classification_report(test_y, results["k-NN (k=3)"], zero_division=0))


if __name__ == "__main__":
    run_model_comparison()
