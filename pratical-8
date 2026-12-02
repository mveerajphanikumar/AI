from collections import defaultdict
import math
import re
from typing import Dict, List, Tuple

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


TRAINING_DATA: List[Tuple[str, str]] = [
    # Category: Technical Support
    ("app crashes when saving file and throws a null pointer error", "Technical Support"),
    ("cannot connect to server timeout error after updating software", "Technical Support"),
    ("database query running slow and high cpu usage during export", "Technical Support"),
    ("login button is broken and api returns 500 internal error", "Technical Support"),
    ("installer fails with permission denied on local directory", "Technical Support"),
    ("memory leak causes system freeze after long running task", "Technical Support"),
    # Category: Billing & Account
    ("charged twice on credit card for monthly subscription invoice", "Billing & Account"),
    ("need refund for duplicate payment and billing receipt copy", "Billing & Account"),
    ("unable to update payment method or download tax invoice", "Billing & Account"),
    ("account locked after password reset and renewal charge failed", "Billing & Account"),
    ("requesting plan upgrade discount and prorated billing details", "Billing & Account"),
    ("invoice shows wrong amount for current billing cycle", "Billing & Account"),
    # Category: Feature Request
    ("would love dark mode theme and keyboard shortcuts in editor", "Feature Request"),
    ("please add csv export and webhook notifications for workflows", "Feature Request"),
    ("feature suggestion to support offline mode and custom templates", "Feature Request"),
    ("add bulk edit option and filter presets to dashboard", "Feature Request"),
    ("nice to have calendar sync and team role permissions", "Feature Request"),
    ("requesting syntax highlighting and export to pdf option", "Feature Request"),
]

TEST_MESSAGES: List[str] = [
    "api timeout error and high memory usage when exporting logs",
    "duplicate charge on my card and need a refund invoice",
    "please add dark mode and export to pdf feature",
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z]{2,}", text.lower())


def classify_with_sklearn(
    train_pairs: List[Tuple[str, str]],
    queries: List[str],
) -> None:
    texts = [t for t, _ in train_pairs]
    labels = [y for _, y in train_pairs]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(texts)

    clf = MultinomialNB(alpha=0.5)
    clf.fit(X_train, labels)

    feature_names = vectorizer.get_feature_names_out()
    class_to_idx = {cls: idx for idx, cls in enumerate(clf.classes_)}

    X_test = vectorizer.transform(queries)
    probs = clf.predict_proba(X_test)

    for idx, query in enumerate(queries):
        pred_label = clf.classes_[probs[idx].argmax()]
        confidence = probs[idx].max()

        # Explainability: top contributing n-grams present in this query for predicted class
        cls_idx = class_to_idx[pred_label]
        row = X_test.getrow(idx)
        contributions = []
        for col_idx, tfidf_val in zip(row.indices, row.data):
            log_prob = clf.feature_log_prob_[cls_idx][col_idx]
            score = tfidf_val * math.exp(log_prob)
            contributions.append((feature_names[col_idx], score))

        contributions.sort(key=lambda item: item[1], reverse=True)
        top_terms = [term for term, _ in contributions[:4]]

        print(f"Input: \"{query}\"")
        print(f"  Predicted Category : {pred_label} (Confidence: {confidence:.2%})")
        print(f"  Top Influential Terms: {', '.join(top_terms) if top_terms else 'N/A'}\n")


def classify_with_fallback(
    train_pairs: List[Tuple[str, str]],
    queries: List[str],
) -> None:
    """Pure-Python Multinomial Naive Bayes fallback when scikit-learn is unavailable."""
    class_docs: Dict[str, int] = defaultdict(int)
    word_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_words_in_class: Dict[str, int] = defaultdict(int)
    vocab = set()

    for text, label in train_pairs:
        class_docs[label] += 1
        for tok in _tokenize(text):
            vocab.add(tok)
            word_counts[label][tok] += 1
            total_words_in_class[label] += 1

    total_docs = len(train_pairs)
    vocab_size = max(len(vocab), 1)
    classes = sorted(class_docs.keys())

    for query in queries:
        tokens = _tokenize(query)
        log_scores: Dict[str, float] = {}
        token_weights: Dict[str, Dict[str, float]] = {}

        for c in classes:
            log_p = math.log(class_docs[c] / total_docs)
            token_weights[c] = {}
            for tok in tokens:
                count = word_counts[c][tok]
                prob = (count + 1.0) / (total_words_in_class[c] + vocab_size)
                w = math.log(prob)
                log_p += w
                token_weights[c][tok] = w
            log_scores[c] = log_p

        # Softmax over log-scores for readable probabilities
        max_log = max(log_scores.values())
        exp_scores = {c: math.exp(log_scores[c] - max_log) for c in classes}
        norm = sum(exp_scores.values())
        probs = {c: exp_scores[c] / norm for c in classes}

        best_c = max(probs, key=lambda k: probs[k])
        ranked_tokens = sorted(
            token_weights[best_c].items(), key=lambda kv: kv[1], reverse=True
        )
        top_terms = [t for t, _ in ranked_tokens[:4]]

        print(f"Input: \"{query}\"")
        print(f"  Predicted Category : {best_c} (Confidence: {probs[best_c]:.2%})")
        print(f"  Top Influential Terms: {', '.join(top_terms) if top_terms else 'N/A'}\n")


def print_ethics_and_explainability_report() -> None:
    print("=== Ethics & Explainability Considerations Report ===")
    print("1. Explainability: Displays top matching terms/n-grams and class confidence scores")
    print("   so users and reviewers see why a ticket was routed to a category.")
    print("2. Bias & Data Representation: Small or imbalanced training examples can over-weight")
    print("   specific phrasing; periodic dataset audits and balanced samples are needed.")
    print("3. Privacy & Security: Avoid logging raw user PII or secrets in model telemetry.")
    print("4. Human-in-the-Loop & Uncertainty: Low-confidence predictions should route to")
    print("   human review rather than auto-closing or misrouting critical requests.")


def run_application() -> None:
    print("=== Practical 8: Text Classification Mini AI Application ===")
    print("Backend:", "scikit-learn (TF-IDF + MultinomialNB)" if SKLEARN_AVAILABLE else "Pure Python Naive Bayes Fallback\n")
    if SKLEARN_AVAILABLE:
        print()

    classify_with_sklearn(TRAINING_DATA, TEST_MESSAGES) if SKLEARN_AVAILABLE else classify_with_fallback(
        TRAINING_DATA, TEST_MESSAGES
    )
    print_ethics_and_explainability_report()


if __name__ == "__main__":
    run_application()
