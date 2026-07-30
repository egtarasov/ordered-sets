import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASELINE_NAMES = {
    "knn": "7-nearest neighbors",
    "logistic": "Logistic regression",
    "tree": "Decision tree",
    "forest": "Random forest",
}


def make_baselines(seed):
    return {
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2_000, random_state=seed)
        ),
        "tree": DecisionTreeClassifier(max_depth=6, random_state=seed),
        "forest": RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1),
    }


def tree_conditions(tree, X):
    path = tree.decision_path(X)
    return np.diff(path.indptr) - 1  # The leaf has no predicate.
