"""Машиналық оқыту модельдері / Machine Learning models module"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
from pathlib import Path


def create_logistic_regression(random_state=42):
    """Логистикалық регрессия моделін құру."""
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        class_weight="balanced",
        solver="lbfgs"
    )
    return model


def create_random_forest(random_state=42):
    """Random Forest моделін құру."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1
    )
    return model


def create_svm(random_state=42):
    """SVM моделін құру (RBF ядросымен)."""
    model = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=random_state,
        class_weight="balanced",
        probability=True
    )
    return model


def train_model(model, X_train, y_train, model_name="Model"):
    """Модельді оқыту және уақытын өлшеу."""
    import time
    print(f"\n{model_name} оқытылуда...")
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"{model_name} оқыту уақыты: {elapsed:.2f} секунд")
    return model


def cross_validate_model(model, X, y, cv=5, model_name="Model"):
    """Кросс-валидация әдісімен модельді бағалау."""
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1", n_jobs=-1)
    print(f"\n{model_name} кросс-валидация (F1):")
    print(f"  Орташа: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    return scores


def train_all_models(X_train, y_train, random_state=42):
    """Барлық модельдерді оқыту және нәтижелерді қайтару."""
    models = {
        "Logistic Regression": create_logistic_regression(random_state),
        "Random Forest": create_random_forest(random_state),
        "SVM": create_svm(random_state),
    }

    trained = {}
    for name, model in models.items():
        trained[name] = train_model(model, X_train, y_train, name)

    return trained


def save_model(model, path):
    """Оқытылған модельді сақтау."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Модель сақталды: {path}")


def load_model(path):
    """Сақталған модельді жүктеу."""
    model = joblib.load(path)
    print(f"Модель жүктелді: {path}")
    return model