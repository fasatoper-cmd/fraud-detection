"""Деректерді жүктеу және дайындау модулі / Data loading and preparation module"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_credit_card_data(n_samples=50000, fraud_ratio=0.005, random_state=42):
    """Кредит картасы бойынша алаяқтық деректерін синтетикалық түрде жасау.
    Generates synthetic credit card fraud data similar to the Kaggle dataset.

    28 PCA-түрлендірілген белгі (V1-V28), Amount және Class.
    """
    rng = np.random.RandomState(random_state)

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # Заңды транзакциялар — нормальдық таралу
    legit_data = rng.normal(0, 1, size=(n_legit, 28))

    # Алаяқтық транзакциялар — ықтималдығы жоғары ауытқу
    fraud_data = rng.normal(0, 1.8, size=(n_fraud, 28))
    fraud_data[:, 1:4] += rng.normal(2.5, 0.8, size=(n_fraud, 3))
    fraud_data[:, 7] -= rng.normal(1.5, 0.5, size=n_fraud)
    fraud_data[:, 14] += rng.normal(1.2, 0.4, size=n_fraud)

    X_legit = legit_data
    X_fraud = fraud_data

    # Сома (Amount)
    amount_legit = np.abs(rng.lognormal(3.5, 1.5, size=n_legit))
    amount_fraud = np.abs(rng.lognormal(4.0, 2.0, size=n_fraud))

    # Деректер жиынын құрастыру
    columns = [f"V{i}" for i in range(1, 29)]
    df_legit = pd.DataFrame(X_legit, columns=columns)
    df_legit["Amount"] = amount_legit
    df_legit["Class"] = 0

    df_fraud = pd.DataFrame(X_fraud, columns=columns)
    df_fraud["Amount"] = amount_fraud
    df_fraud["Class"] = 1

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df


def load_data(path=None, random_state=42):
    """Деректерді жүктеу: файл бар болса — оқиды, жоқ болса — жасайды."""
    if path and Path(path).exists():
        df = pd.read_csv(path)
    else:
        print("Синтетикалық деректер жасалуда...")
        df = generate_credit_card_data(random_state=random_state)

    return df


def split_features_target(df, target_col="Class"):
    """Белгілер (X) және мақсат (y) бөлінуі."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y