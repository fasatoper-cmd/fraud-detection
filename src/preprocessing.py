"""Деректерді алдын ала өңдеу модулі / Data preprocessing module"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def clean_data(df):
    """Жоқ мәндерді тексеру және деректерді тазалау."""
    print(f"Жолдар саны: {df.shape[0]}, Бағандар саны: {df.shape[1]}")
    print(f"Жоқ мәндер: {df.isnull().sum().sum()}")
    print(f"Қайталанған жолдар: {df.duplicated().sum()}")

    df = df.drop_duplicates()
    df = df.dropna()
    df = df.reset_index(drop=True)
    print(f"Тазалаудан кейін: {df.shape[0]} жол")
    return df


def scale_features(X_train, X_test, columns_to_scale=None):
    """Белгілерді нормализациялау (StandardScaler)."""
    scaler = StandardScaler()

    if columns_to_scale is None:
        columns_to_scale = ["Amount"]

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    for col in columns_to_scale:
        if col in X_train.columns:
            X_train_scaled[col] = scaler.fit_transform(X_train[[col]])
            X_test_scaled[col] = scaler.transform(X_test[[col]])

    return X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train, y_train, random_state=42):
    """SMOTE әдісімен класстар теңгерімін қалпына келтіру (Oversampling).
    Oversampling the minority class using SMOTE."""
    print(f"\nSMOTE-қа дейін:")
    print(f"  Класс 0 (заңды): {sum(y_train == 0)}")
    print(f"  Класс 1 (алаяқтық): {sum(y_train == 1)}")

    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"SMOTE-тан кейін:")
    print(f"  Класс 0 (заңды): {sum(y_resampled == 0)}")
    print(f"  Класс 1 (алаяқтық): {sum(y_resampled == 1)}")

    return X_resampled, y_resampled


def apply_undersampling(X_train, y_train, random_state=42):
    """Undersampling әдісімен көпшілік класын азайту."""
    rus = RandomUnderSampler(random_state=random_state)
    X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


def preprocess_pipeline(df, target_col="Class", test_size=0.2, sampling="smote", random_state=42):
    """Толық алдын ала өңдеу конвейері:
    1. Тазалау
    2. Бөлу (train/test)
    3. Нормализация
    4. Класстар теңгерімін қалпына келтіру
    """
    # Тазалау
    df = clean_data(df)

    # X және y бөлу
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Train/test бөлу
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\nОқу жиыны: {X_train.shape[0]} жол")
    print(f"Тест жиыны: {X_test.shape[0]} жол")

    # Нормализация
    X_train, X_test, scaler = scale_features(X_train, X_test)

    # Класстар теңгерімін қалпына келтіру
    if sampling == "smote":
        X_train, y_train = apply_smote(X_train, y_train, random_state)
    elif sampling == "undersample":
        X_train, y_train = apply_undersampling(X_train, y_train, random_state)

    return X_train, X_test, y_train, y_test, scaler