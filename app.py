"""
Fraud Detection — Алаяқтықты анықтау жүйесі
Интерактивті веб-қосымша (Streamlit)
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_data, generate_credit_card_data
from src.preprocessing import preprocess_pipeline
from src.models import (
    create_logistic_regression, create_random_forest, create_svm,
    train_model, save_model,
)
from src.evaluation import (
    evaluate_all_models,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_precision_recall,
    plot_class_distribution,
    plot_feature_importance,
    plot_model_comparison,
)

st.set_page_config(
    page_title="Fraud Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/120/shield.png", width=80)
    st.title("Fraud Detection")
    st.caption("Алаяқтықты анықтау жүйесі")
    st.divider()

    st.subheader("Параметрлер")
    n_samples = st.slider("Деректер саны", 10000, 200000, 50000, 10000)
    fraud_ratio = st.slider("Алаяқтық үлесі (%)", 0.1, 5.0, 0.5, 0.1) / 100
    test_size = st.slider("Тест жиыны үлесі (%)", 10, 40, 20, 5) / 100

    sampling_method = st.selectbox("Семплинг әдісі", ["smote", "undersample", "none"])

    models_selected = st.multiselect(
        "Модельдер", ["Logistic Regression", "Random Forest", "SVM"],
        ["Logistic Regression", "Random Forest", "SVM"],
    )

    run_btn = st.button("🚀 Жүйені іске қосу", type="primary", use_container_width=True)

    st.divider()
    st.caption("Серикбай Дилноза & Талипов Бекзад")
    st.caption("ҚАЗАҚ-ТҮРІК УНИВЕРСИТЕТІ, 2025")

# ═══════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════
st.title("🔍 Fraud Detection — Алаяқтықты анықтау жүйесі")
st.markdown("Machine Learning негізіндегі қаржылық алаяқтықты анықтау жүйесі")

if not run_btn and "df" not in st.session_state:
    st.info("👈 Бүйірдегі панельден параметрлерді таңдап, **Жүйені іске қосу** батырмасын басыңыз")
    st.stop()

# ─── 1. ДЕРЕКТЕР ───
if run_btn or "df" not in st.session_state:
    with st.spinner("Деректер жасалуда..."):
        st.session_state.df = generate_credit_card_data(
            n_samples=n_samples, fraud_ratio=fraud_ratio
        )
    st.session_state.trained = False

df = st.session_state.df

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Деректер", "⚙️ Алдын ала өңдеу", "🤖 Модельдер", "📈 Нәтижелер", "📑 Салыстыру"
])

# ═══ TAB 1: ДЕРЕКТЕР ═══
with tab1:
    st.header("📊 Деректер шолуы")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Жалпы жолдар", f"{len(df):,}")
    with col2:
        st.metric("Заңды", f"{(df['Class']==0).sum():,}", delta=f"{(df['Class']==0).mean()*100:.1f}%")
    with col3:
        st.metric("Алаяқтық", f"{(df['Class']==1).sum():,}", delta=f"{(df['Class']==1).mean()*100:.1f}%",
                   delta_color="inverse")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Алғашқы 5 жол")
        st.dataframe(df.head(), use_container_width=True)
    with col_b:
        st.subheader("Сипаттамалар")
        st.dataframe(df.describe().round(3), use_container_width=True)

    st.subheader("Класстар таралуы")
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = df["Class"].value_counts()
    bars = ax.bar(["Заңды (0)", "Алаяқтық (1)"], [counts.get(0, 0), counts.get(1, 0)],
                  color=["#2ecc71", "#e74c3c"], width=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(counts)*0.01,
                f'{int(bar.get_height()):,}', ha='center', fontweight='bold')
    ax.set_ylabel("Саны")
    st.pyplot(fig)
    plt.close(fig)

    st.warning(f"⚠️ Класстар теңгерімсіздігі: алаяқтық тек **{df['Class'].mean()*100:.2f}%** құрайды. SMOTE қолданылады.")

# ─── PREPROCESSING + TRAINING ───
if not st.session_state.get("trained", False):
    with st.spinner("Алдын ала өңдеу және модельдерді оқыту..."):
        # Preprocess
        X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(
            df, test_size=test_size, sampling=sampling_method if sampling_method != "none" else None,
        )
        if sampling_method == "none":
            # Re-do without sampling
            from src.preprocessing import clean_data, scale_features
            from sklearn.model_selection import train_test_split
            df_clean = clean_data(df)
            X = df_clean.drop("Class", axis=1)
            y = df_clean["Class"]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            X_train, X_test, scaler = scale_features(X_train, X_test)
            X_train, X_test = pd.DataFrame(X_train), pd.DataFrame(X_test)

        st.session_state.X_train = X_train
        st.session_state.X_test = X_test
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test

        # Train models
        models = {}
        progress = st.progress(0, text="Модельдер оқытылуда...")
        total = len(models_selected)

        for i, name in enumerate(models_selected):
            if name == "Logistic Regression":
                model = create_logistic_regression()
            elif name == "Random Forest":
                model = create_random_forest()
            elif name == "SVM":
                model = create_svm()

            start = time.time()
            model.fit(X_train, y_train)
            elapsed = time.time() - start
            models[name] = model
            progress.progress((i+1)/total, text=f"{name} — {elapsed:.1f}с")

        st.session_state.models = models
        st.session_state.trained = True

        # Evaluate
        comparison_df, predictions = evaluate_all_models(models, X_test, y_test)
        st.session_state.comparison_df = comparison_df
        st.session_state.predictions = predictions

    st.success("✅ Барлық модельдер оқытылды!")

models = st.session_state.models
X_train = st.session_state.X_train
X_test = st.session_state.X_test
y_train = st.session_state.y_train
y_test = st.session_state.y_test
comparison_df = st.session_state.comparison_df
predictions = st.session_state.predictions

# ═══ TAB 2: PREPROCESSING ═══
with tab2:
    st.header("⚙️ Алдын ала өңдеу")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("SMOTE-қа дейін")
        fig, ax = plt.subplots(figsize=(6, 3))
        raw_counts = pd.Series(y_train).value_counts() if not st.session_state.get("smote_applied") else pd.Series(st.session_state.y_train).value_counts()
        # Show original imbalance
        orig_0 = (df["Class"] == 0).sum()
        orig_1 = (df["Class"] == 1).sum()
        ax.bar(["Заңды", "Алаяқтық"], [orig_0, orig_1], color=["#2ecc71", "#e74c3c"], width=0.5)
        ax.set_title(f"Бастапқы: Заңды={orig_0:,}, Алаяқтық={orig_1:,}", fontsize=10)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("SMOTE-тан кейін")
        fig, ax = plt.subplots(figsize=(6, 3))
        sm_0 = (pd.Series(y_train) == 0).sum()
        sm_1 = (pd.Series(y_train) == 1).sum()
        ax.bar(["Заңды", "Алаяқтық"], [sm_0, sm_1], color=["#2ecc71", "#e74c3c"], width=0.5)
        ax.set_title(f"SMOTE: Заңды={sm_0:,}, Алаяқтық={sm_1:,}", fontsize=10)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Қолданылған әдістер")
    methods = pd.DataFrame({
        "Әдіс": ["StandardScaler", "SMOTE" if sampling_method == "smote" else sampling_method, "Train/Test Split"],
        "Сипаттамасы": [
            "Amount бағанын нормализациялау",
            "Класстар теңгерімін қалпына келтіру",
            f"{int((1-test_size)*100)}% / {int(test_size*100)}% бөлу"
        ]
    })
    st.table(methods)

# ═══ TAB 3: MODELS ═══
with tab3:
    st.header("🤖 Модельдер")

    for name, model in models.items():
        with st.expander(f"📌 {name}", expanded=True):
            if name == "Logistic Regression":
                st.markdown("""
                **Логистикалық регрессия** — ықтималдық негізінде жұмыс істейтін классификация әдісі.
                Транзакцияның алаяқтыққа жату ықтималдығын есептейді.
                - Артықшылығы: қарапайым, жылдам, интерпретацияға жеңіл
                - Кемшілігі: күрделі тәуелділіктерді жақсы ұстауы шектелген
                """)
            elif name == "Random Forest":
                st.markdown("""
                **Random Forest** — бірнеше шешім ағаштарының жиынтығы.
                Олардың нәтижелерін біріктіру арқылы шешім қабылдайды.
                - Артықшылығы: жоғары дәлдік, шуға төзімді, белгілер маңыздылығын көрсетеді
                - Кемшілігі: баяуырақ оқытылады, көп жады қажет
                """)
            elif name == "SVM":
                st.markdown("""
                **SVM (Support Vector Machine)** — қолдау векторлық машинасы.
                Деректерді екі классқа бөлетін оптималды шекараны табады.
                - Артықшылығы: күрделі шекаралар, жоғары дәлдік (RBF ядросы)
                - Кемшілігі: үлкен деректерде баяу, параметрлерді дәл таңдау маңызды

                **Математикалық модель:**
                - Оптимизация: min ½||w||² + C∑ξᵢ
                - Ядролық әдіс: K(xᵢ,xⱼ) = exp(-γ||xᵢ-xⱼ||²) (RBF)
                """)

# ═══ TAB 4: RESULTS ═══
with tab4:
    st.header("📈 Нәтижелер")

    # Best model highlight
    best_model = comparison_df["F1-мәні"].idxmax()
    best_f1 = comparison_df.loc[best_model, "F1-мәні"]
    st.success(f"🏆 Ең үздік модель: **{best_model}** (F1 = {best_f1:.4f})")

    # Confusion matrices
    st.subheader("Шатасу матрицалары")
    cols = st.columns(len(predictions))
    for i, (name, p) in enumerate(predictions.items()):
        with cols[i]:
            cm = pd.crosstab(
                pd.Series(y_test).values if hasattr(y_test, 'values') else y_test,
                p["y_pred"],
                rownames=["Шын"], colnames=["Болжам"]
            )
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=["Заңды", "Алаяқтық"],
                        yticklabels=["Заңды", "Алаяқтық"])
            ax.set_title(name, fontsize=10)
            st.pyplot(fig)
            plt.close(fig)

    # ROC curves
    st.subheader("ROC қисықтары")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", label="Кездейсоқ")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    # Precision-Recall
    st.subheader("Прецизия-Қайтару қисығы")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ax.plot(recall, precision, label=name, linewidth=2)
    ax.set_xlabel("Қайтару (Recall)"); ax.set_ylabel("Прецизия (Precision)")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    # Feature importance
    if "Random Forest" in models:
        st.subheader("Белгілер маңыздылығы (Random Forest)")
        rf = models["Random Forest"]
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1][:15]
        feat_names = list(X_train.columns) if hasattr(X_train, "columns") else [f"V{i}" for i in range(X_train.shape[1])]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(range(len(indices)), importances[indices], color="#3498db")
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feat_names[i] for i in indices])
        ax.invert_yaxis()
        ax.set_xlabel("Маңыздылық")
        st.pyplot(fig)
        plt.close(fig)

# ═══ TAB 5: COMPARISON ═══
with tab5:
    st.header("📑 Модельдерді салыстыру")

    st.dataframe(
        comparison_df.style.highlight_max(color="lightgreen", axis=0).format("{:.4f}"),
        use_container_width=True,
    )

    st.subheader("Салыстырмалы диаграмма")
    fig, axes = plt.subplots(1, len(comparison_df.columns), figsize=(5 * len(comparison_df.columns), 4))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
    for i, col in enumerate(comparison_df.columns):
        ax = axes[i] if len(comparison_df.columns) > 1 else axes
        bars = ax.bar(range(len(comparison_df)), comparison_df[col], color=colors[i % len(colors)], width=0.5)
        ax.set_xticks(range(len(comparison_df)))
        ax.set_xticklabels(comparison_df.index, rotation=25, ha="right", fontsize=8)
        ax.set_title(col, fontsize=9)
        ax.set_ylim(0, 1.1)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f"{height:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Қорытынды")
    st.markdown(f"""
    - **Ең үздік модель:** {best_model} (F1 = {best_f1:.4f})
    - Logistic Regression — жылдам, бірақ алаяқтық класында прецизиясы төмен
    - Random Forest — жақсы теңгерім, белгілер маңыздылығын көрсетеді
    - SVM — ең жоғары дәлдік, бірақ оқыту уақыты ұзақ
    """)