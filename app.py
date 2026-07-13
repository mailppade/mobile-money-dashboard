"""
Mobile Money Transaction Anomaly Detection Dashboard
-----------------------------------------------------
Built with Streamlit. Trains Random Forest, XGBoost (GBM), and SVM live on the
uploaded dataset, selects the best model using a weighted score, and lets the
user explore flagged anomalies interactively.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.utils import resample

import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Transaction Anomaly Detection Dashboard", layout="wide")


# ----------------------------------------------------------------------
# Feature engineering (matches the pipeline used in the research notebook)
# ----------------------------------------------------------------------
def parse_time(t):
    """Convert a 'HH:MM.ff' style time string into total minutes."""
    try:
        p = str(t).split(':')
        return int(p[0]) * 60 + float(p[1].split('.')[0])
    except Exception:
        return 0


def engineer_features(df_raw):
    df = df_raw.copy()

    # Drop high-cardinality ID columns with no predictive signal
    drop_id_cols = [c for c in ['holder', 'holder_bvn', 'related', 'related_bvn', 'device', 'nonce']
                    if c in df.columns]
    df.drop(columns=drop_id_cols, inplace=True)

    # Parse time string -> numeric minutes
    if 'time' in df.columns:
        df['time_minutes'] = df['time'].apply(parse_time)
        df.drop(columns=['time'], inplace=True)

    # Derived features
    if 'amount' in df.columns and 'balance' in df.columns:
        df['amount_to_balance_ratio'] = df['amount'] / (df['balance'] + 1)
        df['log_amount'] = np.log1p(df['amount'])
        df['log_balance'] = np.log1p(df['balance'])
        df['high_amount'] = (df['amount'] > df['amount'].quantile(0.90)).astype(int)
        df['low_balance'] = (df['balance'] < df['balance'].quantile(0.10)).astype(int)

    if 'holder_bank' in df.columns and 'related_bank' in df.columns:
        df['same_bank'] = (df['holder_bank'] == df['related_bank']).astype(int)

    if 'status' in df.columns:
        df['failed_tx'] = (df['status'] == 'FAILED').astype(int)
        df['status'] = (df['status'] == 'SUCCESS').astype(int)

    if 'type' in df.columns:
        df['type'] = (df['type'] == 'DEBIT').astype(int)

    # Label encode remaining categoricals
    for col in ['category', 'channel', 'state', 'holder_bank', 'related_bank']:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    return df


@st.cache_data(show_spinner=False)
def load_data(uploaded_file):
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    else:
        return pd.read_excel(uploaded_file)


# ----------------------------------------------------------------------
# Model training (Random Forest, XGBoost/GBM, SVM) with weighted best-model pick
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=True)
def train_models(df_features):
    if 'reported' not in df_features.columns:
        return None

    y = df_features['reported'].astype(int)
    X = df_features.drop(columns=['reported'])
    X = X.select_dtypes(include=[np.number]).fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Balance the training set (upsample minority class)
    train_df = pd.concat([X_train, y_train], axis=1)
    majority = train_df[train_df['reported'] == 0]
    minority = train_df[train_df['reported'] == 1]
    if len(minority) > 0 and len(minority) < len(majority):
        minority_upsampled = resample(minority, replace=True,
                                       n_samples=len(majority), random_state=42)
        train_bal = pd.concat([majority, minority_upsampled])
    else:
        train_bal = train_df
    X_bal = train_bal.drop(columns=['reported'])
    y_bal = train_bal['reported']

    scaler = StandardScaler()
    X_bal_sc = scaler.fit_transform(X_bal)
    X_test_sc = scaler.transform(X_test)

    models_cfg = {
        'Random Forest': {
            'model': RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_leaf=1,
                max_features='sqrt', class_weight='balanced',
                random_state=42, n_jobs=-1
            ),
            'scaled': False
        },
        'XGBoost (GBM)': {
            'model': GradientBoostingClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=5,
                subsample=0.8, min_samples_leaf=3, random_state=42
            ),
            'scaled': False
        },
        'SVM': {
            'model': SVC(kernel='rbf', C=10, gamma='scale',
                         class_weight='balanced', probability=True, random_state=42),
            'scaled': True
        }
    }

    results = {}
    conf_matrices = {}
    roc_data = {}
    fitted_models = {}

    for name, cfg in models_cfg.items():
        model = cfg['model']
        Xtr = X_bal_sc if cfg['scaled'] else X_bal
        Xte = X_test_sc if cfg['scaled'] else X_test

        model.fit(Xtr, y_bal)
        y_proba = model.predict_proba(Xte)[:, 1]

        precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
        f1_scores_thresh = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        best_idx = np.argmax(f1_scores_thresh)
        best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

        y_pred = (y_proba >= best_thresh).astype(int)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        results[name] = {
            'Accuracy': acc, 'F1 Score': f1, 'Recall': rec,
            'Precision': prec, 'ROC-AUC': auc, 'Threshold': best_thresh
        }
        conf_matrices[name] = cm
        roc_data[name] = (fpr, tpr, auc)
        fitted_models[name] = {'model': model, 'scaled': cfg['scaled'], 'proba': y_proba}

    # Weighted score: prioritise Recall (catching fraud) then F1
    for name, m in results.items():
        m['Score'] = (0.35 * m['Recall'] + 0.30 * m['F1 Score']
                      + 0.20 * m['Precision'] + 0.15 * m['ROC-AUC'])
    best_model_name = max(results, key=lambda x: results[x]['Score'])

    return {
        'results': results, 'conf_matrices': conf_matrices, 'roc_data': roc_data,
        'fitted_models': fitted_models, 'best_model_name': best_model_name,
        'scaler': scaler, 'feature_cols': X.columns.tolist(),
        'X_test': X_test, 'y_test': y_test
    }


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
st.sidebar.header("📁 Data Upload")
uploaded_file = st.sidebar.file_uploader(
    "Upload Transaction Data", type=["csv", "xls", "xlsx"],
    help="Upload a CSV or Excel file of mobile money transactions."
)
st.sidebar.info("💡 We recommend uploading CSV files as they are faster and more memory-efficient than Excel files.")

apply_fe = st.sidebar.checkbox("🧬 Apply Academic Feature Engineering", value=True)

st.sidebar.subheader("🎚️ Anomaly Sensitivity Control")
threshold = st.sidebar.slider("Set Anomaly Threshold", min_value=0.0, max_value=1.0, value=0.17, step=0.01)
threshold_dir = st.sidebar.radio(
    "Threshold Logic Direction:",
    ["Below Threshold (e.g., Isolation Forest)", "Above Threshold (e.g., Proba Output)"],
    index=1
)

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
st.title("🔍 Transaction Anomaly Detection Dashboard")

if uploaded_file is None:
    st.info("👈 Upload a transaction dataset from the sidebar to get started.")
    st.stop()

raw_df = load_data(uploaded_file)
st.sidebar.success("Data loaded successfully!")

st.header("📊 Dataset Overview")
col1, col2 = st.columns(2)
col1.metric("Total Rows (Transactions)", f"{len(raw_df):,}")
col2.metric("Total Columns (Features)", raw_df.shape[1])

display_mode = st.radio("Display Mode Selection:", ["First 5 Rows", "Full Dataset (Scrollable)"], index=1, horizontal=True)
st.dataframe(raw_df.head() if display_mode == "First 5 Rows" else raw_df, use_container_width=True)

# Feature engineering + model training
if apply_fe and 'reported' in raw_df.columns:
    df_features = engineer_features(raw_df)
    training_output = train_models(df_features)
else:
    training_output = None
    st.warning("⚠️ Feature engineering / model training requires a 'reported' label column in the dataset.")

if training_output:
    best_name = training_output['best_model_name']
    best_info = training_output['fitted_models'][best_name]
    best_model = best_info['model']
    scaler = training_output['scaler']
    feature_cols = training_output['feature_cols']

    st.success(f"🏆 Best model selected: **{best_name}** (weighted score = {training_output['results'][best_name]['Score']:.4f})")

    # Score the FULL uploaded dataset with the best model for the tables/charts below
    X_full = df_features.reindex(columns=feature_cols, fill_value=0)
    X_full_input = scaler.transform(X_full) if best_info['scaled'] else X_full
    proba_full = best_model.predict_proba(X_full_input)[:, 1]

    if threshold_dir.startswith("Above"):
        flagged_mask = proba_full >= threshold
    else:
        flagged_mask = proba_full <= threshold

    raw_df_scored = raw_df.copy()
    raw_df_scored['anomaly_score'] = proba_full
    raw_df_scored['flagged'] = flagged_mask

    # ---------------- Tabular Analysis ----------------
    st.header("📋 Tabular Analysis")
    tab1, tab2 = st.tabs(["🚩 Flagged Suspicious Anomalies", "📄 Comprehensive Dataset Records"])

    with tab1:
        flagged_df = raw_df_scored[raw_df_scored['flagged']]
        st.dataframe(flagged_df, use_container_width=True)
        csv_buffer = io.StringIO()
        flagged_df.to_csv(csv_buffer, index=False)
        st.download_button("⬇️ Download Flagged Anomalies (CSV)", csv_buffer.getvalue(),
                            file_name="flagged_anomalies.csv", mime="text/csv")

    with tab2:
        st.dataframe(raw_df_scored, use_container_width=True)

    # ---------------- Visual Analytics ----------------
    st.header("🎨 Visual Analytics")
    seg_counts = raw_df_scored['flagged'].map({True: 'Anomaly', False: 'Normal'}).value_counts()

    vcol1, vcol2 = st.columns(2)
    with vcol1:
        st.subheader("Transaction Segment Count")
        fig_bar = px.bar(x=seg_counts.index, y=seg_counts.values,
                          labels={'x': '', 'y': 'Transactions Number'},
                          color=seg_counts.index,
                          color_discrete_map={'Normal': '#2ecc71', 'Anomaly': '#e74c3c'})
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with vcol2:
        st.subheader("Transaction Segment Distribution")
        fig_pie = px.pie(names=seg_counts.index, values=seg_counts.values, hole=0.5,
                          color=seg_counts.index,
                          color_discrete_map={'Normal': '#2ecc71', 'Anomaly': '#e74c3c'})
        st.plotly_chart(fig_pie, use_container_width=True)

    # ---------------- Model Comparison ----------------
    st.header("⚖️ Model Comparison")
    results_df = pd.DataFrame(training_output['results']).T
    st.dataframe(results_df.style.format("{:.4f}"), use_container_width=True)

    mcol1, mcol2 = st.columns(2)
    with mcol1:
        st.subheader("Confusion Matrices")
        cm_choice = st.selectbox("Select model:", list(training_output['conf_matrices'].keys()))
        cm = training_output['conf_matrices'][cm_choice]
        fig_cm = px.imshow(cm, text_auto=True, x=['Pred: Normal', 'Pred: Anomaly'],
                            y=['Actual: Normal', 'Actual: Anomaly'], color_continuous_scale='Blues')
        st.plotly_chart(fig_cm, use_container_width=True)

    with mcol2:
        st.subheader("ROC Curves")
        fig_roc = go.Figure()
        fig_roc.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
        for name, (fpr, tpr, auc) in training_output['roc_data'].items():
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f"{name} (AUC={auc:.3f})"))
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

st.caption("Mobile Money Transaction Anomaly Detection — Nigerian Mobile Money Ecosystem | Dominion University Ibadan")
