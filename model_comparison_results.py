# model_compare.py
import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import tensorflow as tf
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import LSTM, Dense, Dropout # type: ignore
from tensorflow.keras.callbacks import EarlyStopping # type: ignore

# ==== CONFIG ====
CSV_IN = "sp500_labeled_full.csv"          # ورودی دیتاست تو
OUT_CSV = "model_comparison_results.csv"   # خروجی نتایج (append میشه)
seq_len = 10   # اگر بخوای LSTM با پنجره زمانی کار کنه (می‌تونی کم/زیاد کنی)
random_state = 42

# مدل‌ها (پارامتر پایه)
rf_params = {"n_estimators": 200, "random_state": random_state, "n_jobs": -1}
mlp_params = {"hidden_layer_sizes": (64,32), "max_iter": 200, "random_state": random_state}

# ===== utility =====
def save_result(row, out_file=OUT_CSV):
    df = pd.DataFrame([row])
    if not os.path.exists(out_file):
        df.to_csv(out_file, index=False)
    else:
        df.to_csv(out_file, mode='a', header=False, index=False)

# ===== prepare data function =====
def prepare_xy(df, target_col):
    # drop other targets
    drop_cols = [c for c in ["Target_1d","Target_3d","Target_6d"] if c != target_col and c in df.columns]
    X = df.drop(columns=drop_cols + ["Return_1d","Return_3d","Return_6d","Date"], errors='ignore')
    # ensure target_col exists
    y = X.pop(target_col).astype(int)
    # drop any remaining NaN rows
    X = X.dropna()
    y = y.loc[X.index]
    return X, y

# ===== sequence maker for LSTM =====
def make_sequences(X_df, y_series, seq_len):
    X_vals = X_df.values
    y_vals = y_series.values
    seq_X = []
    seq_y = []
    for i in range(len(X_vals) - seq_len + 1):
        seq_X.append(X_vals[i:i+seq_len])
        seq_y.append(y_vals[i+seq_len-1])  # label aligned to last day in window
    return np.array(seq_X), np.array(seq_y)

# ===== main loop over horizons and models =====
df_full = pd.read_csv(CSV_IN, index_col=0)

horizons = ["Target_1d","Target_3d","Target_6d"]

for target_col in horizons:
    print(f"\n=== Running for {target_col} ===")
    X_all, y_all = prepare_xy(df_full.copy(), target_col)

    # 保留 index order: use time-series split (last 20% as test)
    split = int(0.8 * len(X_all))
    X_train = X_all.iloc[:split].copy()
    X_test  = X_all.iloc[split:].copy()
    y_train = y_all.iloc[:split].copy()
    y_test  = y_all.iloc[split:].copy()

    # --- 1) Random Forest ---
    rf = RandomForestClassifier(**rf_params)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print("RF accuracy:", acc_rf)

    # --- 2) MLP (ANN) ---
    scaler_mlp = StandardScaler()
    X_train_scaled = scaler_mlp.fit_transform(X_train)
    X_test_scaled  = scaler_mlp.transform(X_test)

    mlp = MLPClassifier(**mlp_params)
    mlp.fit(X_train_scaled, y_train)
    y_pred_mlp = mlp.predict(X_test_scaled)
    acc_mlp = accuracy_score(y_test, y_pred_mlp)
    print("MLP (ANN) accuracy:", acc_mlp)

    # --- 3) LSTM ---
    # For LSTM we create sequences of length seq_len using the same features.
    # We must re-create train/test in sequence-aware manner.
    X_seq_all = X_all.copy()
    y_seq_all = y_all.copy()
    # scale features based on train only (fit on first 80%)
    scaler_seq = StandardScaler()
    scaler_seq.fit(X_seq_all.iloc[:split])
    X_seq_scaled = pd.DataFrame(scaler_seq.transform(X_seq_all), index=X_seq_all.index, columns=X_seq_all.columns)

    # create sequences
    X_seq, y_seq = make_sequences(X_seq_scaled, y_seq_all, seq_len=seq_len)
    # compute new split index (aligned to sequences)
    new_train_len = max(1, int(0.8 * len(X_seq)))
    X_seq_train, X_seq_test = X_seq[:new_train_len], X_seq[new_train_len:]
    y_seq_train, y_seq_test = y_seq[:new_train_len], y_seq[new_train_len:]

    # build LSTM model (binary classification)
    tf.keras.backend.clear_session()
    model = Sequential([
        LSTM(64, input_shape=(seq_len, X_seq.shape[2]), return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=0)
    history = model.fit(X_seq_train, y_seq_train, validation_split=0.1, epochs=50, batch_size=32, callbacks=[es], verbose=0)

    loss, acc_lstm = model.evaluate(X_seq_test, y_seq_test, verbose=0)
    print("LSTM accuracy:", acc_lstm)

    # --- save results (append) ---
    # create result rows for each model
    for model_name, acc in [("RandomForest", acc_rf), ("MLP", acc_mlp), ("LSTM", float(acc_lstm))]:
        row = {
            "horizon": target_col,
            "model": model_name,
            "test_accuracy": acc
        }
        save_result(row, out_file="model_comparison_results.csv")

print("\nAll done. Results appended to model_comparison_results.csv")
