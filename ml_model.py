"""
ML Engine: label generation, cross-validation, and model training.

Implements:
  - Triple Barrier Method for labeling (Lopez de Prado style)
  - Purged K-Fold cross-validation to prevent lookahead/label leakage
  - XGBoost multi-class classifier producing buy/sell/neutral probabilities
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold


def get_triple_barrier_labels(price, vol, vert_days=5, pt_sl=(1.0, 1.0)):
    """
    Applies the Triple Barrier Method to generate labels.

    For each point in time, defines an upper barrier (profit-take), a lower
    barrier (stop-loss), and a vertical barrier (time limit). The label is:
        1  -> upper barrier hit first (price moved up)
       -1  -> lower barrier hit first (price moved down)
        0  -> neither barrier hit within the time limit (neutral)
    """
    labels = []
    idx = price.index
    for i in range(len(idx) - vert_days):
        p0 = price.iloc[i]
        v = vol.iloc[i]
        upper = p0 * (1 + v * pt_sl[0])
        lower = p0 * (1 - v * pt_sl[1])
        future = price.iloc[i + 1: i + 1 + vert_days]
        hit_up = future[future >= upper].index.min()
        hit_lo = future[future <= lower].index.min()
        if pd.notna(hit_up) and pd.notna(hit_lo):
            labels.append(1 if hit_up < hit_lo else -1)
        elif pd.notna(hit_up):
            labels.append(1)
        elif pd.notna(hit_lo):
            labels.append(-1)
        else:
            labels.append(0)
    labels.extend([np.nan] * vert_days)
    return pd.Series(labels, index=idx)


class PurgedKFold:
    """
    Purged K-Fold cross-validation splitter.

    Standard K-Fold CV leaks information when labels are generated from
    overlapping future windows (as with the Triple Barrier Method). This
    splitter removes ("purges") any training samples whose label window
    extends into the test period, preventing that leakage.
    """

    def __init__(self, n_splits=5):
        self.n_splits = n_splits

    def split(self, X, y, pred_times):
        indices = np.arange(X.shape[0])
        kf = KFold(n_splits=self.n_splits, shuffle=False)
        for train_idx, test_idx in kf.split(indices):
            test_start = X.index[test_idx[0]]
            train_valid = train_idx[pred_times.iloc[train_idx] < test_start]
            yield train_valid, test_idx


def run_ml_backtest_prob(df):
    """
    Trains an XGBoost classifier under Purged K-Fold CV and returns
    out-of-fold predicted probabilities, the final fitted model, and the
    most recent feature row (for live signal generation).

    Returns:
        (prob_df, model, X_last) or None if no valid folds were produced.
        prob_df columns: ['p_sell', 'p_neutral', 'p_buy']
    """
    df['label'] = get_triple_barrier_labels(df['close'], df['vol_gk'])
    df = df.dropna(subset=['label'])

    features = ['close_frac', 'vol_gk', 'rsi', 'bb_pct']
    X = df[features]
    y = df['label'].map({-1: 0, 0: 1, 1: 2})
    t1 = pd.Series(df.index).shift(-5).fillna(df.index[-1])
    t1.index = df.index

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective='multi:softprob', num_class=3, verbosity=0,
        random_state=42
    )

    cv = PurgedKFold(n_splits=5)
    probs = []
    indices = []

    for train_idx, test_idx in cv.split(X, y, t1):
        if len(train_idx) < 100:
            continue
        X_train, y_train = X.iloc[train_idx].copy(), y.iloc[train_idx].copy()
        model.fit(X_train, y_train)
        probs.append(model.predict_proba(X.iloc[test_idx]))
        indices.append(X.iloc[test_idx].index)

    if not probs:
        return None

    prob_df = pd.DataFrame(
        np.concatenate(probs, axis=0),
        index=np.concatenate(indices, axis=0),
        columns=['p_sell', 'p_neutral', 'p_buy']
    ).sort_index()

    return prob_df, model, X.iloc[-1]
