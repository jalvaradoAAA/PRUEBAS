import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)
FEATURE_COLUMNS = ['ret', 'ma5', 'ma21', 'vol21', 'mom7', 'momentum']


def featurize(df):
    df = df.copy()
    df = df.sort_values('Date').reset_index(drop=True)
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df = df.dropna(subset=['Close']).reset_index(drop=True)
    df['ret'] = df['Close'].pct_change()
    df['ma5'] = df['Close'].rolling(5).mean()
    df['ma21'] = df['Close'].rolling(21).mean()
    df['vol21'] = df['ret'].rolling(21).std()
    df['mom7'] = df['Close'] / df['Close'].shift(7) - 1
    df['momentum'] = df['Close'].rolling(5).mean() / df['Close'].rolling(21).mean() - 1
    df['next_day_up'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.dropna().iloc[:-1].copy()
    X = df[FEATURE_COLUMNS]
    y = df['next_day_up'].astype(int)
    return X, y, df


def train_for_symbol(symbol):
    path = DATA_DIR / f'{symbol}.csv'
    if not path.exists():
        print(f'Data for {symbol} not found: {path}')
        return None

    df = pd.read_csv(path, parse_dates=['Date'])
    X, y, feat_df = featurize(df)
    if len(X) < 100:
        print(f'Not enough data for {symbol} ({len(X)} rows)')
        return None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    clf = RandomForestClassifier(n_estimators=120, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prob_up = float(clf.predict_proba(X.iloc[[-1]])[0][1])

    model_path = MODEL_DIR / f'model_{symbol}.joblib'
    joblib.dump({'model': clf, 'features': FEATURE_COLUMNS}, model_path)

    feat_df['pred_prob_up'] = np.nan
    feat_df.loc[X.index, 'pred_prob_up'] = clf.predict_proba(X)[:, 1]
    feat_df['volatility_spike'] = feat_df['vol21'] > feat_df['vol21'].rolling(63).quantile(0.9)
    feat_df['sharp_up'] = feat_df['ret'] > (feat_df['ret'].rolling(21).quantile(0.75) + feat_df['ret'].rolling(21).std() * 1.5)
    feat_df['sharp_down'] = feat_df['ret'] < (feat_df['ret'].rolling(21).quantile(0.25) - feat_df['ret'].rolling(21).std() * 1.5)
    feat_df['ret_sign'] = np.sign(feat_df['ret'])
    feat_df['sign_change'] = feat_df['ret_sign'].ne(feat_df['ret_sign'].shift(1))
    feat_df['inflection'] = feat_df['sign_change'] & (feat_df['volatility_spike'] | feat_df['sharp_up'] | feat_df['sharp_down'])
    feat_df['signal'] = np.select([feat_df['pred_prob_up'] >= 0.6, feat_df['pred_prob_up'] <= 0.4], ['subida', 'bajada'], default='neutral')

    out_pred = DATA_DIR / f'{symbol}_predictions.csv'
    feat_df.to_csv(out_pred, index=False)

    print(f'Trained {symbol} acc={acc:.3f} prob_up={prob_up:.3f} saved model to {model_path}')
    return {'symbol': symbol, 'acc': float(acc), 'prob_up': prob_up, 'model': str(model_path), 'predictions': str(out_pred)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Entrena modelos para los instrumentos descargados')
    parser.add_argument('--symbols', nargs='*', help='Símbolos específicos a entrenar')
    args = parser.parse_args()

    if args.symbols:
        symbols = args.symbols
    else:
        symbols = [f.split('.csv')[0] for f in os.listdir(DATA_DIR) if f.endswith('.csv') and '_' not in f]

    results = []
    for symbol in symbols:
        result = train_for_symbol(symbol)
        if result is not None:
            results.append(result)

    if results:
        pd.DataFrame(results).to_csv(DATA_DIR / 'train_summary.csv', index=False)
