import argparse
import os
from pathlib import Path

import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = BASE_DIR / 'instrumentos_chile.csv'
OUT_DIR = BASE_DIR / 'data'
SUFFIXES = ['.SN', '.SCL', '.CL', '.SA', '']

os.makedirs(OUT_DIR, exist_ok=True)


def try_download(ticker):
    try:
        t = yf.Ticker(ticker)
        df = t.history(period='5y', auto_adjust=False)
        if df is None or df.empty:
            return None
        df = df.reset_index()
        return df
    except Exception:
        return None


def download_symbol(symbol, row=None):
    yahoo_override = None
    if row is not None and 'yahoo_ticker' in row:
        yahoo_override = row.get('yahoo_ticker')

    if pd.notna(yahoo_override) and str(yahoo_override).strip():
        df = try_download(str(yahoo_override).strip())
        ticker_used = str(yahoo_override).strip()
        return df, ticker_used

    ticker_used = None
    for suffix in SUFFIXES:
        candidate = symbol + suffix
        df = try_download(candidate)
        if df is not None:
            ticker_used = candidate
            break
    return df, ticker_used


def main():
    parser = argparse.ArgumentParser(description='Descarga históricos de precios para los instrumentos del IPSA')
    parser.add_argument('--symbols', nargs='*', help='Símbolos específicos a descargar')
    args = parser.parse_args()

    instruments = pd.read_csv(CSV_PATH)
    if args.symbols:
        instruments = instruments[instruments['symbol'].isin(args.symbols)]

    summary = []
    for _, row in instruments.iterrows():
        symbol = str(row['symbol']).strip()
        df, ticker_used = download_symbol(symbol, row)
        if df is not None:
            out_path = OUT_DIR / f"{symbol}.csv"
            df.to_csv(out_path, index=False)
            summary.append((symbol, ticker_used, str(out_path), len(df)))
            print(f"Saved {symbol} from {ticker_used} rows={len(df)}")
        else:
            summary.append((symbol, None, None, 0))
            print(f"Failed to download {symbol}")

    summary_df = pd.DataFrame(summary, columns=['symbol', 'yahoo_ticker', 'file', 'rows'])
    summary_df.to_csv(OUT_DIR / 'download_summary.csv', index=False)


if __name__ == '__main__':
    main()
