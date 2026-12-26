import numpy as np
import pandas as pd

def calibrate_demand_from_csv(df: pd.DataFrame, price_col: str, qty_col: str, base_price: float) -> dict:
    clean_df = df[[price_col, qty_col]].copy()
    clean_df[price_col] = pd.to_numeric(clean_df[price_col], errors="coerce")
    clean_df[qty_col] = pd.to_numeric(clean_df[qty_col], errors="coerce")
    clean_df = clean_df.dropna()
    clean_df = clean_df[(clean_df[price_col] > 0) & (clean_df[qty_col] >= 0)]
    if len(clean_df) < 5:
        raise ValueError("Data valid terlalu sedikit (minimal 5 baris angka valid).")
    prices = clean_df[price_col].values
    qtys = clean_df[qty_col].values
    x = (prices - base_price) / max(1.0, base_price)
    y = np.log(qtys + 1.0)
    if np.std(x) < 1e-4:
        est_elasticity = 2.0
        est_base_demand = float(np.mean(qtys))
        note = "Harga konstan, elastisitas default 2.0."
    else:
        slope, intercept = np.polyfit(x, y, 1)
        est_elasticity = float(np.clip(-slope, 0.5, 4.0))
        est_base_demand = float(np.clip(np.exp(intercept) - 1.0, 0.5, 20.0))
        note = "Berhasil dikalibrasi dari data historis."
    return {
        "base_demand": round(est_base_demand, 2),
        "elasticity": round(est_elasticity, 2),
        "rows_used": int(len(clean_df)),
        "avg_price": round(float(np.mean(prices)), 2),
        "avg_qty": round(float(np.mean(qtys)), 2),
        "note": note,
    }

def generate_sample_sales_csv(output_path: str = "sample_sales_history.csv", days: int = 60, seed: int = 42):
    rng = np.random.default_rng(seed)
    prices = rng.choice([80.0, 90.0, 100.0, 110.0, 120.0], size=days)
    expected_q = 6.5 * np.exp(-2.2 * ((prices - 100.0) / 100.0))
    qtys = rng.poisson(np.maximum(0.2, expected_q))
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=days, freq="D"), "price": prices, "quantity_sold": qtys})
    df.to_csv(output_path, index=False)
    print(f"Tersimpan: {output_path}")
    return df

if __name__ == "__main__":
    df_sample = generate_sample_sales_csv()
    print("Hasil Kalibrasi:", calibrate_demand_from_csv(df_sample, "price", "quantity_sold", 100.0))
