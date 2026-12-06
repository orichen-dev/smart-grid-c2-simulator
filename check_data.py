import os
import pandas as pd

from etl_pipeline import clean_raw_load_csv, resolve_csv_path


def inspect_raw_datasets():
    """בדיקה ואיפיון של שני קבצי הדאטה הגולמיים (PJME ו-AEP) לפני ואחרי ניקוי."""
    for filename in ["PJME_hourly.csv", "AEP_hourly.csv"]:
        print("=" * 65)
        print(f"  בדיקת דאטה גולמי: {filename}")
        print("=" * 65)
        try:
            csv_path = resolve_csv_path(filename)
        except FileNotFoundError as exc:
            print(f"שגיאה: {exc}")
            continue

        raw_df = pd.read_csv(csv_path)
        load_col = raw_df.columns[1]
        print(f"נתיב קובץ: {csv_path}")
        print(f"רשומות גולמיות: {len(raw_df):,} | עמודות: {list(raw_df.columns)}")
        print(f"ערכים חסרים בגולמי: {raw_df.isnull().sum().to_dict()}")
        print(f"טווח תאריכים: {raw_df['Datetime'].min()} -> {raw_df['Datetime'].max()}")
        print(f"עומס (MW): Min={raw_df[load_col].min():,.1f}, Mean={raw_df[load_col].mean():,.1f}, Max={raw_df[load_col].max():,.1f}")

        clean_df, audit = clean_raw_load_csv(csv_path, years_window=3)
        print("\n--- סיכום ניקוי (חלון 3 שנים אחרונות) ---")
        print(f"כפילויות שהוסרו: {audit['duplicates_removed']} | שעות חסרות שהושלמו: {audit['missing_hours_imputed']} | חריגים שנקטמו: {audit['outliers_clipped']}")
        print(f"רשומות נקיות: {audit['final_rows']:,} ({audit['date_start']} עד {audit['date_end']})")
        q = clean_df["load_mw"].quantile([0.25, 0.50, 0.75, 0.90, 0.95]).round(1).to_dict()
        print(f"אחוזוני עומס (MW): {q}\n")


if __name__ == "__main__":
    inspect_raw_datasets()
