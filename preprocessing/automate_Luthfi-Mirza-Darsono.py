"""
Pipeline otomatis untuk eksperimen preprocessing dataset tabular.
Gunakan Python 3.12.7 dan mlflow 2.19.0 (untuk konsistensi project).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


# Tahap data loading
def load_raw_data(path: str) -> pd.DataFrame:
    """
    Membaca CSV mentah dan mengembalikan DataFrame.
    Jalur default mengarah ke namadataset_raw/data_raw.csv.
    """
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {data_path}")
    logging.info("Membaca data dari %s", data_path)
    df = pd.read_csv(data_path)
    logging.info("Data shape: %s", df.shape)
    return df


# Tahap preprocessing: imputasi, encoding, scaling, split train-test
def preprocess_data(df: pd.DataFrame, target_col: str = "label") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Membersihkan dan mengubah data:
    - Imputasi missing values (median numerik, modus kategorikal)
    - OneHotEncoder untuk kategorikal
    - StandardScaler untuk numerik
    - train_test_split untuk evaluasi awal
    Mengembalikan (train_df, test_df) yang sudah tergabung kembali dengan kolom target.
    """
    if target_col not in df.columns:
        raise KeyError(f"Kolom target {target_col} tidak ditemukan di data")

    numeric_cols = df.select_dtypes(include=["float", "int"]).columns.drop(target_col)
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns

    logging.info("Kolom numerik: %s", list(numeric_cols))
    logging.info("Kolom kategorikal: %s", list(categorical_cols))

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocess = ColumnTransformer(
        [
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )

    X = df.drop(columns=[target_col])
    y = df[target_col]

    n_classes = y.nunique()
    min_test_size = max(n_classes, 1) / len(df)
    test_size = max(0.2, min(0.4, min_test_size))
    # Stratify hanya jika tiap kelas memiliki setidaknya 2 sampel.
    stratify_param = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify_param,
    )
    logging.info(
        "Split train/test: %s / %s (test_size=%.2f, stratify=%s)",
        X_train.shape,
        X_test.shape,
        test_size,
        stratify_param is not None,
    )

    X_train_processed = preprocess.fit_transform(X_train)
    X_test_processed = preprocess.transform(X_test)
    feature_names = preprocess.get_feature_names_out()

    train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    train_df[target_col] = y_train.reset_index(drop=True)

    test_df = pd.DataFrame(X_test_processed, columns=feature_names)
    test_df[target_col] = y_test.reset_index(drop=True)

    return train_df, test_df


# Tahap penyimpanan output
def save_preprocessed_data(train_df: pd.DataFrame, test_df: pd.DataFrame, output_path: str) -> None:
    """
    Menyimpan data train, test, dan gabungan ke folder output.
    """
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "data_preprocessed_train.csv"
    test_path = output_dir / "data_preprocessed_test.csv"
    full_path = output_dir / "data_preprocessed.csv"

    pd.concat([train_df, test_df], ignore_index=True).to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    logging.info("Selesai simpan: %s", full_path)
    logging.info("Selesai simpan: %s", train_path)
    logging.info("Selesai simpan: %s", test_path)


def parse_args() -> argparse.Namespace:
    """Parser CLI sederhana agar pipeline mudah diotomasi (GitHub Actions/cron)."""
    parser = argparse.ArgumentParser(description="Pipeline preprocessing dataset tabular")
    parser.add_argument(
        "--input_path",
        type=str,
        default="../namadataset_raw/data_raw.csv",
        help="Path ke data mentah (CSV).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./namadataset_preprocessing",
        help="Folder output untuk data terproses.",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default="label",
        help="Nama kolom target.",
    )
    return parser.parse_args()


# Pipeline end-to-end
def run_pipeline() -> None:
    """Menyatukan semua tahap: load -> preprocess -> save."""
    args = parse_args()
    raw_df = load_raw_data(args.input_path)
    train_df, test_df = preprocess_data(raw_df, target_col=args.target_col)
    save_preprocessed_data(train_df, test_df, args.output_dir)


if __name__ == "__main__":
    run_pipeline()
