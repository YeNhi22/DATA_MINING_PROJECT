# src/data/preprocessor.py

import pandas as pd
import numpy as np

class DataPreprocessor:
    """
    Xử lý dữ liệu: làm sạch, xử lý thiếu, chuẩn hóa
    """
    def __init__(self):
        self.scaler = None

    def clean_data(self, df):
        """Làm sạch dữ liệu"""
        df_clean = df.copy()

        # Chuyển đổi Date sang datetime
        df_clean['Date'] = pd.to_datetime(df_clean['Date'])

        # Sắp xếp theo thời gian
        df_clean = df_clean.sort_values('Date').reset_index(drop=True)

        # Xử lý giá trị thiếu (nếu có)
        numeric_cols = ['High', 'Low', 'Open', 'Close', 'Volume', 'Marketcap']
        for col in numeric_cols:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            # SỬA LỖI Ở ĐÂY: Dùng ffill() thay vì fillna(method='ffill')
            df_clean[col] = df_clean[col].ffill()  # Forward fill - điền giá trị trước đó

        # Loại bỏ duplicate
        df_clean = df_clean.drop_duplicates(subset=['Date'])

        print(f"\n✅ Dữ liệu sau khi làm sạch: {df_clean.shape[0]} dòng, {df_clean.shape[1]} cột")
        return df_clean

    def detect_outliers(self, df, column='Close', threshold=3):
        """Phát hiện outlier bằng Z-score"""
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        outliers = df[z_scores > threshold]
        print(f"\n📊 Số outlier trong {column}: {len(outliers)}/{len(df)} ({len(outliers)/len(df)*100:.2f}%)")
        return outliers