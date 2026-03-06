import pandas as pd
import numpy as np

class FeatureBuilder:
    """
    Xây dựng các đặc trưng cho dự báo crypto
    """
    def __init__(self):
        pass

    def create_lag_features(self, df, column='Close', lags=[1, 2, 3, 5, 7, 14]):
        """Tạo lag features cho chuỗi thời gian"""
        df_feat = df.copy()
        for lag in lags:
            df_feat[f'{column}_lag_{lag}'] = df_feat[column].shift(lag)
        return df_feat

    def create_rolling_features(self, df, column='Close', windows=[7, 14, 30]):
        """Tạo rolling statistics"""
        df_feat = df.copy()
        for window in windows:
            df_feat[f'{column}_rolling_mean_{window}'] = df_feat[column].rolling(window=window).mean()
            df_feat[f'{column}_rolling_std_{window}'] = df_feat[column].rolling(window=window).std()
            df_feat[f'{column}_rolling_max_{window}'] = df_feat[column].rolling(window=window).max()
            df_feat[f'{column}_rolling_min_{window}'] = df_feat[column].rolling(window=window).min()
        return df_feat

    def create_technical_indicators(self, df):
        """Tạo các chỉ báo kỹ thuật"""
        df_feat = df.copy()

        # Price-based features
        df_feat['High-Low'] = df_feat['High'] - df_feat['Low']
        df_feat['High-Close'] = df_feat['High'] - df_feat['Close']
        df_feat['Low-Close'] = df_feat['Low'] - df_feat['Close']

        # Returns
        df_feat['daily_return'] = df_feat['Close'].pct_change()
        df_feat['log_return'] = np.log(df_feat['Close'] / df_feat['Close'].shift(1))

        # Volatility (20-day)
        df_feat['volatility_20d'] = df_feat['daily_return'].rolling(window=20).std()

        # Volume features
        df_feat['volume_change'] = df_feat['Volume'].pct_change()
        df_feat['volume_ma_7'] = df_feat['Volume'].rolling(window=7).mean()

        # RSI (Relative Strength Index)
        delta = df_feat['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df_feat['rsi_14'] = 100 - (100 / (1 + rs))

        # MACD
        exp1 = df_feat['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df_feat['Close'].ewm(span=26, adjust=False).mean()
        df_feat['macd'] = exp1 - exp2
        df_feat['signal_line'] = df_feat['macd'].ewm(span=9, adjust=False).mean()

        # Bollinger Bands
        df_feat['bb_middle'] = df_feat['Close'].rolling(window=20).mean()
        bb_std = df_feat['Close'].rolling(window=20).std()
        df_feat['bb_upper'] = df_feat['bb_middle'] + (bb_std * 2)
        df_feat['bb_lower'] = df_feat['bb_middle'] - (bb_std * 2)

        return df_feat

    def create_price_regime(self, df, column='Close', thresholds=[0.02, 0.05]):
        """Tạo nhãn cho các chế độ thị trường"""
        df_feat = df.copy()

        # Tính % thay đổi
        df_feat['pct_change'] = df_feat[column].pct_change()

        # Phân loại trạng thái
        conditions = [
            df_feat['pct_change'] > thresholds[1],
            df_feat['pct_change'] > thresholds[0],
            df_feat['pct_change'] > -thresholds[0],
            df_feat['pct_change'] > -thresholds[1],
            df_feat['pct_change'] <= -thresholds[1]
        ]

        choices = ['strong_up', 'up', 'neutral', 'down', 'strong_down']
        df_feat['price_regime'] = np.select(conditions, choices, default='neutral')

        # High volatility regime
        df_feat['high_vol_regime'] = (df_feat['volatility_20d'] > df_feat['volatility_20d'].quantile(0.75)).astype(int)

        return df_feat