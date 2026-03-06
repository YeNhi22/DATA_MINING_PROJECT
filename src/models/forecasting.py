# src/models/forecasting.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

class TimeSeriesForecaster:
    """
    Mô hình dự báo chuỗi thời gian
    """
    def __init__(self, target_col='Close', test_size=0.2, arima_order=(5,1,0)):
        """
        Khởi tạo forecaster với các tham số
        
        Args:
            target_col (str): Tên cột cần dự báo
            test_size (float): Tỷ lệ dữ liệu test
            arima_order (tuple or list): Bộ tham số (p,d,q) cho ARIMA
        """
        self.target_col = target_col
        self.test_size = test_size
        # đảm bảo arima_order luôn là tuple để tránh lỗi với statsmodels
        self.arima_order = tuple(arima_order)
        self.models = {}
        self.results = {}

    def prepare_forecast_data(self, df):
        """
        Chuẩn bị dữ liệu cho dự báo

        Lấy ra cột mục tiêu, bỏ bỏ NA và phân chia theo tỷ lệ
        `self.test_size` (nằm trong khoảng (0,1)). Nếu thông số không hợp lệ
        thì sẽ ném ValueError.
        """
        # kiểm tra tham số test_size
        if not (0 < self.test_size < 1):
            raise ValueError(f"test_size phải nằm trong khoảng 0 và 1, nhận được: {self.test_size}")

        # Sử dụng self.target_col thay vì hard-code 'Close'
        data = df[['Date', self.target_col]].copy()
        data = data.set_index('Date')
        data = data.dropna()

        # Sử dụng self.test_size đã được lưu từ __init__
        split_idx = int(len(data) * (1 - self.test_size))
        train = data[:split_idx]
        test = data[split_idx:]

        print(f"\n📊 Train size: {len(train)} ngày")
        print(f"📊 Test size: {len(test)} ngày")
        print(f"📅 Train từ: {train.index[0].date()} đến {train.index[-1].date()}")
        print(f"📅 Test từ: {test.index[0].date()} đến {test.index[-1].date()}")

        return train, test, data

    def baseline_models(self, train, test):
        """
        Các mô hình baseline
        """
        results = {}

        # 1. Naive forecast
        naive_pred = test.copy()
        naive_pred.iloc[0] = train.iloc[-1].values[0]
        for i in range(1, len(naive_pred)):
            naive_pred.iloc[i] = test.iloc[i-1].values[0]

        naive_mae = mean_absolute_error(test, naive_pred)
        naive_rmse = np.sqrt(mean_squared_error(test, naive_pred))
        results['Naive'] = {'MAE': naive_mae, 'RMSE': naive_rmse, 'predictions': naive_pred}

        # 2. Moving Average (window=7)
        window = 7
        train_ma = train.rolling(window=window).mean()
        ma_pred = test.copy()
        for i in range(len(ma_pred)):
            if len(train_ma) > 0:
                ma_pred.iloc[i] = train_ma.iloc[-1].values[0]
            train_ma = pd.concat([train_ma, test.iloc[[i]]])

        ma_mae = mean_absolute_error(test, ma_pred)
        ma_rmse = np.sqrt(mean_squared_error(test, ma_pred))
        results['Moving_Average'] = {'MAE': ma_mae, 'RMSE': ma_rmse, 'predictions': ma_pred}

        return results

    def arima_model(self, train, test):
        """
        Mô hình ARIMA
        """
        try:
            # Sử dụng self.arima_order
            model = ARIMA(train, order=self.arima_order)
            model_fit = model.fit()

            forecast = model_fit.forecast(steps=len(test))

            mae = mean_absolute_error(test, forecast)
            rmse = np.sqrt(mean_squared_error(test, forecast))

            print(f"✓ ARIMA: MAE={mae:.4f}, RMSE={rmse:.4f}")
            return {'MAE': mae, 'RMSE': rmse, 'predictions': forecast, 'model': model_fit}
        except Exception as e:
            print(f"❌ ARIMA error: {e}")
            return None

    def prophet_model(self, train, test):
        """
        Mô hình Prophet
        """
        try:
            train_prophet = train.reset_index()
            train_prophet.columns = ['ds', 'y']

            model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
            model.fit(train_prophet)

            future = model.make_future_dataframe(periods=len(test))
            forecast = model.predict(future)

            forecast_test = forecast.tail(len(test))['yhat'].values

            mae = mean_absolute_error(test, forecast_test)
            rmse = np.sqrt(mean_squared_error(test, forecast_test))

            print(f"✓ Prophet: MAE={mae:.4f}, RMSE={rmse:.4f}")
            return {'MAE': mae, 'RMSE': rmse, 'predictions': forecast_test, 'model': model, 'forecast': forecast}
        except Exception as e:
            print(f"❌ Prophet error: {e}")
            return None

    def compare_models(self, train, test):
        """
        So sánh các mô hình
        """
        print("\n" + "="*60)
        print("SO SÁNH CÁC MÔ HÌNH DỰ BÁO")
        print("="*60)

        # Baseline
        baseline_results = self.baseline_models(train, test)
        print("\n📊 Baseline Models:")
        for name, metrics in baseline_results.items():
            print(f"  {name}: MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")

        # ARIMA
        arima_results = self.arima_model(train, test)
        if arima_results:
            baseline_results['ARIMA'] = arima_results

        # Prophet
        prophet_results = self.prophet_model(train, test)
        if prophet_results:
            baseline_results['Prophet'] = prophet_results

        # Tạo bảng so sánh
        comparison_df = pd.DataFrame({
            name: {'MAE': metrics['MAE'], 'RMSE': metrics['RMSE']}
            for name, metrics in baseline_results.items()
        }).T

        print("\n📈 BẢNG SO SÁNH CÁC MÔ HÌNH:")
        print(comparison_df)

        # Vẽ biểu đồ so sánh
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # MAE comparison
        axes[0].bar(comparison_df.index, comparison_df['MAE'].values)
        axes[0].set_xlabel('Model')
        axes[0].set_ylabel('MAE')
        axes[0].set_title('So sánh MAE giữa các mô hình')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3)

        # RMSE comparison
        axes[1].bar(comparison_df.index, comparison_df['RMSE'].values)
        axes[1].set_xlabel('Model')
        axes[1].set_ylabel('RMSE')
        axes[1].set_title('So sánh RMSE giữa các mô hình')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        # Vẽ dự báo
        plt.figure(figsize=(15, 6))
        plt.plot(train.index, train.values, label='Train', color='blue', linewidth=2)
        plt.plot(test.index, test.values, label='Actual Test', color='green', linewidth=2)

        colors = ['red', 'orange', 'purple', 'brown']
        for i, (name, metrics) in enumerate(baseline_results.items()):
            if i < len(colors) and 'predictions' in metrics:
                plt.plot(test.index, metrics['predictions'],
                        label=f'{name} Forecast', color=colors[i], linestyle='--', linewidth=1.5)

        plt.xlabel('Date')
        plt.ylabel('Price (USD)')
        plt.title('So sánh dự báo giữa các mô hình')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

        return comparison_df, baseline_results