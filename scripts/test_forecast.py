import sys, os
import yaml, pandas as pd

# ensure project root is on path
project_root = os.path.abspath(os.getcwd())
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.forecasting import TimeSeriesForecaster

if __name__ == '__main__':
    config = yaml.safe_load(open('configs/params.yaml', 'r', encoding='utf-8'))
    df = pd.read_csv(config['data']['processed_path'], parse_dates=['Date'])
    forecaster = TimeSeriesForecaster(
        target_col=config['forecasting']['target_col'],
        test_size=config['forecasting']['test_size'],
        arima_order=config['forecasting']['arima_order']
    )
    train, test, data = forecaster.prepare_forecast_data(df)
    comparison_df, results = forecaster.compare_models(train, test)
    print('\n--- comparison_df ---')
    print(comparison_df)
