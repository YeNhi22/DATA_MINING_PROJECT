# scripts/run_pipeline.py
import sys
import os
import yaml
import pandas as pd

# Thêm thư mục gốc vào sys.path để có thể import các module từ src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.features.builder import FeatureBuilder
from src.mining.clustering import ClusteringAnalyzer
from src.mining.association import AssociationRuleMiner
from src.models.forecasting import TimeSeriesForecaster

# Load cấu hình
with open('configs/params.yaml', 'r') as f:
    config = yaml.safe_load(f)

print("="*60)
print("BẮT ĐẦU PIPELINE KHAI PHÁ DỮ LIỆU")
print("="*60)

# 1. Load dữ liệu
print("\n[1] LOAD DỮ LIỆU...")
df_raw = pd.read_csv(config['data']['raw_path'])
loader = DataLoader(df_raw)
df = loader.get_info()

# 2. Tiền xử lý
print("\n[2] TIỀN XỬ LÝ...")
preprocessor = DataPreprocessor()
df_clean = preprocessor.clean_data(df)
outliers = preprocessor.detect_outliers(df_clean, threshold=config['preprocessing']['outlier_threshold'])

# 3. Feature Engineering
print("\n[3] FEATURE ENGINEERING...")
feature_builder = FeatureBuilder()
df_feat = feature_builder.create_lag_features(df_clean, lags=config['features']['lag_features'])
df_feat = feature_builder.create_rolling_features(df_feat, windows=config['features']['rolling_windows'])
df_feat = feature_builder.create_technical_indicators(df_feat)
df_feat = feature_builder.create_price_regime(df_feat, thresholds=config['features']['price_thresholds'])

# Lưu dữ liệu đã xử lý
df_feat.to_csv(config['data']['processed_path'], index=False)
print(f"✅ Đã lưu dữ liệu feature engineering vào {config['data']['processed_path']}")

# 4. Phân cụm
print("\n[4] PHÂN CỤM...")
cluster_analyzer = ClusteringAnalyzer() # Có thể truyền config vào đây
cluster_result, silhouette = cluster_analyzer.perform_clustering(df_feat)

# 5. Luật kết hợp
print("\n[5] KHAI PHÁ LUẬT KẾT HỢP...")
rule_miner = AssociationRuleMiner(
    min_support=config['association']['min_support'],
    min_threshold=config['association']['min_threshold']
)
rules = rule_miner.mine_association_rules(df_feat)

# 6. Dự báo
print("\n[6] DỰ BÁO CHUỖI THỜI GIAN...")
forecaster = TimeSeriesForecaster()
train, test, data = forecaster.prepare_forecast_data(
    df_feat,
    target=config['forecasting']['target_col'],
    test_size=config['forecasting']['test_size']
)
comparison_df, forecast_results = forecaster.compare_models(train, test)

print("\n" + "="*60)
print("✅ PIPELINE HOÀN TẤT")
print("="*60)