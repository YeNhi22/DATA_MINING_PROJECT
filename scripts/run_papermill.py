# scripts/run_papermill.py
import papermill as pm
import os

# Đảm bảo thư mục outputs tồn tại
os.makedirs('outputs/notebooks', exist_ok=True)

notebooks = [
    '01_eda',
    '02_preprocess_feature',
    '03_clustering',
    '04_association_rules',
    '05_forecasting_evaluation'
]

for nb in notebooks:
    print(f"Đang chạy notebook: {nb}.ipynb...")
    pm.execute_notebook(
        f'notebooks/{nb}.ipynb',
        f'outputs/notebooks/{nb}_output.ipynb',
        kernel_name='python3'  # Tên kernel của bạn
    )
print("✅ Đã chạy xong tất cả notebooks.")