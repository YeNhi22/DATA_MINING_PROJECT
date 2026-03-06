# Phân Tích và Dự Báo Giá Coin AAVE - Khai Phá Dữ Liệu

## 👥 Thành viên nhóm 14
- **Nguyễn Minh Sơn** - MSV: 1771020599
- **Trần Hậu Huân** - MSV: 1771020311
- **Nguyễn Huy Hoàng** - MSV: 1771020304

---

## 📋 Giới thiệu dự án

Dự án này thực hiện phân tích và khai phá dữ liệu giá coin **AAVE** (một trong những token DeFi hàng đầu) sử dụng các kỹ thuật khai phá dữ liệu đã học, bao gồm:

- **Phân tích khám phá dữ liệu (EDA)**: Hiểu rõ đặc tính và xu hướng của dữ liệu
- **Phân cụm (Clustering)**: Phân loại các giai đoạn thị trường dựa trên biến động và lợi nhuận
- **Khai phá luật kết hợp (Association Rules)**: Tìm mối quan hệ giữa các chỉ báo kỹ thuật
- **Dự báo chuỗi thời gian (Time Series Forecasting)**: Dự đoán giá AAVE với nhiều mô hình khác nhau (Naive, Moving Average, ARIMA, Prophet)

## 📥 Dữ liệu

Dự án sử dụng bộ dữ liệu **AAVE Cryptocurrency Historical Data** từ Kaggle.

- **Link tải dữ liệu:** [Kaggle: AAVE Price Data](https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory)
- **Tên file:** `coin_Aave.csv`
- **Hướng dẫn:** 
  1. Tải file từ link trên
  2. Đặt file vào thư mục `data/raw/`
  3. Chạy pipeline

---

## 📁 Cấu trúc thư mục
DATA_MINING_PROJECT/
│
├── 📂 configs/ # Thư mục chứa cấu hình
│ └── params.yaml # Tất cả tham số của dự án
│
├── 📂 data/ # Dữ liệu
│ ├── 📂 raw/ # Dữ liệu gốc (coin_Aave.csv)
│ └── 📂 processed/ # Dữ liệu sau tiền xử lý
│
├── 📂 notebooks/ # Jupyter notebooks cho báo cáo
│ ├── 01_eda.ipynb # Phân tích khám phá dữ liệu
│ ├── 02_preprocess_feature.ipynb # Tiền xử lý và tạo đặc trưng
│ ├── 03_clustering.ipynb # Phân cụm thị trường
│ ├── 04_association_rules.ipynb # Khai phá luật kết hợp
│ └── 05_forecasting_evaluation.ipynb # Dự báo và đánh giá
│
├── 📂 src/ # Mã nguồn chính (modules)
│ ├── 📂 data/
│ │ ├── init.py
│ │ ├── loader.py # Load dữ liệu
│ │ └── preprocessor.py # Tiền xử lý
│ ├── 📂 features/
│ │ ├── init.py
│ │ └── builder.py # Xây dựng đặc trưng
│ ├── 📂 mining/
│ │ ├── init.py
│ │ ├── clustering.py # Phân cụm
│ │ └── association.py # Luật kết hợp
│ ├── 📂 models/
│ │ ├── init.py
│ │ └── forecasting.py # Dự báo chuỗi thời gian
│ └── 📂 evaluation/
│ ├── init.py
│ └── metrics.py # (Tùy chọn) Các hàm đánh giá
│
├── 📂 scripts/ # Scripts tự động hóa
│ ├── run_pipeline.py # Chạy toàn bộ pipeline
│ └── run_papermill.py # Chạy tất cả notebooks
│
├── 📂 outputs/ # Kết quả đầu ra
│ ├── 📂 figures/ # Biểu đồ
│ ├── 📂 tables/ # Bảng kết quả
│ └── 📂 reports/ # Báo cáo cuối cùng
│
├── requirements.txt # Các thư viện cần thiết
├── .gitignore # Các file không cần commit
└── README.md # Bạn đang đọc đây!


---

## ⚙️ Hướng dẫn cài đặt

### Yêu cầu hệ thống
- Python 3.8 trở lên
- pip (Python package installer)
- Git

### Các bước cài đặt

```bash
# 1. Clone repository
git clone https://github.com/your-username/DATA_MINING_PROJECT.git

# 2. Di chuyển vào thư mục dự án
cd DATA_MINING_PROJECT

# 3. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
