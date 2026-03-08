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

📁 **configs/** - cấu hình và tham số  
  └── 📄 params.yaml  

📁 **data/** - bộ dữ liệu gốc và đã xử lý  
  ├── 📁 raw/  
  └── 📁 processed/  

📁 **dataraw/** - nơi lưu dữ liệu thu thập thô  

📁 **notebooks/** - các notebook phân tích theo bước  
  ├── 📓 01_eda.ipynb - Phân tích khám phá dữ liệu  
  ├── 📓 02_preprocess_feature.ipynb - Tiền xử lý và tạo đặc trưng  
  ├── 📓 03_clustering.ipynb - Phân cụm thị trường  
  ├── 📓 04_association_rules.ipynb - Khai phá luật kết hợp  
  └── 📓 05_forecasting_evaluation.ipynb - Dự báo và đánh giá  

📁 **outputs/** - kết quả, hình vẽ, báo cáo  
  ├── 📁 figures/ - Biểu đồ  
  ├── 📁 tables/ - Bảng kết quả  
  └── 📁 reports/ - Báo cáo cuối cùng  

📁 **scripts/** - kịch bản tiện ích  
  ├── 🐍 run_pipeline.py - Chạy toàn bộ pipeline  
  └── 🐍 run_papermill.py - Chạy tất cả notebooks  

📁 **src/** - mã nguồn chính  
  ├── 📁 data/ - loader, preprocessor  
  │   ├── 🐍 __init__.py  
  │   ├── 🐍 loader.py  
  │   └── 🐍 preprocessor.py  
  ├── 📁 evaluation/ - đánh giá mô hình  
  │   ├── 🐍 __init__.py  
  │   └── 🐍 metrics.py  
  ├── 📁 features/ - xây dựng đặc trưng  
  │   ├── 🐍 __init__.py  
  │   └── 🐍 builder.py  
  ├── 📁 mining/ - clustering & association  
  │   ├── 🐍 __init__.py  
  │   ├── 🐍 clustering.py  
  │   └── 🐍 association.py  
  ├── 📁 models/ - forecasting, …  
  │   ├── 🐍 __init__.py  
  │   └── 🐍 forecasting.py  
  └── 📁 visualization/ - hàm vẽ  
      ├── 🐍 __init__.py  
      └── 🐍 plotter.py  


📄 **requirements.txt** - thư viện cần cài  
📄 **.gitignore** - các file không cần commit  
📄 **README.md** - bạn đang đọc đây!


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
