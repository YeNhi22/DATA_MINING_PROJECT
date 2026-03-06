import pandas as pd

class DataLoader:
    """
    Load dữ liệu từ file CSV và hiển thị thông tin
    """
    def __init__(self, dataframe):
        self.df = dataframe

    def get_info(self):
        """Hiển thị thông tin cơ bản về dữ liệu"""
        print("\n" + "="*60)
        print("THÔNG TIN DỮ LIỆU")
        print("="*60)

        print("\n📋 5 DÒNG ĐẦU TIÊN:")
        print(self.df.head())

        print("\n📊 THÔNG TIN KIỂU DỮ LIỆU:")
        print(self.df.info())

        print("\n📈 THỐNG KÊ MÔ TẢ:")
        print(self.df.describe())

        print("\n🔍 KIỂM TRA GIÁ TRỊ THIẾU:")
        print(self.df.isnull().sum())

        return self.df
