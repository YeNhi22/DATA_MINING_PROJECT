import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

class AssociationRuleMiner:
    """
    Khai phá luật kết hợp cho các trạng thái thị trường
    """
    def __init__(self, min_support=0.1, min_threshold=1.0):
        self.min_support = min_support
        self.min_threshold = min_threshold

    def prepare_transactions(self, df):
        """Chuẩn bị dữ liệu cho Apriori"""
        transactions = []

        # Lấy mẫu các ngày (để tránh quá nhiều)
        df_cleaned_for_sampling = df.dropna()
        sample_size = min(300, len(df_cleaned_for_sampling))

        if sample_size == 0:
            print("Không có dữ liệu đủ điều kiện để tạo transactions.")
            return []

        sample_df = df_cleaned_for_sampling.sample(sample_size, random_state=42)

        for idx, row in sample_df.iterrows():
            transaction = []

            # Thêm regime
            if 'price_regime' in row and pd.notna(row['price_regime']):
                transaction.append(f"REGIME_{row['price_regime']}")

            # Thêm volatility regime
            if 'high_vol_regime' in row and row['high_vol_regime'] == 1:
                transaction.append("HIGH_VOL")

            # Thêm RSI regime
            if 'rsi_14' in row and pd.notna(row['rsi_14']):
                if row['rsi_14'] > 70:
                    transaction.append("RSI_OVERBOUGHT")
                elif row['rsi_14'] < 30:
                    transaction.append("RSI_OVERSOLD")

            # Thêm trend
            if 'macd' in row and 'signal_line' in row:
                if pd.notna(row['macd']) and pd.notna(row['signal_line']):
                    if row['macd'] > row['signal_line']:
                        transaction.append("MACD_BULLISH")
                    else:
                        transaction.append("MACD_BEARISH")

            if transaction:
                transactions.append(transaction)

        return transactions

    def mine_association_rules(self, df):
        """Khai phá luật kết hợp"""
        # Chuẩn bị transactions
        transactions = self.prepare_transactions(df)

        if len(transactions) == 0:
            print("❌ Không đủ transactions để khai phá luật")
            return None

        print(f"Số lượng transactions: {len(transactions)}")

        # Mã hóa transactions
        te = TransactionEncoder()
        te_ary = te.fit(transactions).transform(transactions)
        df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

        print(f"Số lượng items: {len(te.columns_)}")

        # Tìm frequent itemsets
        frequent_itemsets = apriori(df_encoded,
                                    min_support=self.min_support,
                                    use_colnames=True)

        if len(frequent_itemsets) == 0:
            print("❌ Không tìm thấy frequent itemsets")
            return None

        print(f"Số frequent itemsets: {len(frequent_itemsets)}")

        # Tìm association rules
        rules = association_rules(frequent_itemsets,
                                  metric="lift",
                                  min_threshold=self.min_threshold)

        if len(rules) == 0:
            print("❌ Không tìm thấy association rules")
            return None

        # Sắp xếp theo lift
        rules = rules.sort_values('lift', ascending=False)

        print(f"\n✅ Tìm thấy {len(rules)} luật kết hợp")
        return rules