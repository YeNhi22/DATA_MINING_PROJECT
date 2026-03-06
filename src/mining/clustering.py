# src/mining/clustering.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

class ClusteringAnalyzer:
    """
    Phân cụm theo đặc trưng
    """
    def __init__(self, n_clusters_range=[2,3,4,5], feature_cols=None, random_state=42):
        """
        Khởi tạo analyzer với các tham số cấu hình
        
        Args:
            n_clusters_range: Danh sách số cụm cần thử
            feature_cols: Danh sách các cột dùng để phân cụm
            random_state: Seed cho reproducibility
        """
        self.n_clusters_range = n_clusters_range
        self.feature_cols = feature_cols or ['daily_return', 'volatility_20d', 'volume_change', 'High-Low']
        self.random_state = random_state
        self.kmeans = None
        self.scaler = StandardScaler()
        self.optimal_k = None

    def prepare_clustering_data(self, df):
        """
        Chuẩn bị dữ liệu cho phân cụm
        """
        # Chọn các đặc trưng cho phân cụm
        available_features = [f for f in self.feature_cols if f in df.columns]
        
        if not available_features:
            print("❌ Không tìm thấy cột nào trong feature_cols!")
            return None
            
        cluster_df = df[available_features].dropna()
        print(f"✅ Sử dụng các đặc trưng: {available_features}")
        print(f"✅ Số lượng mẫu sau khi dropna: {len(cluster_df)}")
        return cluster_df

    def find_optimal_k(self, cluster_scaled):
        """
        Tìm số cụm tối ưu bằng phương pháp Elbow và Silhouette
        """
        inertias = []
        silhouette_scores = []

        for k in self.n_clusters_range:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            kmeans.fit(cluster_scaled)
            inertias.append(kmeans.inertia_)
            
            if k > 1:  # Silhouette chỉ tính được khi k > 1
                score = silhouette_score(cluster_scaled, kmeans.labels_)
                silhouette_scores.append(score)
            else:
                silhouette_scores.append(-1)  # Placeholder cho k=1

        # Vẽ biểu đồ Elbow
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(list(self.n_clusters_range), inertias, 'bo-')
        ax1.set_xlabel('Số cụm (k)')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Phương pháp Elbow để chọn k')
        ax1.grid(True)

        ax2.plot(list(self.n_clusters_range), silhouette_scores, 'ro-')
        ax2.set_xlabel('Số cụm (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Score theo số cụm')
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

        # Chọn số cụm tối ưu (bỏ qua k=1 nếu có)
        valid_scores = [s for s in silhouette_scores if s > -1]
        if valid_scores:
            max_score_idx = np.argmax(valid_scores)
            self.optimal_k = list(self.n_clusters_range)[max_score_idx + (1 if self.n_clusters_range[0] == 1 else 0)]
            print(f"\n✅ Số cụm tối ưu: {self.optimal_k} (Silhouette Score = {max(valid_scores):.4f})")
        else:
            self.optimal_k = 3  # Default nếu không tính được silhouette
            print(f"\n⚠️ Không tính được silhouette, dùng mặc định k={self.optimal_k}")

        return self.optimal_k

    def perform_clustering(self, df):
        """
        Thực hiện phân cụm K-means
        
        Args:
            df: DataFrame đầu vào đã có các đặc trưng cần thiết
            
        Returns:
            result_df: DataFrame kết quả với nhãn cluster
            silhouette_avg: Silhouette score cuối cùng
        """
        print("\n" + "="*60)
        print("BẮT ĐẦU PHÂN CỤM DỮ LIỆU")
        print("="*60)
        
        # Chuẩn bị dữ liệu
        cluster_df = self.prepare_clustering_data(df)

        if cluster_df is None or len(cluster_df) == 0:
            print("❌ Không đủ dữ liệu để phân cụm")
            return None, None

        # Chuẩn hóa
        cluster_scaled = self.scaler.fit_transform(cluster_df)

        # Tìm số cụm tối ưu
        self.find_optimal_k(cluster_scaled)

        # Áp dụng K-means với số cụm tối ưu
        self.kmeans = KMeans(n_clusters=self.optimal_k, random_state=self.random_state, n_init=10)
        clusters = self.kmeans.fit_predict(cluster_scaled)

        # Đánh giá
        silhouette_avg = silhouette_score(cluster_scaled, clusters)
        print(f"✅ Silhouette Score cuối cùng: {silhouette_avg:.4f}")

        # Thêm nhãn cluster vào dataframe
        result_df = cluster_df.copy()
        result_df['Cluster'] = clusters

        return result_df, silhouette_avg

    def profile_clusters(self, cluster_df):
        """
        Profiling các cụm
        
        Args:
            cluster_df: DataFrame có cột 'Cluster'
            
        Returns:
            cluster_names: Dictionary mapping cluster -> tên mô tả
        """
        profile = cluster_df.groupby('Cluster').agg(['mean', 'std', 'count'])
        print("\n" + "="*60)
        print("PROFILING CÁC CỤM")
        print("="*60)
        print(profile)

        # Đặt tên cho cụm
        cluster_names = {}
        for cluster in sorted(cluster_df['Cluster'].unique()):
            cluster_data = cluster_df[cluster_df['Cluster'] == cluster]
            mean_return = cluster_data['daily_return'].mean() if 'daily_return' in cluster_data.columns else 0
            mean_vol = cluster_data['volatility_20d'].mean() if 'volatility_20d' in cluster_data.columns else 0

            if mean_return > 0.01 and mean_vol > 0.05:
                name = "📈 Tăng mạnh - Rủi ro cao"
            elif mean_return > 0 and mean_vol < 0.05:
                name = "📊 Tăng nhẹ - Ổn định"
            elif mean_return < -0.01 and mean_vol > 0.05:
                name = "📉 Giảm mạnh - Rủi ro cao"
            else:
                name = "⚖️ Đi ngang - Biến động thấp"

            cluster_names[cluster] = name
            print(f"\n🔹 Cụm {cluster}: {name}")
            print(f"   • Số lượng: {len(cluster_data)} ngày")
            if 'daily_return' in cluster_data.columns:
                print(f"   • Return TB: {mean_return*100:.4f}%")
            if 'volatility_20d' in cluster_data.columns:
                print(f"   • Volatility TB: {mean_vol:.4f}")

        return cluster_names

    def visualize_clusters(self, cluster_df):
        """
        Vẽ biểu đồ phân cụm
        
        Args:
            cluster_df: DataFrame có cột 'Cluster' và các cột đặc trưng
        """
        if 'daily_return' in cluster_df.columns and 'volatility_20d' in cluster_df.columns:
            plt.figure(figsize=(12, 8))
            scatter = plt.scatter(cluster_df['daily_return'] * 100,
                                 cluster_df['volatility_20d'],
                                 c=cluster_df['Cluster'],
                                 cmap='viridis',
                                 s=50, alpha=0.6)
            plt.colorbar(scatter, label='Cluster')
            plt.xlabel('Daily Return (%)')
            plt.ylabel('Volatility (20-day)')
            plt.title('Phân cụm theo Return và Volatility')
            plt.grid(True, alpha=0.3)
            plt.show()
        else:
            print("⚠️ Không thể vẽ biểu đồ: thiếu cột daily_return hoặc volatility_20d")