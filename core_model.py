import pandas as pd
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

class CustomerSegmentationModel:
    def __init__(self):
        self.features = ['Income', 'Total_Spend', 'Age', 'Children', 'Recency', 'Frequency']

    def load_data(self, source=None):
        """Loads data from a given URL or file buffer."""
        if source is None:
            source = "https://raw.githubusercontent.com/andhikaw789/Customer-Personality-Analysis/main/marketing_campaign.csv"
        return pd.read_csv(source, sep=None, engine='python')

    def preprocess(self, df_raw):
        """Cleans and engineers features for the dataset."""
        df = df_raw.copy()
        df.dropna(inplace=True)

        # Feature Engineering
        df['Age'] = 2023 - df['Year_Birth']
        df['Total_Spend'] = df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] + \
                            df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds']
        df['Children'] = df['Kidhome'] + df['Teenhome']
        
        # Calculate Frequency (Total number of purchases)
        df['Frequency'] = df['NumWebPurchases'] + df['NumStorePurchases'] + df['NumCatalogPurchases']
        
        return df

    def run_rfm(self, df):
        """Runs Rules-Based RFM (Recency, Frequency, Monetary) Segmentation."""
        
        # R-Score: 4 is best (lowest recency)
        df['R_Score'] = pd.qcut(df['Recency'].rank(method='first'), 4, labels=[4, 3, 2, 1])
        # F-Score: 4 is best (highest frequency)
        df['F_Score'] = pd.qcut(df['Frequency'].rank(method='first'), 4, labels=[1, 2, 3, 4])
        # M-Score: 4 is best (highest spend)
        df['M_Score'] = pd.qcut(df['Total_Spend'].rank(method='first'), 4, labels=[1, 2, 3, 4])
        
        def map_segment(row):
            r, f, m = int(row['R_Score']), int(row['F_Score']), int(row['M_Score'])
            if r >= 3 and f >= 3 and m >= 3:
                return "🏆 Champions"
            elif r >= 3 and (f <= 2 or m <= 2):
                return "👋 Recent / Promising"
            elif r <= 2 and f >= 3 and m >= 3:
                return "⚠️ At Risk (Loyal but inactive)"
            elif r <= 2 and f <= 2 and m <= 2:
                return "💤 Lost / Hibernating"
            else:
                return "🤝 Average Customers"
                
        df['Segment'] = df.apply(map_segment, axis=1)
        return df

    def get_cluster_profiles(self, df):
        """Calculates average characteristics for each RFM segment."""
        profile = df.groupby('Segment')[self.features].mean().reset_index()
        profile['Customer_Count'] = df.groupby('Segment').size().values
        return profile

    def run_kmeans(self, df, n_clusters=4):
        """Runs PCA and K-Means clustering on the dataset."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is not installed. Please install it using 'pip install scikit-learn'.")
            
        df_ml = df.copy()
        
        # Select features for clustering
        X = df_ml[self.features]
        
        # Standardize the data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Dimensionality reduction for 3D visualization
        pca = PCA(n_components=3)
        pca_result = pca.fit_transform(X_scaled)
        
        df_ml['PCA1'] = pca_result[:, 0]
        df_ml['PCA2'] = pca_result[:, 1]
        df_ml['PCA3'] = pca_result[:, 2]
        
        # Run K-Means
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df_ml['Cluster'] = kmeans.fit_predict(X_scaled)
        
        # Convert cluster to string for categorical coloring
        df_ml['Cluster_Label'] = df_ml['Cluster'].apply(lambda c: f"Cluster {c}")
        
        return df_ml
