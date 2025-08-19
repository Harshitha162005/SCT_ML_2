import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class CustomerSegmentation:
    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.pca = PCA(n_components=2)
        
    def load_sample_data(self):
        """Generate sample customer purchase history data"""
        np.random.seed(42)
        n_customers = 1000
        
        # Create synthetic customer data
        data = {
            'CustomerID': range(1, n_customers + 1),
            'Recency': np.random.exponential(30, n_customers),  # Days since last purchase
            'Frequency': np.random.poisson(5, n_customers) + 1,  # Number of purchases
            'Monetary': np.random.lognormal(3, 1.5, n_customers),  # Total amount spent
            'AvgOrderValue': np.random.lognormal(2.5, 0.8, n_customers),  # Average order value
            'ProductCategories': np.random.randint(1, 10, n_customers),  # Unique categories purchased
            'Returns': np.random.poisson(1, n_customers),  # Number of returns
            'DiscountUsage': np.random.uniform(0, 1, n_customers)  # Discount usage ratio
        }
        
        df = pd.DataFrame(data)
        
        # Add some correlation structure
        df.loc[df['Frequency'] > 7, 'Monetary'] *= 1.5
        df.loc[df['Recency'] < 7, 'Frequency'] += 2
        df.loc[df['Monetary'] > 50, 'AvgOrderValue'] *= 1.3
        
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data for clustering"""
        # Select features for clustering
        features = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 
                   'ProductCategories', 'Returns', 'DiscountUsage']
        
        X = df[features].copy()
        
        # Handle any missing values
        X = X.fillna(X.mean())
        
        # Scale the features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, features
    
    def find_optimal_clusters(self, X_scaled, max_k=10):
        """Find optimal number of clusters using elbow method"""
        inertias = []
        k_range = range(1, max_k + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
        
        # Plot elbow curve
        plt.figure(figsize=(10, 6))
        plt.plot(k_range, inertias, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method for Optimal k')
        plt.grid(True)
        plt.savefig('elbow_method.png')
        plt.close()
        
        return inertias
    
    def perform_clustering(self, X_scaled):
        """Perform K-means clustering"""
        self.kmeans.fit(X_scaled)
        return self.kmeans.labels_
    
    def analyze_clusters(self, df, labels, features):
        """Analyze the characteristics of each cluster"""
        df_clustered = df.copy()
        df_clustered['Cluster'] = labels
        
        # Calculate cluster statistics
        cluster_summary = df_clustered.groupby('Cluster')[features].agg([
            'mean', 'std', 'count'
        ]).round(2)
        
        # Create cluster profiles
        cluster_profiles = {}
        for cluster in range(self.n_clusters):
            cluster_data = df_clustered[df_clustered['Cluster'] == cluster]
            profile = {
                'size': len(cluster_data),
                'percentage': round(len(cluster_data) / len(df) * 100, 2),
                'characteristics': cluster_data[features].mean().to_dict()
            }
            cluster_profiles[cluster] = profile
        
        return df_clustered, cluster_summary, cluster_profiles
    
    def visualize_clusters(self, X_scaled, labels, df):
        """Visualize clusters using PCA"""
        # Reduce dimensions for visualization
        X_pca = self.pca.fit_transform(X_scaled)
        
        # Create scatter plot
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], 
                            c=labels, cmap='viridis', alpha=0.6)
        plt.colorbar(scatter)
        plt.xlabel('First Principal Component')
        plt.ylabel('Second Principal Component')
        plt.title('Customer Segments Visualization')
        plt.grid(True, alpha=0.3)
        plt.savefig('cluster_visualization.png')
        plt.close()
        
        # Create cluster profiles visualization
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        features = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 
                   'ProductCategories', 'Returns', 'DiscountUsage']
        
        for idx, feature in enumerate(features):
            if idx < len(axes):
                df.boxplot(column=feature, by='Cluster', ax=axes[idx])
                axes[idx].set_title(f'{feature} by Cluster')
                axes[idx].set_xlabel('Cluster')
        
        plt.tight_layout()
        plt.savefig('cluster_profiles.png')
        plt.close()
    
    def generate_recommendations(self, cluster_profiles):
        """Generate business recommendations for each cluster"""
        recommendations = {}
        
        for cluster, profile in cluster_profiles.items():
            char = profile['characteristics']
            
            if char['Frequency'] > 5 and char['Monetary'] > 100:
                recommendations[cluster] = {
                    'segment': 'VIP Customers',
                    'strategy': 'Exclusive offers, loyalty rewards, premium service'
                }
            elif char['Frequency'] > 3 and char['Recency'] < 15:
                recommendations[cluster] = {
                    'segment': 'Regular Customers',
                    'strategy': 'Retention campaigns, personalized offers'
                }
            elif char['Recency'] > 30 and char['Frequency'] < 2:
                recommendations[cluster] = {
                    'segment': 'At-Risk Customers',
                    'strategy': 'Win-back campaigns, special discounts'
                }
            elif char['Monetary'] < 50 and char['Frequency'] < 2:
                recommendations[cluster] = {
                    'segment': 'Low-Value Customers',
                    'strategy': 'Engagement campaigns, product recommendations'
                }
            else:
                recommendations[cluster] = {
                    'segment': f'Cluster {cluster}',
                    'strategy': 'Analyze further for targeted campaigns'
                }
        
        return recommendations
    
    def run_analysis(self):
        """Run complete customer segmentation analysis"""
        print("Loading customer data...")
        df = self.load_sample_data()
        
        print("Preprocessing data...")
        X_scaled, features = self.preprocess_data(df)
        
        print("Finding optimal clusters...")
        inertias = self.find_optimal_clusters(X_scaled)
        
        print("Performing clustering...")
        labels = self.perform_clustering(X_scaled)
        
        print("Analyzing clusters...")
        df_clustered, cluster_summary, cluster_profiles = self.analyze_clusters(
            df, labels, features
        )
        
        print("Visualizing results...")
        self.visualize_clusters(X_scaled, labels, df_clustered)
        
        print("Generating recommendations...")
        recommendations = self.generate_recommendations(cluster_profiles)
        
        # Save results
        df_clustered.to_csv('segmented_customers.csv', index=False)
        
        return {
            'data': df_clustered,
            'summary': cluster_summary,
            'profiles': cluster_profiles,
            'recommendations': recommendations,
            'inertias': inertias
        }

def main():
    print("=" * 60)
    print("CUSTOMER SEGMENTATION WITH K-MEANS CLUSTERING")
    print("=" * 60)
    
    # Run segmentation
    segmenter = CustomerSegmentation(n_clusters=4)
    results = segmenter.run_analysis()
    
    # Display results
    print("\n" + "=" * 60)
    print("CLUSTER ANALYSIS RESULTS")
    print("=" * 60)
    
    for cluster, profile in results['profiles'].items():
        print(f"\nCluster {cluster}:")
        print(f"  Size: {profile['size']} customers ({profile['percentage']}%)")
        print(f"  Key Characteristics:")
        for feature, value in profile['characteristics'].items():
            print(f"    {feature}: {value:.2f}")
    
    print("\n" + "=" * 60)
    print("BUSINESS RECOMMENDATIONS")
    print("=" * 60)
    
    for cluster, rec in results['recommendations'].items():
        print(f"\n{rec['segment']} (Cluster {cluster}):")
        print(f"  Strategy: {rec['strategy']}")
    
    print("\n" + "=" * 60)
    print("FILES GENERATED:")
    print("- segmented_customers.csv: Customer data with cluster assignments")
    print("- elbow_method.png: Elbow method plot for optimal k")
    print("- cluster_visualization.png: 2D cluster visualization")
    print("- cluster_profiles.png: Box plots by cluster")
    print("=" * 60)

if __name__ == "__main__":
    main()
