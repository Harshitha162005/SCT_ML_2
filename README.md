# Customer Segmentation with K-Means Clustering

This project implements a comprehensive K-means clustering algorithm to segment retail customers based on their purchase history and behavior patterns.

## Features

- **Automated Data Generation**: Creates realistic customer datasets with purchase history
- **K-Means Clustering**: Implements scikit-learn's K-means for customer segmentation
- **Optimal Cluster Selection**: Uses elbow method and silhouette analysis
- **RFM Analysis**: Recency, Frequency, Monetary value-based segmentation
- **Visualizations**: Multiple plots for cluster analysis and insights
- **Business Recommendations**: Actionable insights for each customer segment

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start with Sample Data
```bash
python customer_segmentation.py
```

### Using Your Own Data
```bash
python enhanced_segmentation.py --file your_customer_data.csv
```

### Generate Custom Dataset
```bash
python data_generator.py
```

## Dataset Structure

### Sample Dataset Features
- **CustomerID**: Unique customer identifier
- **Recency**: Days since last purchase
- **Frequency**: Number of purchases
- **Monetary**: Total amount spent
- **AvgOrderValue**: Average order value
- **ProductCategories**: Unique categories purchased
- **Returns**: Number of returns
- **DiscountUsage**: Discount usage ratio

### Mail Customer Dataset Features
- **CustomerID**: Unique customer identifier
- **Age**: Customer age
- **TotalOrders**: Total number of orders
- **TotalSpent**: Total amount spent
- **DaysSinceLastPurchase**: Recency metric
- **DaysSinceFirstPurchase**: Customer tenure
- **UniqueCategories**: Product diversity
- **AvgOrderValue**: Average order value
- **EmailOpenRate**: Email engagement
- **EmailClickRate**: Click-through rate
- **SupportTickets**: Customer service interactions
- **Returns**: Product returns
- **DiscountUsage**: Discount utilization
- **LoyaltyProgram**: Loyalty program membership

## Output Files

1. **segmented_customers.csv**: Customer data with cluster assignments
2. **elbow_method.png**: Elbow method plot for optimal k selection
3. **cluster_visualization.png**: 2D PCA visualization of clusters
4. **cluster_profiles.png**: Box plots showing cluster characteristics
5. **customer_segments_report.txt**: Detailed analysis report

## Customer Segments

The algorithm typically identifies these customer segments:

1. **VIP Customers** (High Frequency, High Monetary)
   - Strategy: Exclusive offers, loyalty rewards, premium service

2. **Regular Customers** (Medium Frequency, Recent Activity)
   - Strategy: Retention campaigns, personalized offers

3. **At-Risk Customers** (Low Recency, Low Frequency)
   - Strategy: Win-back campaigns, special discounts

4. **Low-Value Customers** (Low Monetary, Low Frequency)
   - Strategy: Engagement campaigns, product recommendations

## Customization

### Adjusting Number of Clusters
Modify the `n_clusters` parameter in the CustomerSegmentation class:
```python
segmenter = CustomerSegmentation(n_clusters=5)
```

### Adding New Features
Extend the feature set in the preprocessing step:
```python
features = ['Recency', 'Frequency', 'Monetary', 'YourNewFeature']
```

### Custom Business Rules
Modify the `generate_recommendations` method to implement your specific business logic.

## Algorithm Details

### K-Means Implementation
- **Initialization**: K-means++ for better cluster initialization
- **Distance Metric**: Euclidean distance
- **Convergence**: Maximum 300 iterations
- **Multiple Runs**: 10 different initializations to avoid local minima

### Feature Scaling
- **StandardScaler**: Z-score normalization for all features
- **Handling Outliers**: Robust to outliers through standardization

### Dimensionality Reduction
- **PCA**: 2D visualization using Principal Component Analysis
- **Explained Variance**: Preserves maximum variance in reduced dimensions

## Performance Metrics

- **Inertia**: Within-cluster sum of squares
- **Silhouette Score**: Cluster cohesion and separation
- **Elbow Method**: Optimal cluster number selection

## Troubleshooting

### Common Issues

1. **ConvergenceWarning**: Increase `max_iter` parameter
2. **Empty Clusters**: Reduce number of clusters or check data quality
3. **Poor Segmentation**: Try different feature combinations or scaling methods

### Data Quality Checks
- Ensure no missing values in clustering features
- Check for outliers that might affect clustering
- Verify feature distributions are reasonable

## Example Output

```
============================================================
CUSTOMER SEGMENTATION WITH K-MEANS CLUSTERING
============================================================
Loading customer data...
Preprocessing data...
Finding optimal clusters...
Performing clustering...
Analyzing clusters...
Visualizing results...
Generating recommendations...

============================================================
CLUSTER ANALYSIS RESULTS
============================================================

Cluster 0:
  Size: 250 customers (25.0%)
  Key Characteristics:
    Recency: 15.23
    Frequency: 8.45
    Monetary: 245.67
    ...

============================================================
BUSINESS RECOMMENDATIONS
============================================================

VIP Customers (Cluster 0):
  Strategy: Exclusive offers, loyalty rewards, premium service
```

## Contributing

Feel free to extend this project by:
- Adding new clustering algorithms (DBSCAN, hierarchical)
- Implementing real-time customer scoring
- Adding web dashboard for visualization
- Integrating with actual retail databases
