import pandas as pd
import numpy as np

def generate_mail_customer_dataset(n_customers=1000, output_file='mail_customers.csv'):
    """
    Generate a realistic mail customer dataset for clustering analysis
    """
    np.random.seed(42)
    
    # Customer demographics
    ages = np.random.normal(35, 12, n_customers)
    ages = np.clip(ages, 18, 75).astype(int)
    
    # Purchase behavior
    total_orders = np.random.poisson(8, n_customers) + 1
    total_spent = total_orders * np.random.lognormal(3.5, 1.2, n_customers)
    
    # Time-based features
    days_since_last = np.random.exponential(45, n_customers)
    days_since_first = days_since_last + np.random.exponential(365, n_customers)
    
    # Product preferences
    categories = np.random.poisson(4, n_customers) + 1
    avg_order_value = total_spent / total_orders
    
    # Email engagement
    email_opens = np.random.beta(2, 5, n_customers) * 100
    email_clicks = email_opens * np.random.beta(1.5, 8, n_customers)
    
    # Customer service
    support_tickets = np.random.poisson(0.5, n_customers)
    returns = np.random.poisson(0.8, n_customers)
    
    # Create DataFrame
    data = pd.DataFrame({
        'CustomerID': [f'CUST_{i:04d}' for i in range(1, n_customers + 1)],
        'Age': ages,
        'TotalOrders': total_orders,
        'TotalSpent': total_spent,
        'DaysSinceLastPurchase': days_since_last,
        'DaysSinceFirstPurchase': days_since_first,
        'UniqueCategories': categories,
        'AvgOrderValue': avg_order_value,
        'EmailOpenRate': email_opens,
        'EmailClickRate': email_clicks,
        'SupportTickets': support_tickets,
        'Returns': returns,
        'DiscountUsage': np.random.uniform(0, 1, n_customers),
        'LoyaltyProgram': np.random.choice([0, 1], n_customers, p=[0.7, 0.3])
    })
    
    # Add some realistic correlations
    high_spenders = data['TotalSpent'] > data['TotalSpent'].quantile(0.8)
    data.loc[high_spenders, 'LoyaltyProgram'] = 1
    data.loc[high_spenders, 'EmailOpenRate'] *= 1.5
    
    frequent_buyers = data['TotalOrders'] > data['TotalOrders'].quantile(0.8)
    data.loc[frequent_buyers, 'AvgOrderValue'] *= 1.2
    
    # Save to CSV
    data.to_csv(output_file, index=False)
    print(f"Generated {n_customers} customer records saved to {output_file}")
    
    return data

if __name__ == "__main__":
    generate_mail_customer_dataset()
