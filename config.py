"""
Configuration settings for the Predictive Analytics for Delivery Delays project
"""
import os

# Database Configuration
DB_CONFIG = {
    'server': os.getenv('SQL_SERVER', 'localhost'),
    'database': os.getenv('DB_NAME', 'delivery_analytics'),
    'username': os.getenv('DB_USER', 'sa'),
    'password': os.getenv('DB_PASSWORD', 'your_password'),
    'driver': '{ODBC Driver 17 for SQL Server}'
}

# Model Configuration
MODEL_CONFIG = {
    'random_state': 42,
    'test_size': 0.2,
    'cv_folds': 5,
    'target_column': 'is_delayed',
    'model_path': 'models/delivery_delay_model.pkl',
    'feature_importance_path': 'models/feature_importance.png'
}

# Feature Engineering Configuration
FEATURE_CONFIG = {
    'distance_bins': [0, 50, 100, 200, 500, 1000],
    'weather_conditions': ['clear', 'rain', 'snow', 'storm', 'fog'],
    'package_types': ['standard', 'express', 'overnight', 'fragile', 'hazardous'],
    'carriers': ['UPS', 'FedEx', 'DHL', 'USPS', 'Amazon']
}

# Visualization Configuration
VIZ_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 300,
    'style': 'seaborn-v0_8',
    'output_dir': 'visualizations'
}

# Airflow Configuration
AIRFLOW_CONFIG = {
    'dag_id': 'delivery_delay_prediction',
    'schedule_interval': '@daily',
    'start_date': '2024-01-01',
    'catchup': False
}


