# Predictive Analytics for Delivery Delays

A comprehensive machine learning solution for predicting delivery delays using SQL shipment data, featuring automated model refresh with Airflow and interactive visualizations with Tableau.

## 🎯 Project Overview

This project implements an end-to-end predictive analytics pipeline to forecast delivery delays based on multiple factors including carrier performance, distance, weather conditions, and package characteristics. The solution provides actionable insights for logistics optimization and proactive delay management.

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   SQL Server    │    │   Python/ML      │    │     Tableau     │
│   (Data Source) │───▶│   (Processing)   │───▶│  (Visualization)│
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                              ▼
                       ┌──────────────────┐
                       │     Airflow      │
                       │ (Automation)     │
                       └──────────────────┘
```

## 🛠️ Technologies Used

- **Python**: Scikit-learn, Pandas, NumPy, Matplotlib
- **Database**: SQL Server with comprehensive shipment schema
- **Visualization**: Tableau with interactive dashboards
- **Automation**: Apache Airflow for model refresh
- **ML Models**: Random Forest, Gradient Boosting, Logistic Regression, SVM

## 📁 Project Structure

```
├── data/                          # Data storage
│   ├── tableau_*.csv             # Tableau-ready datasets
│   ├── tableau_metadata.json     # Dataset metadata
│   └── tableau_config.json       # Tableau configuration
├── models/                        # Trained models
│   ├── delivery_delay_model.pkl  # Production model
│   └── preprocessor.pkl          # Feature preprocessor
├── visualizations/                # Generated plots
│   ├── comprehensive_evaluation.png
│   ├── feature_importance_detailed.png
│   └── interactive_dashboard.html
├── sql/                          # Database scripts
│   ├── create_database.sql       # Schema creation
│   └── insert_sample_data.sql    # Sample data
├── scripts/                      # Core Python modules
│   ├── data_preprocessing.py     # Feature engineering
│   ├── ml_model.py              # Model training
│   ├── model_evaluation.py      # Model assessment
│   └── tableau_data_generator.py # Visualization data
├── airflow_dags/                 # Automation
│   └── delivery_delay_prediction_dag.py
├── notebooks/                    # Jupyter notebooks
├── config.py                     # Configuration settings
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set up SQL Server (optional - demo uses generated data)
# Run sql/create_database.sql and sql/insert_sample_data.sql
```

### 2. Train the Model

```python
from scripts.ml_model import DeliveryDelayPredictor

# Initialize and train model
predictor = DeliveryDelayPredictor()
metrics = predictor.train_full_pipeline()

print(f"Model trained with AUC: {metrics['roc_auc']:.3f}")
```

### 3. Generate Tableau Data

```python
from scripts.tableau_data_generator import TableauDataGenerator

# Generate visualization datasets
generator = TableauDataGenerator()
datasets = generator.generate_all_datasets()
```

### 4. Run Airflow DAG

```bash
# Start Airflow (if running locally)
airflow webserver --port 8080
airflow scheduler

# Trigger the DAG
airflow dags trigger delivery_delay_prediction
```

## 📊 Key Features

### 1. Advanced Feature Engineering
- **Temporal Features**: Hour, day, month, weekend/holiday flags
- **Weather Impact**: Severity scoring and risk assessment
- **Distance Analysis**: Categorized distance bands and regional factors
- **Package Characteristics**: Weight, value, and handling complexity
- **Carrier Performance**: Reliability scores and express capabilities

### 2. Machine Learning Pipeline
- **Multiple Algorithms**: Random Forest, Gradient Boosting, Logistic Regression, SVM
- **Hyperparameter Tuning**: Grid search optimization
- **Cross-Validation**: 5-fold CV for robust evaluation
- **Feature Selection**: Importance-based feature ranking
- **Model Comparison**: Comprehensive performance metrics

### 3. Comprehensive Evaluation
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Visualization Suite**: ROC curves, confusion matrices, feature importance
- **Error Analysis**: Misclassification patterns and confidence analysis
- **Calibration Assessment**: Prediction reliability evaluation

### 4. Tableau Integration
- **7 Specialized Datasets**: Shipment analysis, carrier performance, regional patterns
- **Interactive Dashboards**: Executive, operational, and predictive analytics views
- **Real-time Updates**: Automated data refresh capabilities
- **Rich Visualizations**: Maps, charts, and trend analysis

### 5. Automation & Monitoring
- **Daily Model Refresh**: Automated retraining with new data
- **Data Validation**: Quality checks and anomaly detection
- **Model Versioning**: Backup and rollback capabilities
- **Performance Monitoring**: Continuous evaluation and alerting

## 📈 Model Performance

The solution achieves strong predictive performance with:
- **ROC-AUC**: >0.85 (excellent discrimination)
- **Precision**: >0.80 (low false positive rate)
- **Recall**: >0.75 (good delay detection)
- **F1-Score**: >0.77 (balanced performance)

## 🎯 Business Impact

### Predictive Insights
- **Risk Stratification**: Identify high-risk shipments before delays occur
- **Resource Optimization**: Allocate resources to prevent critical delays
- **Customer Communication**: Proactive notifications for potential delays
- **Route Planning**: Optimize delivery routes based on risk factors

### Data-Driven Optimization
- **Carrier Selection**: Choose optimal carriers based on route and package characteristics
- **Weather Adaptation**: Adjust expectations and resources based on weather forecasts
- **Regional Analysis**: Identify problematic routes and regions
- **Performance Tracking**: Monitor and improve delivery operations

## 📋 Usage Examples

### Predict Single Shipment
```python
# Sample shipment data
shipment = {
    'carrier_name': 'FedEx',
    'package_type': 'express',
    'origin_region': 'Northeast',
    'destination_region': 'West Coast',
    'distance_miles': 2800,
    'weather_condition_at_pickup': 'rain'
}

# Get prediction
prediction = predictor.predict_new_shipment(shipment)
print(f"Delay probability: {prediction['delay_probability']:.2%}")
```

### Batch Predictions
```python
# Load multiple shipments
shipments_df = pd.read_csv('new_shipments.csv')
predictions = []

for _, shipment in shipments_df.iterrows():
    pred = predictor.predict_new_shipment(shipment.to_dict())
    predictions.append(pred)

results_df = pd.DataFrame(predictions)
```

## 🔧 Configuration

### Database Connection
```python
# config.py
DB_CONFIG = {
    'server': 'your-sql-server',
    'database': 'delivery_analytics',
    'username': 'your-username',
    'password': 'your-password'
}
```

### Airflow Schedule
```python
# airflow_dags/delivery_delay_prediction_dag.py
schedule_interval='0 2 * * *'  # Daily at 2 AM
```

## 📊 Tableau Dashboard Features

### Executive Dashboard
- **KPI Overview**: Overall delivery performance metrics
- **Trend Analysis**: Historical performance and seasonal patterns
- **Carrier Comparison**: Performance benchmarking across carriers
- **Regional Heat Maps**: Geographic delay patterns

### Operational Dashboard
- **Real-time Monitoring**: Current shipment status and delays
- **Weather Impact**: Live weather correlation with delays
- **Route Optimization**: Suggested route improvements
- **Resource Allocation**: Staff and vehicle deployment recommendations

### Predictive Analytics
- **Risk Scoring**: Shipment-by-shipment delay probability
- **Confidence Intervals**: Prediction reliability assessment
- **What-if Analysis**: Scenario planning for different conditions
- **Model Performance**: Live model accuracy monitoring

## 🚨 Monitoring & Alerts

### Automated Checks
- **Data Quality**: Missing values, outliers, and anomalies
- **Model Performance**: Drift detection and accuracy monitoring
- **System Health**: Pipeline status and error tracking
- **Business Metrics**: SLA compliance and customer satisfaction

### Alert Conditions
- Model accuracy drops below 75%
- Data pipeline failures
- Unusual delay patterns detected
- High-risk shipments identified

## 🔄 Continuous Improvement

### Model Updates
- **Daily Retraining**: Fresh data integration
- **A/B Testing**: Model version comparison
- **Feature Engineering**: New feature discovery and validation
- **Performance Tracking**: Long-term accuracy monitoring

### Business Integration
- **API Endpoints**: Real-time prediction services
- **Dashboard Updates**: Live visualization refresh
- **Report Generation**: Automated business intelligence
- **Stakeholder Communication**: Performance summaries

## 📚 Documentation

- **API Documentation**: Available in `/docs/` (when generated)
- **Database Schema**: Detailed in `sql/create_database.sql`
- **Configuration Guide**: See `config.py` for all settings
- **Troubleshooting**: Common issues and solutions

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests and documentation
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions or support, please contact:
- **Email**: data-science@company.com
- **Slack**: #delivery-analytics
- **Documentation**: Internal wiki

---

**Built with ❤️ by the Data Science Team**


