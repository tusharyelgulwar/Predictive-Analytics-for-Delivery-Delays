"""
Airflow DAG for Automated Delivery Delay Prediction Model Refresh
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python_operator import PythonOperator
from airflow.operators.bash_operator import BashOperator
from airflow.operators.email_operator import EmailOperator
from airflow.operators.dummy_operator import DummyOperator
from airflow.models import Variable
import sys
import os

# Add project root to Python path
sys.path.append('/opt/airflow/dags/../')

# Default arguments for the DAG
default_args = {
    'owner': 'data-science-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email': ['data-science@company.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'catchup': False
}

# Create DAG
dag = DAG(
    'delivery_delay_prediction',
    default_args=default_args,
    description='Automated ML model training and deployment for delivery delay prediction',
    schedule_interval='0 2 * * *',  # Run daily at 2 AM
    max_active_runs=1,
    tags=['ml', 'delivery', 'prediction', 'automation']
)

def extract_data():
    """
    Extract data from SQL Server database
    """
    import pandas as pd
    from scripts.data_preprocessing import DeliveryDataPreprocessor
    
    print("Starting data extraction...")
    
    # Initialize preprocessor
    preprocessor = DeliveryDataPreprocessor()
    
    # Load data
    df = preprocessor.load_data("production_connection")
    
    # Save raw data
    df.to_csv('/tmp/raw_shipment_data.csv', index=False)
    print(f"Extracted {len(df)} records")
    
    return len(df)

def validate_data():
    """
    Validate extracted data quality
    """
    import pandas as pd
    
    print("Validating data quality...")
    
    # Load data
    df = pd.read_csv('/tmp/raw_shipment_data.csv')
    
    # Data quality checks
    validation_results = {
        'total_records': len(df),
        'null_values': df.isnull().sum().to_dict(),
        'duplicate_records': df.duplicated().sum(),
        'date_range': {
            'min_date': df['pickup_date'].min(),
            'max_date': df['pickup_date'].max()
        }
    }
    
    # Check for minimum data requirements
    min_records = 1000
    if len(df) < min_records:
        raise ValueError(f"Insufficient data: {len(df)} records (minimum: {min_records})")
    
    # Check for required columns
    required_columns = ['carrier_name', 'package_type', 'distance_miles', 'is_delayed']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    print("Data validation passed")
    return validation_results

def preprocess_data():
    """
    Preprocess and engineer features
    """
    import pandas as pd
    from scripts.data_preprocessing import DeliveryDataPreprocessor
    
    print("Starting data preprocessing...")
    
    # Load raw data
    df = pd.read_csv('/tmp/raw_shipment_data.csv')
    df['pickup_date'] = pd.to_datetime(df['pickup_date'])
    df['scheduled_delivery_date'] = pd.to_datetime(df['scheduled_delivery_date'])
    df['actual_delivery_date'] = pd.to_datetime(df['actual_delivery_date'])
    
    # Initialize preprocessor
    preprocessor = DeliveryDataPreprocessor()
    
    # Engineer features
    df_processed = preprocessor.engineer_features(df)
    
    # Prepare features
    X, y, feature_names = preprocessor.prepare_features(df_processed)
    
    # Fit and transform
    X_scaled = preprocessor.fit_transform(X, y)
    
    # Save processed data
    X_scaled.to_csv('/tmp/processed_features.csv', index=False)
    y.to_csv('/tmp/target_variable.csv', index=False)
    
    # Save preprocessor
    preprocessor.save_preprocessor('/tmp/preprocessor.pkl')
    
    print(f"Preprocessing completed: {X_scaled.shape}")
    return X_scaled.shape

def train_model():
    """
    Train the ML model
    """
    import pandas as pd
    from scripts.ml_model import DeliveryDelayPredictor
    
    print("Starting model training...")
    
    # Load processed data
    X = pd.read_csv('/tmp/processed_features.csv')
    y = pd.read_csv('/tmp/target_variable.csv').iloc[:, 0]
    
    # Initialize predictor
    predictor = DeliveryDelayPredictor()
    
    # Load preprocessor
    predictor.preprocessor.load_preprocessor('/tmp/preprocessor.pkl')
    
    # Train models
    X_test, y_test, model_scores = predictor.train_models(X, y)
    
    # Select best model
    best_model_name = max(model_scores.keys(), key=lambda x: model_scores[x]['roc_auc'])
    predictor.best_model = model_scores[best_model_name]['model']
    
    # Hyperparameter tuning
    predictor.best_model = predictor.hyperparameter_tuning(X, y, best_model_name)
    
    # Evaluate model
    metrics, y_pred, y_pred_proba = predictor.evaluate_model(X_test, y_test)
    
    # Save model
    predictor.is_trained = True
    predictor.save_model('/tmp/delivery_delay_model.pkl')
    
    print(f"Model training completed. Best model: {best_model_name}")
    print(f"Performance metrics: {metrics}")
    
    return metrics

def evaluate_model():
    """
    Comprehensive model evaluation
    """
    from scripts.model_evaluation import ModelEvaluator
    from scripts.ml_model import DeliveryDelayPredictor
    import pandas as pd
    
    print("Starting model evaluation...")
    
    # Load model
    predictor = DeliveryDelayPredictor()
    predictor.load_model('/tmp/delivery_delay_model.pkl')
    
    # Load test data
    X_test = pd.read_csv('/tmp/processed_features.csv').sample(n=1000, random_state=42)
    y_test = pd.read_csv('/tmp/target_variable.csv').iloc[:, 0].loc[X_test.index]
    
    # Create evaluator
    evaluator = ModelEvaluator(predictor.best_model, predictor.preprocessor, X_test.columns.tolist())
    
    # Run evaluation
    metrics = evaluator.comprehensive_evaluation(X_test, y_test)
    
    # Check if model meets minimum performance requirements
    min_auc = 0.75
    if metrics['roc_auc'] < min_auc:
        raise ValueError(f"Model performance below threshold: AUC {metrics['roc_auc']:.3f} < {min_auc}")
    
    print("Model evaluation completed successfully")
    return metrics

def generate_tableau_data():
    """
    Generate Tableau-ready datasets
    """
    from scripts.tableau_data_generator import TableauDataGenerator
    import pandas as pd
    
    print("Generating Tableau datasets...")
    
    # Load raw data
    df = pd.read_csv('/tmp/raw_shipment_data.csv')
    df['pickup_date'] = pd.to_datetime(df['pickup_date'])
    df['scheduled_delivery_date'] = pd.to_datetime(df['scheduled_delivery_date'])
    df['actual_delivery_date'] = pd.to_datetime(df['actual_delivery_date'])
    
    # Generate datasets
    generator = TableauDataGenerator()
    datasets = generator.generate_all_datasets()
    
    print(f"Generated {len(datasets)} Tableau datasets")
    return len(datasets)

def deploy_model():
    """
    Deploy the trained model to production
    """
    import shutil
    import os
    from datetime import datetime
    
    print("Deploying model to production...")
    
    # Create backup of current model
    production_path = '/opt/airflow/models/production/delivery_delay_model.pkl'
    backup_path = f'/opt/airflow/models/backup/delivery_delay_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl'
    
    if os.path.exists(production_path):
        os.makedirs('/opt/airflow/models/backup', exist_ok=True)
        shutil.copy2(production_path, backup_path)
        print(f"Backed up current model to {backup_path}")
    
    # Deploy new model
    os.makedirs('/opt/airflow/models/production', exist_ok=True)
    shutil.copy2('/tmp/delivery_delay_model.pkl', production_path)
    
    # Deploy preprocessor
    shutil.copy2('/tmp/preprocessor.pkl', '/opt/airflow/models/production/preprocessor.pkl')
    
    print("Model deployed successfully to production")
    return production_path

def cleanup_temp_files():
    """
    Clean up temporary files
    """
    import os
    
    print("Cleaning up temporary files...")
    
    temp_files = [
        '/tmp/raw_shipment_data.csv',
        '/tmp/processed_features.csv',
        '/tmp/target_variable.csv',
        '/tmp/preprocessor.pkl',
        '/tmp/delivery_delay_model.pkl'
    ]
    
    for file_path in temp_files:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"Removed {file_path}")
    
    print("Cleanup completed")

def send_success_notification():
    """
    Send success notification
    """
    print("Model refresh completed successfully!")
    return "Success"

def send_failure_notification():
    """
    Send failure notification
    """
    print("Model refresh failed!")
    return "Failure"

# Define tasks
start_task = DummyOperator(
    task_id='start',
    dag=dag
)

extract_task = PythonOperator(
    task_id='extract_data',
    python_callable=extract_data,
    dag=dag
)

validate_task = PythonOperator(
    task_id='validate_data',
    python_callable=validate_data,
    dag=dag
)

preprocess_task = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag
)

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag
)

evaluate_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag
)

tableau_task = PythonOperator(
    task_id='generate_tableau_data',
    python_callable=generate_tableau_data,
    dag=dag
)

deploy_task = PythonOperator(
    task_id='deploy_model',
    python_callable=deploy_model,
    dag=dag
)

cleanup_task = PythonOperator(
    task_id='cleanup_temp_files',
    python_callable=cleanup_temp_files,
    dag=dag,
    trigger_rule='all_done'  # Run even if previous tasks failed
)

success_task = PythonOperator(
    task_id='send_success_notification',
    python_callable=send_success_notification,
    dag=dag,
    trigger_rule='all_success'
)

failure_task = PythonOperator(
    task_id='send_failure_notification',
    python_callable=send_failure_notification,
    dag=dag,
    trigger_rule='one_failed'
)

end_task = DummyOperator(
    task_id='end',
    dag=dag,
    trigger_rule='all_done'
)

# Define task dependencies
start_task >> extract_task >> validate_task >> preprocess_task
preprocess_task >> train_task >> evaluate_task
evaluate_task >> [tableau_task, deploy_task]
[tableau_task, deploy_task] >> cleanup_task
cleanup_task >> [success_task, failure_task] >> end_task


