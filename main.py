"""
Main execution script for the Predictive Analytics for Delivery Delays project
"""
import sys
import os
import argparse
from datetime import datetime

# Add scripts directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'scripts'))

def main():
    """
    Main execution function with command line interface
    """
    parser = argparse.ArgumentParser(description='Predictive Analytics for Delivery Delays')
    parser.add_argument('--mode', choices=['train', 'predict', 'evaluate', 'tableau', 'all'], 
                       default='all', help='Execution mode')
    parser.add_argument('--data-size', type=int, default=5000, 
                       help='Number of sample records to generate')
    parser.add_argument('--model-path', default='models/delivery_delay_model.pkl',
                       help='Path to save/load model')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("PREDICTIVE ANALYTICS FOR DELIVERY DELAYS")
    print("=" * 60)
    print(f"Execution Mode: {args.mode}")
    print(f"Data Size: {args.data_size}")
    print(f"Model Path: {args.model_path}")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    try:
        if args.mode in ['train', 'all']:
            print("\n🚀 Starting Model Training Pipeline...")
            from ml_model import DeliveryDelayPredictor
            
            predictor = DeliveryDelayPredictor()
            metrics = predictor.train_full_pipeline()
            
            print(f"\n✅ Model Training Completed!")
            print(f"   ROC-AUC: {metrics['roc_auc']:.3f}")
            print(f"   Precision: {metrics['precision']:.3f}")
            print(f"   Recall: {metrics['recall']:.3f}")
            print(f"   F1-Score: {metrics['f1']:.3f}")
        
        if args.mode in ['evaluate', 'all']:
            print("\n📊 Starting Comprehensive Model Evaluation...")
            from model_evaluation import run_comprehensive_evaluation
            
            eval_metrics = run_comprehensive_evaluation()
            print(f"\n✅ Model Evaluation Completed!")
            print(f"   Detailed evaluation saved to visualizations/")
        
        if args.mode in ['tableau', 'all']:
            print("\n📈 Generating Tableau Datasets...")
            from tableau_data_generator import TableauDataGenerator
            
            generator = TableauDataGenerator()
            datasets = generator.generate_all_datasets()
            config = generator.create_tableau_workbook_config()
            
            print(f"\n✅ Tableau Data Generation Completed!")
            print(f"   Generated {len(datasets)} datasets:")
            for name, dataset in datasets.items():
                print(f"     - {name}: {len(dataset):,} rows")
            print(f"   Configuration saved to data/tableau_config.json")
        
        if args.mode in ['predict', 'all']:
            print("\n🔮 Running Sample Predictions...")
            from ml_model import DeliveryDelayPredictor
            import pandas as pd
            
            predictor = DeliveryDelayPredictor()
            predictor.load_model(args.model_path)
            
            # Sample predictions
            sample_shipments = [
                {
                    'carrier_name': 'FedEx',
                    'package_type': 'express',
                    'origin_region': 'Northeast',
                    'destination_region': 'West Coast',
                    'distance_miles': 2800,
                    'package_weight_lbs': 5.5,
                    'declared_value': 150.0,
                    'pickup_date': pd.Timestamp.now(),
                    'scheduled_delivery_date': pd.Timestamp.now() + pd.Timedelta(hours=48),
                    'weather_condition_at_pickup': 'rain',
                    'weather_condition_at_delivery': 'clear'
                },
                {
                    'carrier_name': 'UPS',
                    'package_type': 'standard',
                    'origin_region': 'Midwest',
                    'destination_region': 'Southeast',
                    'distance_miles': 450,
                    'package_weight_lbs': 12.0,
                    'declared_value': 75.0,
                    'pickup_date': pd.Timestamp.now(),
                    'scheduled_delivery_date': pd.Timestamp.now() + pd.Timedelta(hours=36),
                    'weather_condition_at_pickup': 'clear',
                    'weather_condition_at_delivery': 'cloudy'
                }
            ]
            
            print(f"\n   Sample Predictions:")
            for i, shipment in enumerate(sample_shipments, 1):
                prediction = predictor.predict_new_shipment(shipment)
                print(f"   Shipment {i}:")
                print(f"     Carrier: {shipment['carrier_name']}")
                print(f"     Route: {shipment['origin_region']} → {shipment['destination_region']}")
                print(f"     Distance: {shipment['distance_miles']} miles")
                print(f"     Delay Probability: {prediction['delay_probability']:.1%}")
                print(f"     Prediction: {'DELAYED' if prediction['is_delayed'] else 'ON TIME'}")
                print(f"     Confidence: {prediction['confidence']:.1%}")
                print()
        
        print("\n" + "=" * 60)
        print("🎉 ALL TASKS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("Next Steps:")
        print("1. Open Tableau and connect to data/tableau_*.csv files")
        print("2. Use data/tableau_config.json for dashboard setup")
        print("3. Deploy airflow_dags/ for automated model refresh")
        print("4. Review visualizations/ for model performance")
        print("5. Check README.md for detailed documentation")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        print("Please check the logs and ensure all dependencies are installed.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)


