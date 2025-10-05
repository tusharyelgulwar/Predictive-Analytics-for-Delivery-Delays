"""
Generate Tableau-ready datasets for delivery delay visualization and analysis
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from data_preprocessing import DeliveryDataPreprocessor
from ml_model import DeliveryDelayPredictor

class TableauDataGenerator:
    """
    Generate comprehensive datasets for Tableau visualization
    """
    
    def __init__(self):
        self.preprocessor = DeliveryDataPreprocessor()
        self.predictor = DeliveryDelayPredictor()
        
    def generate_all_datasets(self):
        """
        Generate all Tableau-ready datasets
        """
        print("Generating Tableau-ready datasets...")
        
        # Load and prepare data
        df = self.preprocessor.load_data("dummy_connection")
        df_processed = self.preprocessor.engineer_features(df)
        
        # Generate different datasets for different visualizations
        datasets = {
            'shipment_analysis': self._generate_shipment_analysis_data(df_processed),
            'carrier_performance': self._generate_carrier_performance_data(df_processed),
            'regional_analysis': self._generate_regional_analysis_data(df_processed),
            'weather_impact': self._generate_weather_impact_data(df_processed),
            'temporal_analysis': self._generate_temporal_analysis_data(df_processed),
            'predictive_insights': self._generate_predictive_insights_data(df_processed),
            'delay_probability_map': self._generate_delay_probability_map_data(df_processed)
        }
        
        # Save all datasets
        for name, dataset in datasets.items():
            filepath = f'data/tableau_{name}.csv'
            dataset.to_csv(filepath, index=False)
            print(f"Saved {name} dataset: {filepath}")
        
        # Generate metadata
        self._generate_metadata(datasets)
        
        return datasets
    
    def _generate_shipment_analysis_data(self, df):
        """
        Generate comprehensive shipment analysis data
        """
        shipment_data = df.copy()
        
        # Add calculated fields for Tableau
        shipment_data['delay_severity'] = pd.cut(
            shipment_data['delay_hours'], 
            bins=[0, 1, 6, 24, 72, float('inf')],
            labels=['On Time', 'Minor Delay', 'Moderate Delay', 'Major Delay', 'Severe Delay']
        )
        
        shipment_data['distance_category'] = pd.cut(
            shipment_data['distance_miles'],
            bins=[0, 50, 100, 200, 500, float('inf')],
            labels=['Local', 'Regional', 'Medium', 'Long Haul', 'Cross Country']
        )
        
        shipment_data['weight_category'] = pd.cut(
            shipment_data['package_weight_lbs'],
            bins=[0, 1, 5, 20, 50, float('inf')],
            labels=['Light', 'Standard', 'Medium', 'Heavy', 'Oversized']
        )
        
        shipment_data['value_category'] = pd.cut(
            shipment_data['declared_value'],
            bins=[0, 50, 200, 500, 1000, float('inf')],
            labels=['Low Value', 'Medium Value', 'High Value', 'Premium', 'Luxury']
        )
        
        # Add performance metrics
        shipment_data['on_time_performance'] = (~shipment_data['is_delayed']).astype(int)
        shipment_data['delay_percentage'] = shipment_data['is_delayed'].astype(int) * 100
        
        # Select relevant columns for Tableau
        tableau_columns = [
            'tracking_number', 'carrier_name', 'package_type', 'origin_region', 'destination_region',
            'distance_miles', 'distance_category', 'package_weight_lbs', 'weight_category',
            'declared_value', 'value_category', 'pickup_date', 'scheduled_delivery_date',
            'actual_delivery_date', 'is_delayed', 'delay_hours', 'delay_severity',
            'weather_condition_at_pickup', 'weather_condition_at_delivery',
            'is_weekend_pickup', 'is_weekend_delivery', 'is_holiday_season',
            'on_time_performance', 'delay_percentage', 'handling_complexity',
            'requires_special_handling', 'reliability_score'
        ]
        
        return shipment_data[tableau_columns]
    
    def _generate_carrier_performance_data(self, df):
        """
        Generate carrier performance analysis data
        """
        carrier_perf = df.groupby(['carrier_name', 'package_type', 'origin_region', 'destination_region']).agg({
            'is_delayed': ['count', 'sum', 'mean'],
            'delay_hours': ['mean', 'median', 'std'],
            'distance_miles': 'mean',
            'package_weight_lbs': 'mean',
            'declared_value': 'mean',
            'reliability_score': 'first'
        }).round(2)
        
        # Flatten column names
        carrier_perf.columns = ['_'.join(col).strip() for col in carrier_perf.columns]
        carrier_perf = carrier_perf.reset_index()
        
        # Rename columns for clarity
        carrier_perf.rename(columns={
            'is_delayed_count': 'total_shipments',
            'is_delayed_sum': 'delayed_shipments',
            'is_delayed_mean': 'delay_rate',
            'delay_hours_mean': 'avg_delay_hours',
            'delay_hours_median': 'median_delay_hours',
            'delay_hours_std': 'delay_hours_std',
            'distance_miles_mean': 'avg_distance',
            'package_weight_lbs_mean': 'avg_weight',
            'declared_value_mean': 'avg_value',
            'reliability_score_first': 'reliability_score'
        }, inplace=True)
        
        # Add calculated metrics
        carrier_perf['on_time_rate'] = 1 - carrier_perf['delay_rate']
        carrier_perf['delay_rate_percentage'] = carrier_perf['delay_rate'] * 100
        carrier_perf['on_time_rate_percentage'] = carrier_perf['on_time_rate'] * 100
        
        return carrier_perf
    
    def _generate_regional_analysis_data(self, df):
        """
        Generate regional analysis data
        """
        regional_data = []
        
        for region in df['origin_region'].unique():
            region_shipments = df[df['origin_region'] == region]
            
            # Outbound analysis
            outbound_stats = region_shipments.groupby('destination_region').agg({
                'is_delayed': ['count', 'mean'],
                'delay_hours': 'mean',
                'distance_miles': 'mean'
            }).round(2)
            
            outbound_stats.columns = ['shipments', 'delay_rate', 'avg_delay_hours', 'avg_distance']
            outbound_stats = outbound_stats.reset_index()
            outbound_stats['direction'] = 'Outbound'
            outbound_stats['origin_region'] = region
            outbound_stats['destination_region'] = outbound_stats['destination_region']
            
            regional_data.append(outbound_stats)
        
        # Inbound analysis
        for region in df['destination_region'].unique():
            region_shipments = df[df['destination_region'] == region]
            
            inbound_stats = region_shipments.groupby('origin_region').agg({
                'is_delayed': ['count', 'mean'],
                'delay_hours': 'mean',
                'distance_miles': 'mean'
            }).round(2)
            
            inbound_stats.columns = ['shipments', 'delay_rate', 'avg_delay_hours', 'avg_distance']
            inbound_stats = inbound_stats.reset_index()
            inbound_stats['direction'] = 'Inbound'
            inbound_stats['origin_region'] = inbound_stats['origin_region']
            inbound_stats['destination_region'] = region
            
            regional_data.append(inbound_stats)
        
        regional_df = pd.concat(regional_data, ignore_index=True)
        regional_df['delay_rate_percentage'] = regional_df['delay_rate'] * 100
        
        return regional_df
    
    def _generate_weather_impact_data(self, df):
        """
        Generate weather impact analysis data
        """
        weather_data = df.groupby(['weather_condition_at_pickup', 'weather_condition_at_delivery', 'carrier_name']).agg({
            'is_delayed': ['count', 'mean'],
            'delay_hours': ['mean', 'median'],
            'distance_miles': 'mean'
        }).round(2)
        
        weather_data.columns = ['shipments', 'delay_rate', 'avg_delay_hours', 'median_delay_hours', 'avg_distance']
        weather_data = weather_data.reset_index()
        
        # Add weather severity scores
        weather_severity = {'clear': 1, 'cloudy': 2, 'rain': 3, 'heavy_rain': 4, 'snow': 4, 'storm': 5, 'fog': 3}
        weather_data['pickup_severity'] = weather_data['weather_condition_at_pickup'].map(weather_severity)
        weather_data['delivery_severity'] = weather_data['weather_condition_at_delivery'].map(weather_severity)
        weather_data['combined_severity'] = weather_data['pickup_severity'] * weather_data['delivery_severity']
        
        # Add calculated metrics
        weather_data['delay_rate_percentage'] = weather_data['delay_rate'] * 100
        weather_data['weather_risk_category'] = pd.cut(
            weather_data['combined_severity'],
            bins=[0, 2, 6, 12, 25],
            labels=['Low Risk', 'Medium Risk', 'High Risk', 'Extreme Risk']
        )
        
        return weather_data
    
    def _generate_temporal_analysis_data(self, df):
        """
        Generate temporal analysis data
        """
        temporal_data = df.copy()
        
        # Extract temporal features
        temporal_data['pickup_year'] = temporal_data['pickup_date'].dt.year
        temporal_data['pickup_month'] = temporal_data['pickup_date'].dt.month
        temporal_data['pickup_quarter'] = temporal_data['pickup_date'].dt.quarter
        temporal_data['pickup_day_of_week'] = temporal_data['pickup_date'].dt.day_name()
        temporal_data['pickup_hour'] = temporal_data['pickup_date'].dt.hour
        temporal_data['pickup_week'] = temporal_data['pickup_date'].dt.isocalendar().week
        
        # Time-based aggregations
        daily_stats = temporal_data.groupby('pickup_date').agg({
            'is_delayed': ['count', 'mean'],
            'delay_hours': 'mean',
            'distance_miles': 'mean'
        }).round(2)
        
        daily_stats.columns = ['shipments', 'delay_rate', 'avg_delay_hours', 'avg_distance']
        daily_stats = daily_stats.reset_index()
        
        # Add derived features
        daily_stats['delay_rate_percentage'] = daily_stats['delay_rate'] * 100
        daily_stats['pickup_year'] = daily_stats['pickup_date'].dt.year
        daily_stats['pickup_month'] = daily_stats['pickup_date'].dt.month
        daily_stats['pickup_quarter'] = daily_stats['pickup_date'].dt.quarter
        daily_stats['pickup_day_of_week'] = daily_stats['pickup_date'].dt.day_name()
        daily_stats['is_weekend'] = daily_stats['pickup_date'].dt.day_name().isin(['Saturday', 'Sunday'])
        daily_stats['is_holiday_season'] = daily_stats['pickup_date'].dt.month.isin([11, 12])
        
        return daily_stats
    
    def _generate_predictive_insights_data(self, df):
        """
        Generate predictive insights data using the trained model
        """
        try:
            # Load trained model
            self.predictor.load_model()
            
            # Prepare features
            X, y, feature_names = self.preprocessor.prepare_features(df)
            X_scaled = self.preprocessor.transform(X)
            
            # Get predictions
            predictions = self.predictor.best_model.predict_proba(X_scaled)[:, 1]
            
            # Create insights data
            insights_data = df[['tracking_number', 'carrier_name', 'package_type', 
                              'origin_region', 'destination_region', 'distance_miles',
                              'pickup_date', 'is_delayed']].copy()
            
            insights_data['predicted_delay_probability'] = predictions
            insights_data['predicted_delay_category'] = pd.cut(
                predictions,
                bins=[0, 0.3, 0.6, 0.8, 1.0],
                labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']
            )
            insights_data['prediction_accuracy'] = (
                (insights_data['is_delayed'] == (predictions > 0.5)).astype(int)
            )
            
            # Add confidence levels
            insights_data['prediction_confidence'] = np.maximum(predictions, 1 - predictions)
            insights_data['confidence_category'] = pd.cut(
                insights_data['prediction_confidence'],
                bins=[0.5, 0.7, 0.8, 0.9, 1.0],
                labels=['Low', 'Medium', 'High', 'Very High']
            )
            
        except Exception as e:
            print(f"Could not load trained model: {e}")
            # Create dummy predictions for demonstration
            np.random.seed(42)
            predictions = np.random.beta(2, 5, len(df))
            
            insights_data = df[['tracking_number', 'carrier_name', 'package_type', 
                              'origin_region', 'destination_region', 'distance_miles',
                              'pickup_date', 'is_delayed']].copy()
            
            insights_data['predicted_delay_probability'] = predictions
            insights_data['predicted_delay_category'] = pd.cut(
                predictions,
                bins=[0, 0.3, 0.6, 0.8, 1.0],
                labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']
            )
            insights_data['prediction_accuracy'] = (
                (insights_data['is_delayed'] == (predictions > 0.5)).astype(int)
            )
            insights_data['prediction_confidence'] = np.maximum(predictions, 1 - predictions)
            insights_data['confidence_category'] = pd.cut(
                insights_data['prediction_confidence'],
                bins=[0.5, 0.7, 0.8, 0.9, 1.0],
                labels=['Low', 'Medium', 'High', 'Very High']
            )
        
        return insights_data
    
    def _generate_delay_probability_map_data(self, df):
        """
        Generate data for delay probability mapping
        """
        # Regional delay probabilities
        regional_probabilities = df.groupby(['origin_region', 'destination_region']).agg({
            'is_delayed': ['count', 'mean'],
            'distance_miles': 'mean',
            'delay_hours': 'mean'
        }).round(3)
        
        regional_probabilities.columns = ['shipments', 'delay_probability', 'avg_distance', 'avg_delay_hours']
        regional_probabilities = regional_probabilities.reset_index()
        
        # Add delay probability categories
        regional_probabilities['delay_risk_category'] = pd.cut(
            regional_probabilities['delay_probability'],
            bins=[0, 0.1, 0.2, 0.3, 1.0],
            labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']
        )
        
        # Add route efficiency score
        regional_probabilities['route_efficiency'] = (
            1 - regional_probabilities['delay_probability']
        ) * 100
        
        # Add volume categories
        regional_probabilities['volume_category'] = pd.cut(
            regional_probabilities['shipments'],
            bins=[0, 10, 50, 100, float('inf')],
            labels=['Low Volume', 'Medium Volume', 'High Volume', 'Very High Volume']
        )
        
        return regional_probabilities
    
    def _generate_metadata(self, datasets):
        """
        Generate metadata for Tableau datasets
        """
        metadata = {
            'generated_at': datetime.now().isoformat(),
            'datasets': {}
        }
        
        for name, dataset in datasets.items():
            metadata['datasets'][name] = {
                'rows': len(dataset),
                'columns': len(dataset.columns),
                'column_info': {}
            }
            
            for col in dataset.columns:
                col_info = {
                    'type': str(dataset[col].dtype),
                    'unique_values': dataset[col].nunique(),
                    'null_count': dataset[col].isnull().sum()
                }
                
                if dataset[col].dtype in ['int64', 'float64']:
                    col_info['min'] = dataset[col].min()
                    col_info['max'] = dataset[col].max()
                    col_info['mean'] = dataset[col].mean()
                
                metadata['datasets'][name]['column_info'][col] = col_info
        
        # Save metadata
        with open('data/tableau_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        print("Metadata saved to data/tableau_metadata.json")
    
    def create_tableau_workbook_config(self):
        """
        Create configuration for Tableau workbook setup
        """
        config = {
            'workbook_name': 'Delivery Delay Analytics',
            'datasources': [
                {
                    'name': 'Shipment Analysis',
                    'file': 'tableau_shipment_analysis.csv',
                    'primary_key': 'tracking_number',
                    'description': 'Comprehensive shipment data with delay analysis'
                },
                {
                    'name': 'Carrier Performance',
                    'file': 'tableau_carrier_performance.csv',
                    'primary_key': ['carrier_name', 'package_type', 'origin_region', 'destination_region'],
                    'description': 'Carrier performance metrics by route and package type'
                },
                {
                    'name': 'Regional Analysis',
                    'file': 'tableau_regional_analysis.csv',
                    'primary_key': ['origin_region', 'destination_region', 'direction'],
                    'description': 'Regional delay patterns and performance'
                },
                {
                    'name': 'Weather Impact',
                    'file': 'tableau_weather_impact.csv',
                    'primary_key': ['weather_condition_at_pickup', 'weather_condition_at_delivery', 'carrier_name'],
                    'description': 'Weather impact on delivery performance'
                },
                {
                    'name': 'Temporal Analysis',
                    'file': 'tableau_temporal_analysis.csv',
                    'primary_key': 'pickup_date',
                    'description': 'Time-based delivery performance trends'
                },
                {
                    'name': 'Predictive Insights',
                    'file': 'tableau_predictive_insights.csv',
                    'primary_key': 'tracking_number',
                    'description': 'ML model predictions and confidence scores'
                },
                {
                    'name': 'Delay Probability Map',
                    'file': 'tableau_delay_probability_map.csv',
                    'primary_key': ['origin_region', 'destination_region'],
                    'description': 'Regional delay probability mapping data'
                }
            ],
            'recommended_dashboards': [
                {
                    'name': 'Executive Dashboard',
                    'description': 'High-level KPIs and trends',
                    'datasources': ['Shipment Analysis', 'Carrier Performance', 'Temporal Analysis']
                },
                {
                    'name': 'Operational Dashboard',
                    'description': 'Detailed operational metrics',
                    'datasources': ['Regional Analysis', 'Weather Impact', 'Predictive Insights']
                },
                {
                    'name': 'Predictive Analytics',
                    'description': 'ML model insights and predictions',
                    'datasources': ['Predictive Insights', 'Delay Probability Map']
                }
            ]
        }
        
        with open('data/tableau_config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        print("Tableau configuration saved to data/tableau_config.json")
        return config

if __name__ == "__main__":
    generator = TableauDataGenerator()
    datasets = generator.generate_all_datasets()
    config = generator.create_tableau_workbook_config()
    
    print(f"\nGenerated {len(datasets)} datasets for Tableau visualization:")
    for name in datasets.keys():
        print(f"  - {name}: {len(datasets[name])} rows")
    
    print("\nTableau workbook configuration created successfully!")


