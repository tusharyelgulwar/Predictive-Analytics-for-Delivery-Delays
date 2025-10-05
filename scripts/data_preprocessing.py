"""
Data Preprocessing and Feature Engineering for Delivery Delay Prediction
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DeliveryDataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for delivery delay prediction
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
        
    def load_data(self, connection_string):
        """
        Load data from SQL Server database
        """
        try:
            # Main query to get all shipment data with joins
            query = """
            SELECT 
                s.shipment_id,
                s.tracking_number,
                c.carrier_name,
                pt.package_type,
                pt.handling_complexity,
                pt.avg_weight_lbs,
                pt.requires_special_handling,
                r_orig.region_name as origin_region,
                r_orig.population_density as origin_population_density,
                r_dest.region_name as destination_region,
                r_dest.population_density as destination_population_density,
                s.distance_miles,
                s.package_weight_lbs,
                s.declared_value,
                s.pickup_date,
                s.scheduled_delivery_date,
                s.actual_delivery_date,
                s.is_delayed,
                s.delay_hours,
                s.weather_condition_at_pickup,
                s.weather_condition_at_delivery,
                s.is_weekend_pickup,
                s.is_weekend_delivery,
                s.is_holiday_season,
                c.reliability_score,
                c.avg_delivery_time_hours
            FROM shipments s
            JOIN carriers c ON s.carrier_id = c.carrier_id
            JOIN package_types pt ON s.package_type_id = pt.package_type_id
            JOIN regions r_orig ON s.origin_region_id = r_orig.region_id
            JOIN regions r_dest ON s.destination_region_id = r_dest.region_id
            WHERE s.actual_delivery_date IS NOT NULL
            ORDER BY s.pickup_date DESC
            """
            
            # For demo purposes, we'll create sample data
            # In production, this would connect to SQL Server
            return self._create_sample_data()
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return self._create_sample_data()
    
    def _create_sample_data(self, n_samples=5000):
        """
        Create comprehensive sample data for demonstration
        """
        np.random.seed(42)
        
        # Base data
        carriers = ['UPS', 'FedEx', 'DHL', 'USPS', 'Amazon']
        package_types = ['standard', 'express', 'overnight', 'fragile', 'hazardous']
        regions = ['Northeast', 'Southeast', 'Midwest', 'Southwest', 'West Coast', 'Mountain', 'Great Lakes', 'Gulf Coast']
        weather_conditions = ['clear', 'cloudy', 'rain', 'heavy_rain', 'snow', 'storm', 'fog']
        
        data = []
        
        for i in range(n_samples):
            # Random selections
            carrier = np.random.choice(carriers)
            package_type = np.random.choice(package_types)
            origin_region = np.random.choice(regions)
            destination_region = np.random.choice([r for r in regions if r != origin_region])
            weather_pickup = np.random.choice(weather_conditions)
            weather_delivery = np.random.choice(weather_conditions)
            
            # Generate realistic values
            distance = np.random.exponential(150) + 10
            weight = np.random.lognormal(1.5, 0.8)
            declared_value = np.random.exponential(500) + 50
            
            # Carrier reliability scores
            carrier_scores = {'UPS': 0.92, 'FedEx': 0.89, 'DHL': 0.87, 'USPS': 0.85, 'Amazon': 0.94}
            avg_delivery_times = {'UPS': 36, 'FedEx': 32, 'DHL': 48, 'USPS': 72, 'Amazon': 24}
            
            # Package handling complexity
            handling_complexity = {'standard': 1.0, 'express': 1.2, 'overnight': 1.5, 'fragile': 2.0, 'hazardous': 2.5}
            special_handling = {'standard': 0, 'express': 0, 'overnight': 0, 'fragile': 1, 'hazardous': 1}
            
            # Dates
            pickup_date = datetime.now() - timedelta(days=np.random.randint(1, 365))
            scheduled_hours = avg_delivery_times[carrier] + np.random.randint(-12, 24)
            scheduled_delivery = pickup_date + timedelta(hours=scheduled_hours)
            
            # Weekend and holiday flags
            is_weekend_pickup = pickup_date.weekday() >= 5
            is_holiday_season = pickup_date.month in [11, 12]
            
            # Calculate delay probability
            delay_prob = 0.15  # Base delay rate
            
            # Distance factor
            if distance > 300:
                delay_prob += 0.1
            if distance > 500:
                delay_prob += 0.15
            
            # Weather factor
            weather_delays = {'clear': 0, 'cloudy': 0.05, 'rain': 0.2, 'heavy_rain': 0.35, 'snow': 0.4, 'storm': 0.5, 'fog': 0.15}
            delay_prob += weather_delays[weather_pickup] + weather_delays[weather_delivery] * 0.7
            
            # Package type factor
            if package_type in ['fragile', 'hazardous']:
                delay_prob += 0.1
            
            # Carrier reliability factor
            delay_prob -= (carrier_scores[carrier] - 0.85) * 0.5
            
            # Weekend factor
            if is_weekend_pickup:
                delay_prob += 0.05
            
            # Holiday factor
            if is_holiday_season:
                delay_prob += 0.1
            
            # Determine if delayed
            is_delayed = np.random.random() < delay_prob
            
            if is_delayed:
                delay_hours = np.random.exponential(12) + 2
                actual_delivery = scheduled_delivery + timedelta(hours=delay_hours)
            else:
                delay_hours = 0
                actual_delivery = scheduled_delivery
            
            is_weekend_delivery = actual_delivery.weekday() >= 5
            
            # Population density (simplified)
            pop_density_orig = np.random.uniform(20, 500)
            pop_density_dest = np.random.uniform(20, 500)
            
            data.append({
                'shipment_id': i + 1,
                'tracking_number': f'TRK{i+1:06d}',
                'carrier_name': carrier,
                'package_type': package_type,
                'handling_complexity': handling_complexity[package_type],
                'avg_weight_lbs': weight,
                'requires_special_handling': special_handling[package_type],
                'origin_region': origin_region,
                'origin_population_density': pop_density_orig,
                'destination_region': destination_region,
                'destination_population_density': pop_density_dest,
                'distance_miles': distance,
                'package_weight_lbs': weight,
                'declared_value': declared_value,
                'pickup_date': pickup_date,
                'scheduled_delivery_date': scheduled_delivery,
                'actual_delivery_date': actual_delivery,
                'is_delayed': is_delayed,
                'delay_hours': delay_hours,
                'weather_condition_at_pickup': weather_pickup,
                'weather_condition_at_delivery': weather_delivery,
                'is_weekend_pickup': is_weekend_pickup,
                'is_weekend_delivery': is_weekend_delivery,
                'is_holiday_season': is_holiday_season,
                'reliability_score': carrier_scores[carrier],
                'avg_delivery_time_hours': avg_delivery_times[carrier]
            })
        
        return pd.DataFrame(data)
    
    def engineer_features(self, df):
        """
        Create additional features for better prediction
        """
        df = df.copy()
        
        # Time-based features
        df['pickup_hour'] = df['pickup_date'].dt.hour
        df['pickup_day_of_week'] = df['pickup_date'].dt.dayofweek
        df['pickup_month'] = df['pickup_date'].dt.month
        
        # Delivery time features
        df['scheduled_delivery_hours'] = (df['scheduled_delivery_date'] - df['pickup_date']).dt.total_seconds() / 3600
        df['actual_delivery_hours'] = (df['actual_delivery_date'] - df['pickup_date']).dt.total_seconds() / 3600
        
        # Distance-based features
        df['distance_category'] = pd.cut(df['distance_miles'], 
                                       bins=[0, 50, 100, 200, 500, float('inf')], 
                                       labels=['local', 'regional', 'medium', 'long', 'cross_country'])
        
        # Weight-based features
        df['weight_category'] = pd.cut(df['package_weight_lbs'], 
                                     bins=[0, 1, 5, 20, 50, float('inf')], 
                                     labels=['light', 'standard', 'medium', 'heavy', 'oversized'])
        
        # Value-based features
        df['high_value'] = (df['declared_value'] > df['declared_value'].quantile(0.8)).astype(int)
        
        # Weather severity
        weather_severity = {'clear': 1, 'cloudy': 2, 'rain': 3, 'heavy_rain': 4, 'snow': 4, 'storm': 5, 'fog': 3}
        df['weather_severity_pickup'] = df['weather_condition_at_pickup'].map(weather_severity)
        df['weather_severity_delivery'] = df['weather_condition_at_delivery'].map(weather_severity)
        
        # Regional features
        df['population_density_diff'] = abs(df['destination_population_density'] - df['origin_population_density'])
        df['same_region'] = (df['origin_region'] == df['destination_region']).astype(int)
        
        # Carrier-specific features
        df['carrier_express_capability'] = df['carrier_name'].isin(['FedEx', 'UPS', 'Amazon']).astype(int)
        
        # Complex interaction features
        df['weather_risk'] = df['weather_severity_pickup'] * df['weather_severity_delivery']
        df['distance_weather_risk'] = df['distance_miles'] * df['weather_risk'] / 100
        df['package_weather_risk'] = df['handling_complexity'] * df['weather_risk']
        
        return df
    
    def prepare_features(self, df):
        """
        Prepare features for machine learning
        """
        # Select features for modeling
        feature_columns = [
            'distance_miles', 'package_weight_lbs', 'declared_value',
            'handling_complexity', 'requires_special_handling',
            'origin_population_density', 'destination_population_density',
            'population_density_diff', 'same_region',
            'pickup_hour', 'pickup_day_of_week', 'pickup_month',
            'scheduled_delivery_hours', 'is_weekend_pickup', 'is_weekend_delivery',
            'is_holiday_season', 'reliability_score', 'avg_delivery_time_hours',
            'weather_severity_pickup', 'weather_severity_delivery',
            'weather_risk', 'distance_weather_risk', 'package_weather_risk',
            'high_value', 'carrier_express_capability'
        ]
        
        categorical_columns = ['carrier_name', 'package_type', 'origin_region', 'destination_region',
                             'weather_condition_at_pickup', 'weather_condition_at_delivery',
                             'distance_category', 'weight_category']
        
        # Create dummy variables for categorical features
        df_encoded = pd.get_dummies(df, columns=categorical_columns, drop_first=True)
        
        # Ensure all feature columns exist
        for col in feature_columns:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        # Select only the features we need
        all_feature_columns = feature_columns + [col for col in df_encoded.columns 
                                               if any(cat_col in col for cat_col in categorical_columns)]
        
        X = df_encoded[all_feature_columns].fillna(0)
        y = df_encoded['is_delayed'].astype(int)
        
        return X, y, all_feature_columns
    
    def fit_transform(self, X, y=None):
        """
        Fit the preprocessor and transform the data
        """
        # Scale numerical features
        X_scaled = self.scaler.fit_transform(X)
        
        self.feature_names = X.columns.tolist()
        self.is_fitted = True
        
        return pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)
    
    def transform(self, X):
        """
        Transform new data using fitted preprocessor
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming")
        
        X_scaled = self.scaler.transform(X)
        return pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)
    
    def save_preprocessor(self, filepath):
        """
        Save the fitted preprocessor
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before saving")
        
        preprocessor_data = {
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(preprocessor_data, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        """
        Load a fitted preprocessor
        """
        preprocessor_data = joblib.load(filepath)
        self.scaler = preprocessor_data['scaler']
        self.feature_names = preprocessor_data['feature_names']
        self.is_fitted = preprocessor_data['is_fitted']
        
        print(f"Preprocessor loaded from {filepath}")

if __name__ == "__main__":
    # Example usage
    preprocessor = DeliveryDataPreprocessor()
    
    # Load and process data
    df = preprocessor.load_data("dummy_connection")
    df_processed = preprocessor.engineer_features(df)
    X, y, feature_names = preprocessor.prepare_features(df_processed)
    
    # Fit and transform
    X_scaled = preprocessor.fit_transform(X, y)
    
    print(f"Data shape: {X_scaled.shape}")
    print(f"Features: {len(feature_names)}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Save preprocessor
    preprocessor.save_preprocessor('models/preprocessor.pkl')


