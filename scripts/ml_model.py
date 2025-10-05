"""
Machine Learning Model for Delivery Delay Prediction
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_auc_score, roc_curve, precision_recall_curve,
                           accuracy_score, precision_score, recall_score, f1_score)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import DeliveryDataPreprocessor

class DeliveryDelayPredictor:
    """
    Machine Learning model for predicting delivery delays
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.feature_importance = None
        self.preprocessor = DeliveryDataPreprocessor()
        self.is_trained = False
        
    def load_and_prepare_data(self):
        """
        Load and prepare data for training
        """
        print("Loading and preparing data...")
        
        # Load data
        df = self.preprocessor.load_data("dummy_connection")
        
        # Engineer features
        df_processed = self.preprocessor.engineer_features(df)
        
        # Prepare features
        X, y, feature_names = self.preprocessor.prepare_features(df_processed)
        
        # Fit preprocessor and transform data
        X_scaled = self.preprocessor.fit_transform(X, y)
        
        print(f"Data prepared: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")
        print(f"Delay rate: {y.mean():.2%}")
        
        return X_scaled, y, feature_names
    
    def train_models(self, X, y):
        """
        Train multiple models and select the best one
        """
        print("Training multiple models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Define models to test
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=self.random_state
            ),
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000
            ),
            'SVM': SVC(
                probability=True,
                random_state=self.random_state
            )
        }
        
        # Train and evaluate models
        model_scores = {}
        
        for name, model in models.items():
            print(f"Training {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            
            # Train on full training set
            model.fit(X_train, y_train)
            
            # Test predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            model_scores[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc,
                'model': model
            }
            
            print(f"{name} - CV AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
            print(f"{name} - Test AUC: {roc_auc:.3f}, F1: {f1:.3f}")
            print("-" * 50)
        
        # Store models
        self.models = model_scores
        
        # Select best model based on ROC AUC
        best_model_name = max(model_scores.keys(), key=lambda x: model_scores[x]['roc_auc'])
        self.best_model = model_scores[best_model_name]['model']
        
        print(f"Best model: {best_model_name} (AUC: {model_scores[best_model_name]['roc_auc']:.3f})")
        
        return X_test, y_test, model_scores
    
    def hyperparameter_tuning(self, X, y, model_name='Random Forest'):
        """
        Perform hyperparameter tuning for the best model
        """
        print(f"Performing hyperparameter tuning for {model_name}...")
        
        if model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(random_state=self.random_state)
            
        elif model_name == 'Gradient Boosting':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 6, 9],
                'subsample': [0.8, 0.9, 1.0]
            }
            base_model = GradientBoostingClassifier(random_state=self.random_state)
        
        else:
            print("Hyperparameter tuning not implemented for this model")
            return self.best_model
        
        # Grid search
        grid_search = GridSearchCV(
            base_model, param_grid, cv=3, scoring='roc_auc', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X, y)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.3f}")
        
        self.best_model = grid_search.best_estimator_
        return self.best_model
    
    def evaluate_model(self, X_test, y_test):
        """
        Comprehensive model evaluation
        """
        print("Evaluating model...")
        
        # Predictions
        y_pred = self.best_model.predict(X_test)
        y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
        
        # Metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        return metrics, y_pred, y_pred_proba
    
    def plot_feature_importance(self, feature_names, top_n=20):
        """
        Plot feature importance
        """
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
        else:
            print("Model doesn't support feature importance")
            return
        
        # Get top features
        indices = np.argsort(importance)[::-1][:top_n]
        
        plt.figure(figsize=(12, 8))
        plt.title(f'Top {top_n} Feature Importance')
        plt.barh(range(top_n), importance[indices])
        plt.yticks(range(top_n), [feature_names[i] for i in indices])
        plt.xlabel('Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('models/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        self.feature_importance = dict(zip([feature_names[i] for i in indices], importance[indices]))
    
    def plot_roc_curve(self, y_test, y_pred_proba):
        """
        Plot ROC curve
        """
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('visualizations/roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curve(self, y_test, y_pred_proba):
        """
        Plot Precision-Recall curve
        """
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('visualizations/precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_new_shipment(self, shipment_data):
        """
        Predict delay probability for a new shipment
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Convert to DataFrame if needed
        if isinstance(shipment_data, dict):
            df = pd.DataFrame([shipment_data])
        else:
            df = shipment_data.copy()
        
        # Engineer features
        df_processed = self.preprocessor.engineer_features(df)
        
        # Prepare features
        X, _, _ = self.preprocessor.prepare_features(df_processed)
        
        # Transform using fitted preprocessor
        X_scaled = self.preprocessor.transform(X)
        
        # Predict
        delay_probability = self.best_model.predict_proba(X_scaled)[:, 1][0]
        is_delayed = self.best_model.predict(X_scaled)[0]
        
        return {
            'delay_probability': delay_probability,
            'is_delayed': bool(is_delayed),
            'confidence': max(delay_probability, 1 - delay_probability)
        }
    
    def save_model(self, filepath='models/delivery_delay_model.pkl'):
        """
        Save the trained model and preprocessor
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.best_model,
            'preprocessor': self.preprocessor,
            'feature_importance': self.feature_importance,
            'trained_at': datetime.now(),
            'model_type': type(self.best_model).__name__
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='models/delivery_delay_model.pkl'):
        """
        Load a trained model
        """
        model_data = joblib.load(filepath)
        self.best_model = model_data['model']
        self.preprocessor = model_data['preprocessor']
        self.feature_importance = model_data.get('feature_importance')
        self.is_trained = True
        
        print(f"Model loaded from {filepath}")
        print(f"Model type: {model_data.get('model_type', 'Unknown')}")
        print(f"Trained at: {model_data.get('trained_at', 'Unknown')}")
    
    def train_full_pipeline(self):
        """
        Complete training pipeline
        """
        print("Starting full training pipeline...")
        
        # Load and prepare data
        X, y, feature_names = self.load_and_prepare_data()
        
        # Train models
        X_test, y_test, model_scores = self.train_models(X, y)
        
        # Hyperparameter tuning for best model
        best_model_name = max(model_scores.keys(), key=lambda x: model_scores[x]['roc_auc'])
        self.best_model = self.hyperparameter_tuning(X, y, best_model_name)
        
        # Evaluate model
        metrics, y_pred, y_pred_proba = self.evaluate_model(X_test, y_test)
        
        # Visualizations
        self.plot_feature_importance(feature_names)
        self.plot_roc_curve(y_test, y_pred_proba)
        self.plot_precision_recall_curve(y_test, y_pred_proba)
        
        # Save model
        self.is_trained = True
        self.save_model()
        
        print("\nTraining completed!")
        print(f"Final model performance:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.3f}")
        
        return metrics

if __name__ == "__main__":
    # Train the model
    predictor = DeliveryDelayPredictor()
    metrics = predictor.train_full_pipeline()
    
    # Example prediction
    sample_shipment = {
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
    }
    
    prediction = predictor.predict_new_shipment(sample_shipment)
    print(f"\nSample prediction: {prediction}")


