"""
Comprehensive Model Evaluation and Visualization for Delivery Delay Prediction
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_auc_score, roc_curve, precision_recall_curve,
                           accuracy_score, precision_score, recall_score, f1_score,
                           average_precision_score)
from sklearn.calibration import calibration_curve
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """
    Comprehensive model evaluation and visualization
    """
    
    def __init__(self, model, preprocessor, feature_names):
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names
        
    def comprehensive_evaluation(self, X_test, y_test, X_train=None, y_train=None):
        """
        Perform comprehensive model evaluation
        """
        print("Performing comprehensive model evaluation...")
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate all metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Generate visualizations
        self._create_evaluation_plots(y_test, y_pred, y_pred_proba)
        
        # Feature analysis
        self._analyze_feature_importance()
        
        # Error analysis
        self._analyze_errors(X_test, y_test, y_pred, y_pred_proba)
        
        # Calibration analysis
        self._analyze_calibration(y_test, y_pred_proba)
        
        return metrics
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """
        Calculate comprehensive evaluation metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'average_precision': average_precision_score(y_true, y_pred_proba),
            'specificity': self._calculate_specificity(y_true, y_pred),
            'balanced_accuracy': (recall_score(y_true, y_pred) + self._calculate_specificity(y_true, y_pred)) / 2
        }
        
        print("Model Performance Metrics:")
        print("-" * 40)
        for metric, value in metrics.items():
            print(f"{metric.replace('_', ' ').title()}: {value:.4f}")
        
        return metrics
    
    def _calculate_specificity(self, y_true, y_pred):
        """
        Calculate specificity (True Negative Rate)
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0
    
    def _create_evaluation_plots(self, y_test, y_pred, y_pred_proba):
        """
        Create comprehensive evaluation plots
        """
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Comprehensive Model Evaluation', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                       label=f'ROC curve (AUC = {roc_auc:.3f})')
        axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC Curve')
        axes[0, 1].legend(loc="lower right")
        axes[0, 1].grid(True)
        
        # 3. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        avg_precision = average_precision_score(y_test, y_pred_proba)
        axes[0, 2].plot(recall, precision, color='blue', lw=2,
                       label=f'PR curve (AP = {avg_precision:.3f})')
        axes[0, 2].set_xlim([0.0, 1.0])
        axes[0, 2].set_ylim([0.0, 1.05])
        axes[0, 2].set_xlabel('Recall')
        axes[0, 2].set_ylabel('Precision')
        axes[0, 2].set_title('Precision-Recall Curve')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
        
        # 4. Prediction Distribution
        axes[1, 0].hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, label='No Delay', color='green')
        axes[1, 0].hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, label='Delay', color='red')
        axes[1, 0].set_xlabel('Predicted Probability')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Prediction Probability Distribution')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # 5. Metrics Comparison
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity']
        values = [
            accuracy_score(y_test, y_pred),
            precision_score(y_test, y_pred),
            recall_score(y_test, y_pred),
            f1_score(y_test, y_pred),
            self._calculate_specificity(y_test, y_pred)
        ]
        bars = axes[1, 1].bar(metrics, values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum'])
        axes[1, 1].set_title('Performance Metrics')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_ylim([0, 1])
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        # 6. Feature Importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            top_features = np.argsort(importance)[-10:]
            axes[1, 2].barh(range(len(top_features)), importance[top_features])
            axes[1, 2].set_yticks(range(len(top_features)))
            axes[1, 2].set_yticklabels([self.feature_names[i] for i in top_features])
            axes[1, 2].set_xlabel('Importance')
            axes[1, 2].set_title('Top 10 Feature Importance')
        else:
            axes[1, 2].text(0.5, 0.5, 'Feature Importance\nNot Available', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
            axes[1, 2].set_title('Feature Importance')
        
        plt.tight_layout()
        plt.savefig('visualizations/comprehensive_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _analyze_feature_importance(self):
        """
        Analyze and visualize feature importance
        """
        if not hasattr(self.model, 'feature_importances_'):
            print("Model doesn't support feature importance analysis")
            return
        
        importance = self.model.feature_importances_
        
        # Create feature importance DataFrame
        feature_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(12, 8))
        top_features = feature_df.head(20)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title('Top 20 Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('visualizations/feature_importance_detailed.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nTop 10 Most Important Features:")
        print("-" * 40)
        for i, (_, row) in enumerate(top_features.head(10).iterrows(), 1):
            print(f"{i:2d}. {row['feature']:<30} {row['importance']:.4f}")
    
    def _analyze_errors(self, X_test, y_test, y_pred, y_pred_proba):
        """
        Analyze prediction errors
        """
        # Create error analysis DataFrame
        error_df = X_test.copy()
        error_df['actual'] = y_test
        error_df['predicted'] = y_pred
        error_df['probability'] = y_pred_proba
        error_df['error_type'] = self._classify_errors(y_test, y_pred, y_pred_proba)
        
        # Analyze error patterns
        print("\nError Analysis:")
        print("-" * 40)
        error_counts = error_df['error_type'].value_counts()
        for error_type, count in error_counts.items():
            print(f"{error_type}: {count} ({count/len(error_df):.2%})")
        
        # Plot error analysis
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Error Analysis', fontsize=16, fontweight='bold')
        
        # Error type distribution
        error_counts.plot(kind='bar', ax=axes[0, 0], color='lightcoral')
        axes[0, 0].set_title('Error Type Distribution')
        axes[0, 0].set_xlabel('Error Type')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Probability distribution by error type
        for error_type in error_df['error_type'].unique():
            subset = error_df[error_df['error_type'] == error_type]['probability']
            axes[0, 1].hist(subset, alpha=0.6, label=error_type, bins=20)
        axes[0, 1].set_title('Probability Distribution by Error Type')
        axes[0, 1].set_xlabel('Predicted Probability')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Confidence vs Error Rate
        confidence_bins = pd.cut(error_df['probability'], bins=10)
        error_rate_by_confidence = error_df.groupby(confidence_bins).apply(
            lambda x: (x['error_type'] != 'Correct').mean()
        )
        axes[1, 0].plot(range(len(error_rate_by_confidence)), error_rate_by_confidence.values, 'o-')
        axes[1, 0].set_title('Error Rate by Confidence Level')
        axes[1, 0].set_xlabel('Confidence Bin')
        axes[1, 0].set_ylabel('Error Rate')
        axes[1, 0].grid(True)
        
        # Feature importance vs error correlation (if applicable)
        if hasattr(self.model, 'feature_importances_'):
            # This is a simplified analysis - in practice, you'd want more sophisticated correlation analysis
            axes[1, 1].text(0.5, 0.5, 'Feature-Error Correlation\nAnalysis', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Feature-Error Correlation')
        
        plt.tight_layout()
        plt.savefig('visualizations/error_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _classify_errors(self, y_true, y_pred, y_pred_proba):
        """
        Classify different types of errors
        """
        errors = []
        for i in range(len(y_true)):
            if y_true[i] == y_pred[i]:
                errors.append('Correct')
            elif y_true[i] == 1 and y_pred[i] == 0:
                if y_pred_proba[i] < 0.3:
                    errors.append('False Negative (Low Confidence)')
                else:
                    errors.append('False Negative (High Confidence)')
            elif y_true[i] == 0 and y_pred[i] == 1:
                if y_pred_proba[i] > 0.7:
                    errors.append('False Positive (High Confidence)')
                else:
                    errors.append('False Positive (Low Confidence)')
        return errors
    
    def _analyze_calibration(self, y_test, y_pred_proba):
        """
        Analyze model calibration
        """
        # Calibration curve
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_test, y_pred_proba, n_bins=10
        )
        
        plt.figure(figsize=(10, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", 
                label=f"Model (AUC = {roc_auc_score(y_test, y_pred_proba):.3f})")
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.ylabel("Fraction of positives")
        plt.xlabel("Mean predicted probability")
        plt.title("Calibration Plot")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('visualizations/calibration_plot.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_interactive_dashboard(self, X_test, y_test, y_pred_proba):
        """
        Create interactive dashboard using Plotly
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('ROC Curve', 'Precision-Recall Curve', 
                          'Probability Distribution', 'Confusion Matrix'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        fig.add_trace(
            go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={roc_auc:.3f})',
                      line=dict(color='darkorange', width=2)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random',
                      line=dict(color='navy', dash='dash')),
            row=1, col=1
        )
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        avg_precision = average_precision_score(y_test, y_pred_proba)
        fig.add_trace(
            go.Scatter(x=recall, y=precision, mode='lines', 
                      name=f'PR (AP={avg_precision:.3f})',
                      line=dict(color='blue', width=2)),
            row=1, col=2
        )
        
        # Probability Distribution
        fig.add_trace(
            go.Histogram(x=y_pred_proba[y_test == 0], name='No Delay', 
                        opacity=0.7, nbinsx=30),
            row=2, col=1
        )
        fig.add_trace(
            go.Histogram(x=y_pred_proba[y_test == 1], name='Delay', 
                        opacity=0.7, nbinsx=30),
            row=2, col=1
        )
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, (y_pred_proba > 0.5).astype(int))
        fig.add_trace(
            go.Heatmap(z=cm, text=cm, texttemplate="%{text}", 
                      textfont={"size": 20}, colorscale='Blues'),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="Interactive Model Evaluation Dashboard",
            showlegend=True,
            height=800
        )
        
        # Save interactive dashboard
        fig.write_html('visualizations/interactive_dashboard.html')
        print("Interactive dashboard saved to visualizations/interactive_dashboard.html")
        
        return fig

def run_comprehensive_evaluation():
    """
    Run comprehensive evaluation pipeline
    """
    from ml_model import DeliveryDelayPredictor
    
    # Load trained model
    predictor = DeliveryDelayPredictor()
    predictor.load_model()
    
    # Load test data
    X_test, y_test, _ = predictor.load_and_prepare_data()
    X_test = X_test.sample(n=min(1000, len(X_test)), random_state=42)
    y_test = y_test.loc[X_test.index]
    
    # Create evaluator
    evaluator = ModelEvaluator(predictor.best_model, predictor.preprocessor, X_test.columns.tolist())
    
    # Run evaluation
    metrics = evaluator.comprehensive_evaluation(X_test, y_test)
    
    # Create interactive dashboard
    y_pred_proba = predictor.best_model.predict_proba(X_test)[:, 1]
    evaluator.create_interactive_dashboard(X_test, y_test, y_pred_proba)
    
    return metrics

if __name__ == "__main__":
    metrics = run_comprehensive_evaluation()
    print("\nEvaluation completed successfully!")


