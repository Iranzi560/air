"""
Model Training Module
Handles model training, evaluation, and saving.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import os
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """Class for training and evaluating machine learning models."""
    
    def __init__(self, X, y, test_size=0.2, random_state=42):
        """
        Initialize ModelTrainer.
        
        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
        """
        self.X = X
        self.y = y
        self.test_size = test_size
        self.random_state = random_state
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        
    def split_data(self):
        """Split data into training and testing sets."""
        print("=" * 50)
        print("DATA SPLITTING")
        print("=" * 50)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=self.test_size, random_state=self.random_state
        )
        
        print(f"Training set: {self.X_train.shape[0]} samples, {self.X_train.shape[1]} features")
        print(f"Test set: {self.X_test.shape[0]} samples, {self.X_test.shape[1]} features")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_baseline_models(self):
        """Train multiple baseline models for comparison."""
        print("\n" + "=" * 50)
        print("MODEL TRAINING")
        print("=" * 50)
        
        if self.X_train is None:
            self.split_data()
        
        # Define models to train
        models_to_train = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=self.random_state
            )
        }
        
        # Train each model
        for name, model in models_to_train.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train, self.y_train)
            self.models[name] = model
            
            # Evaluate on training set
            train_pred = model.predict(self.X_train)
            train_mse = mean_squared_error(self.y_train, train_pred)
            train_mae = mean_absolute_error(self.y_train, train_pred)
            train_r2 = r2_score(self.y_train, train_pred)
            
            # Evaluate on test set
            test_pred = model.predict(self.X_test)
            test_mse = mean_squared_error(self.y_test, test_pred)
            test_mae = mean_absolute_error(self.y_test, test_pred)
            test_r2 = r2_score(self.y_test, test_pred)
            
            # Store results
            self.results[name] = {
                'train_mse': train_mse,
                'train_mae': train_mae,
                'train_r2': train_r2,
                'test_mse': test_mse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'predictions': test_pred
            }
            
            print(f"  Train MSE: {train_mse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}")
            print(f"  Test MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")
        
        return self.models, self.results
    
    def get_best_model(self, metric='test_r2'):
        """
        Get the best performing model based on a metric.
        
        Args:
            metric: Metric to use for comparison ('test_r2', 'test_mse', 'test_mae')
            
        Returns:
            Best model name and model object
        """
        if not self.results:
            raise ValueError("No models trained yet. Call train_baseline_models() first.")
        
        # For MSE and MAE, lower is better; for R², higher is better
        if metric in ['test_mse', 'test_mae']:
            best_model_name = min(self.results.keys(), 
                                 key=lambda x: self.results[x][metric])
        else:
            best_model_name = max(self.results.keys(), 
                                 key=lambda x: self.results[x][metric])
        
        best_model = self.models[best_model_name]
        best_score = self.results[best_model_name][metric]
        
        print(f"\nBest model: {best_model_name} ({metric}: {best_score:.4f})")
        
        return best_model_name, best_model
    
    def evaluate_model(self, model, X=None, y=None):
        """
        Evaluate a model and return metrics.
        
        Args:
            model: Trained model to evaluate
            X: Feature matrix (uses X_test if None)
            y: Target variable (uses y_test if None)
            
        Returns:
            Dictionary of evaluation metrics
        """
        if X is None:
            X = self.X_test
        if y is None:
            y = self.y_test
        
        predictions = model.predict(X)
        
        metrics = {
            'mse': mean_squared_error(y, predictions),
            'mae': mean_absolute_error(y, predictions),
            'rmse': np.sqrt(mean_squared_error(y, predictions)),
            'r2': r2_score(y, predictions)
        }
        
        return metrics, predictions
    
    def print_evaluation_summary(self):
        """Print a summary of all model evaluations."""
        print("\n" + "=" * 50)
        print("MODEL EVALUATION SUMMARY")
        print("=" * 50)
        
        if not self.results:
            print("No models have been trained yet.")
            return
        
        # Create summary DataFrame
        summary_data = []
        for name, results in self.results.items():
            summary_data.append({
                'Model': name,
                'Train R²': f"{results['train_r2']:.4f}",
                'Test R²': f"{results['test_r2']:.4f}",
                'Train MAE': f"{results['train_mae']:.4f}",
                'Test MAE': f"{results['test_mae']:.4f}",
                'Train RMSE': f"{np.sqrt(results['train_mse']):.4f}",
                'Test RMSE': f"{np.sqrt(results['test_mse']):.4f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        print("\n" + summary_df.to_string(index=False))
        
        return summary_df
    
    def save_model(self, model, filepath='best_model.pkl'):
        """
        Save a trained model to disk.
        
        Args:
            model: Model to save
            filepath: Path to save the model
        """
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"\nModel saved to {filepath}")
    
    def load_model(self, filepath='best_model.pkl'):
        """
        Load a saved model from disk.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded model
        """
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"\nModel loaded from {filepath}")
        return model
    
    def get_feature_importance(self, model, feature_names=None, top_n=10):
        """
        Get feature importance from a tree-based model.
        
        Args:
            model: Trained model (must have feature_importances_ attribute)
            feature_names: List of feature names
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importances
        """
        if not hasattr(model, 'feature_importances_'):
            print("Model does not support feature importance")
            return None
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(model.feature_importances_))]
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print(f"\nTop {top_n} Most Important Features:")
        print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
