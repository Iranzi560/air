"""
Data Processing Module
Handles loading, merging, and preprocessing of CSV datasets.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import pickle
import os


class DataProcessor:
    """Class to handle data loading, merging, and preprocessing."""
    
    def __init__(self, dataset_paths, target_column='PM2_5'):
        """
        Initialize DataProcessor.
        
        Args:
            dataset_paths: List of paths to CSV files
            target_column: Name of the target variable column
        """
        self.dataset_paths = dataset_paths
        self.target_column = target_column
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.processed_data = None
        self.feature_columns = None
        
    def load_datasets(self):
        """Load all CSV datasets."""
        datasets = []
        for i, path in enumerate(self.dataset_paths):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Dataset not found: {path}")
            df = pd.read_csv(path)
            # Add source identifier to track origin
            df['dataset_source'] = f'dataset_{chr(97+i)}'  # 'a', 'b', 'c'
            datasets.append(df)
            print(f"Loaded {path}: {df.shape[0]} rows, {df.shape[1]} columns")
        return datasets
    
    def merge_datasets(self, datasets):
        """
        Merge datasets, handling duplicates and alignment.
        
        Args:
            datasets: List of DataFrames to merge
            
        Returns:
            Merged DataFrame
        """
        # Concatenate all datasets
        merged_df = pd.concat(datasets, ignore_index=True)
        print(f"\nMerged dataset shape: {merged_df.shape}")
        
        # Check for duplicate rows (excluding source column)
        source_col = merged_df['dataset_source']
        merged_df_no_source = merged_df.drop('dataset_source', axis=1)
        
        # Find duplicates
        duplicates = merged_df_no_source.duplicated()
        num_duplicates = duplicates.sum()
        print(f"Found {num_duplicates} duplicate rows")
        
        # Remove duplicates, keeping first occurrence
        merged_df = merged_df[~duplicates].reset_index(drop=True)
        print(f"After removing duplicates: {merged_df.shape}")
        
        return merged_df
    
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with missing values handled
        """
        print("\n=== Missing Values Analysis ===")
        missing_before = df.isnull().sum()
        print("Missing values per column:")
        print(missing_before[missing_before > 0])
        
        # Separate features and target
        if self.target_column in df.columns:
            feature_cols = [col for col in df.columns 
                          if col not in [self.target_column, 'dataset_source']]
        else:
            feature_cols = [col for col in df.columns if col != 'dataset_source']
        
        # Impute missing values for numerical features
        df_imputed = df.copy()
        if len(feature_cols) > 0:
            df_imputed[feature_cols] = self.imputer.fit_transform(df[feature_cols])
        
        missing_after = df_imputed.isnull().sum()
        print(f"\nMissing values after imputation: {missing_after.sum()}")
        
        return df_imputed
    
    def encode_categorical_variables(self, df):
        """
        Encode categorical variables if any exist.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with encoded categorical variables
        """
        df_encoded = df.copy()
        
        # Check for categorical columns (excluding target and source)
        exclude_cols = [self.target_column, 'dataset_source']
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
        categorical_cols = [col for col in categorical_cols if col not in exclude_cols]
        
        if len(categorical_cols) > 0:
            print(f"\nEncoding {len(categorical_cols)} categorical variables: {categorical_cols}")
            label_encoders = {}
            
            for col in categorical_cols:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                label_encoders[col] = le
        else:
            print("\nNo categorical variables found to encode")
        
        return df_encoded
    
    def engineer_features(self, df):
        """
        Create new features from existing ones.
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with engineered features
        """
        df_engineered = df.copy()
        
        # Air quality index calculation (simplified)
        if all(col in df_engineered.columns for col in ['PM10', 'NO2', 'SO2', 'CO', 'O3']):
            # Create composite air quality score
            df_engineered['air_quality_index'] = (
                df_engineered['PM10'] * 0.3 +
                df_engineered['NO2'] * 0.2 +
                df_engineered['SO2'] * 0.15 +
                df_engineered['CO'] * 0.15 +
                df_engineered['O3'] * 0.2
            )
        
        # Weather interaction features
        if 'temperature_C' in df_engineered.columns and 'humidity_%' in df_engineered.columns:
            df_engineered['temp_humidity_interaction'] = (
                df_engineered['temperature_C'] * df_engineered['humidity_%']
            )
        
        if 'wind_speed_m_s' in df_engineered.columns:
            # Wind speed categories
            df_engineered['wind_category'] = pd.cut(
                df_engineered['wind_speed_m_s'],
                bins=[0, 5, 10, 15, float('inf')],
                labels=[0, 1, 2, 3]
            ).astype(float)
        
        # PM ratio
        if 'PM10' in df_engineered.columns and 'PM2_5' in df_engineered.columns:
            df_engineered['PM_ratio'] = (
                df_engineered['PM2_5'] / (df_engineered['PM10'] + 1e-6)
            )
        
        print(f"\nFeature engineering complete. New shape: {df_engineered.shape}")
        return df_engineered
    
    def scale_features(self, df, fit=True):
        """
        Scale numerical features using StandardScaler.
        
        Args:
            df: DataFrame to process
            fit: Whether to fit the scaler (True for training, False for prediction)
            
        Returns:
            DataFrame with scaled features
        """
        df_scaled = df.copy()
        
        # Get feature columns (exclude target and source)
        exclude_cols = [self.target_column, 'dataset_source']
        feature_cols = [col for col in df_scaled.columns if col not in exclude_cols]
        
        # Only scale numerical columns
        numerical_cols = df_scaled[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numerical_cols) > 0:
            if fit:
                df_scaled[numerical_cols] = self.scaler.fit_transform(df_scaled[numerical_cols])
                print(f"\nFitted scaler on {len(numerical_cols)} numerical features")
            else:
                df_scaled[numerical_cols] = self.scaler.transform(df_scaled[numerical_cols])
                print(f"\nTransformed {len(numerical_cols)} numerical features")
        
        self.feature_columns = numerical_cols
        return df_scaled
    
    def process(self, scale_features=True):
        """
        Complete data processing pipeline.
        
        Args:
            scale_features: Whether to scale features
            
        Returns:
            Processed DataFrame
        """
        print("=" * 50)
        print("DATA PROCESSING PIPELINE")
        print("=" * 50)
        
        # Load datasets
        datasets = self.load_datasets()
        
        # Merge datasets
        merged_df = self.merge_datasets(datasets)
        
        # Handle missing values
        merged_df = self.handle_missing_values(merged_df)
        
        # Encode categorical variables
        merged_df = self.encode_categorical_variables(merged_df)
        
        # Feature engineering
        merged_df = self.engineer_features(merged_df)
        
        # Scale features if requested
        if scale_features:
            merged_df = self.scale_features(merged_df, fit=True)
        
        self.processed_data = merged_df
        print("\n" + "=" * 50)
        print("DATA PROCESSING COMPLETE")
        print("=" * 50)
        
        return merged_df
    
    def get_features_and_target(self, df=None):
        """
        Separate features and target variable.
        
        Args:
            df: DataFrame to split (uses processed_data if None)
            
        Returns:
            X (features), y (target)
        """
        if df is None:
            df = self.processed_data
        
        if df is None:
            raise ValueError("No processed data available. Run process() first.")
        
        # Get feature columns
        exclude_cols = [self.target_column, 'dataset_source']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols]
        
        if self.target_column in df.columns:
            y = df[self.target_column]
        else:
            y = None
        
        return X, y
    
    def save_preprocessor(self, filepath='preprocessor.pkl'):
        """Save the fitted preprocessor (scaler, imputer) to disk."""
        preprocessor = {
            'scaler': self.scaler,
            'imputer': self.imputer,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column
        }
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor, f)
        print(f"\nPreprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath='preprocessor.pkl'):
        """Load a saved preprocessor from disk."""
        with open(filepath, 'rb') as f:
            preprocessor = pickle.load(f)
        self.scaler = preprocessor['scaler']
        self.imputer = preprocessor['imputer']
        self.feature_columns = preprocessor['feature_columns']
        self.target_column = preprocessor['target_column']
        print(f"\nPreprocessor loaded from {filepath}")
