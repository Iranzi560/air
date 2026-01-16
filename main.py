"""
Main Execution Script
Orchestrates data processing, EDA, model training, and saves results.
"""

import os
import pickle
import pandas as pd
from data_processor import DataProcessor
from eda import EDA
from model_trainer import ModelTrainer


def main():
    """Main execution function."""
    print("=" * 60)
    print("AIR QUALITY ML PIPELINE")
    print("=" * 60)
    
    # Configuration
    dataset_paths = [
        'dataset_a_100k.csv',
        'dataset_b_100k.csv',
        'dataset_c_100k.csv'
    ]
    target_column = 'PM2_5'
    
    # Step 1: Data Processing
    print("\n" + "=" * 60)
    print("STEP 1: DATA PROCESSING")
    print("=" * 60)
    
    processor = DataProcessor(dataset_paths, target_column=target_column)
    processed_df = processor.process(scale_features=True)
    
    # Save processed data
    processed_df.to_csv('processed_data.csv', index=False)
    print("\nProcessed data saved to 'processed_data.csv'")
    
    # Save preprocessor
    processor.save_preprocessor('preprocessor.pkl')
    
    # Step 2: Exploratory Data Analysis
    print("\n" + "=" * 60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # Use non-scaled data for EDA (more interpretable)
    processor_no_scale = DataProcessor(dataset_paths, target_column=target_column)
    processed_df_no_scale = processor_no_scale.process(scale_features=False)
    
    eda = EDA(processed_df_no_scale, target_column=target_column)
    insights = eda.run_full_eda()
    
    # Step 3: Model Training
    print("\n" + "=" * 60)
    print("STEP 3: MODEL TRAINING")
    print("=" * 60)
    
    # Get features and target
    X, y = processor.get_features_and_target()
    
    # Train models
    trainer = ModelTrainer(X, y, test_size=0.2, random_state=42)
    models, results = trainer.train_baseline_models()
    
    # Print evaluation summary
    trainer.print_evaluation_summary()
    
    # Get best model
    best_model_name, best_model = trainer.get_best_model(metric='test_r2')
    
    # Save best model
    trainer.save_model(best_model, 'best_model.pkl')
    print(f"\nBest model ({best_model_name}) saved to 'best_model.pkl'")
    
    # Save all results
    with open('model_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("Model results saved to 'model_results.pkl'")
    
    # Feature importance (if applicable)
    if hasattr(best_model, 'feature_importances_'):
        print("\n" + "=" * 60)
        print("FEATURE IMPORTANCE")
        print("=" * 60)
        feature_names = processor.feature_columns
        importance_df = trainer.get_feature_importance(best_model, feature_names, top_n=15)
        importance_df.to_csv('feature_importance.csv', index=False)
        print("Feature importance saved to 'feature_importance.csv'")
    
    # Final summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - processed_data.csv: Merged and processed dataset")
    print("  - preprocessor.pkl: Fitted preprocessor (scaler, imputer)")
    print("  - best_model.pkl: Trained best model")
    print("  - model_results.pkl: All model evaluation results")
    print("  - feature_importance.csv: Feature importance rankings")
    print("  - correlation_heatmap.png: Correlation visualization")
    print("  - distributions.png: Feature distribution plots")
    print("  - target_analysis.png: Target variable analysis")
    print("  - feature_target_relationships.png: Feature-target relationships")
    print("\nTo launch the dashboard, run:")
    print("  streamlit run dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
