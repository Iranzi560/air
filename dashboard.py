"""
Streamlit Dashboard
Interactive dashboard for data visualization and model predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from data_processor import DataProcessor
from model_trainer import ModelTrainer

# Page configuration
st.set_page_config(
    page_title="Air Quality ML Dashboard",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load and cache the processed data."""
    if os.path.exists('processed_data.csv'):
        return pd.read_csv('processed_data.csv')
    return None


@st.cache_resource
def load_model():
    """Load and cache the trained model."""
    if os.path.exists('best_model.pkl'):
        with open('best_model.pkl', 'rb') as f:
            return pickle.load(f)
    return None


@st.cache_resource
def load_preprocessor():
    """Load and cache the preprocessor."""
    if os.path.exists('preprocessor.pkl'):
        try:
            with open('preprocessor.pkl', 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            st.error(f"Error loading preprocessor: {e}")
            return None
    return None


def main():
    """Main dashboard function."""
    # Header
    st.markdown('<h1 class="main-header">🌬️ Air Quality ML Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose a page",
        ["📊 Dataset Overview", "📈 Exploratory Analysis", "🤖 Model Performance", "🔮 Make Predictions"]
    )
    
    # Load data
    df = load_data()
    model = load_model()
    preprocessor = load_preprocessor()
    
    if df is None:
        st.error("⚠️ No processed data found. Please run the main script first to process the data.")
        st.info("Run: `python main.py` to process data and train models.")
        return
    
    # Page routing
    if page == "📊 Dataset Overview":
        show_dataset_overview(df)
    elif page == "📈 Exploratory Analysis":
        show_exploratory_analysis(df)
    elif page == "🤖 Model Performance":
        show_model_performance(model, preprocessor)
    elif page == "🔮 Make Predictions":
        show_predictions(model, preprocessor, df)


def show_dataset_overview(df):
    """Display dataset overview statistics."""
    st.header("📊 Dataset Overview")
    
    # Basic statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", f"{len(df):,}")
    
    with col2:
        st.metric("Total Features", f"{len(df.columns):,}")
    
    with col3:
        if 'PM2_5' in df.columns:
            st.metric("Mean PM2.5", f"{df['PM2_5'].mean():.2f}")
    
    with col4:
        if 'PM2_5' in df.columns:
            st.metric("Std PM2.5", f"{df['PM2_5'].std():.2f}")
    
    st.divider()
    
    # Dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(df.head(100), use_container_width=True)
    
    # Column information
    st.subheader("Column Information")
    col_info = pd.DataFrame({
        'Column': df.columns,
        'Data Type': df.dtypes,
        'Non-Null Count': df.count().values,
        'Null Count': df.isnull().sum().values
    })
    st.dataframe(col_info, use_container_width=True)
    
    # Statistical summary
    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)


def show_exploratory_analysis(df):
    """Display exploratory data analysis visualizations."""
    st.header("📈 Exploratory Data Analysis")
    
    # Target variable analysis
    if 'PM2_5' in df.columns:
        st.subheader("Target Variable Distribution")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Histogram
        axes[0].hist(df['PM2_5'], bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('PM2.5')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('PM2.5 Distribution')
        axes[0].axvline(df['PM2_5'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df["PM2_5"].mean():.2f}')
        axes[0].legend()
        
        # Box plot
        axes[1].boxplot(df['PM2_5'], vert=True)
        axes[1].set_ylabel('PM2.5')
        axes[1].set_title('PM2.5 Box Plot')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numerical_cols) > 0:
        corr_matrix = df[numerical_cols].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True, linewidths=1, ax=ax)
        ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # Feature distributions
    st.subheader("Feature Distributions")
    feature_cols = [col for col in df.columns 
                   if col not in ['PM2_5', 'dataset_source'] and df[col].dtype in [np.float64, np.int64]]
    
    selected_features = st.multiselect(
        "Select features to visualize",
        feature_cols,
        default=feature_cols[:6] if len(feature_cols) >= 6 else feature_cols
    )
    
    if selected_features:
        n_cols = 3
        n_rows = (len(selected_features) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten() if len(selected_features) > 1 else [axes]
        
        for idx, feature in enumerate(selected_features[:len(axes)]):
            ax = axes[idx]
            df[feature].hist(bins=50, ax=ax, edgecolor='black', alpha=0.7)
            ax.set_xlabel(feature)
            ax.set_ylabel('Frequency')
            ax.set_title(f'Distribution of {feature}')
        
        # Hide unused subplots
        for idx in range(len(selected_features), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # Feature vs Target relationships
    if 'PM2_5' in df.columns and len(feature_cols) > 0:
        st.subheader("Feature vs Target Relationships")
        selected_feature = st.selectbox("Select a feature", feature_cols)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(df[selected_feature], df['PM2_5'], alpha=0.5, s=10)
        ax.set_xlabel(selected_feature)
        ax.set_ylabel('PM2.5')
        ax.set_title(f'{selected_feature} vs PM2.5')
        
        # Add trend line
        z = np.polyfit(df[selected_feature].dropna(), 
                      df.loc[df[selected_feature].notna(), 'PM2_5'], 1)
        p = np.poly1d(z)
        ax.plot(df[selected_feature].sort_values(), 
               p(df[selected_feature].sort_values()), "r--", alpha=0.8, linewidth=2)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


def show_model_performance(model, preprocessor):
    """Display model performance metrics."""
    st.header("🤖 Model Performance")
    
    if model is None:
        st.error("⚠️ No trained model found. Please run the main script first.")
        st.info("Run: `python main.py` to train models.")
        return
    
    # Load evaluation results if available
    if os.path.exists('model_results.pkl'):
        with open('model_results.pkl', 'rb') as f:
            results = pickle.load(f)
        
        st.subheader("Model Comparison")
        
        # Create metrics DataFrame
        metrics_data = []
        for name, res in results.items():
            metrics_data.append({
                'Model': name,
                'Train R²': f"{res['train_r2']:.4f}",
                'Test R²': f"{res['test_r2']:.4f}",
                'Train MAE': f"{res['train_mae']:.4f}",
                'Test MAE': f"{res['test_mae']:.4f}",
                'Train RMSE': f"{np.sqrt(res['train_mse']):.4f}",
                'Test RMSE': f"{np.sqrt(res['test_mse']):.4f}"
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)
        
        # Visualization of metrics
        st.subheader("Performance Metrics Visualization")
        
        metric_to_plot = st.selectbox("Select metric to visualize", 
                                     ['Test R²', 'Test MAE', 'Test RMSE'])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        models = metrics_df['Model'].values
        if metric_to_plot == 'Test R²':
            values = [float(v) for v in metrics_df['Test R²'].values]
        elif metric_to_plot == 'Test MAE':
            values = [float(v) for v in metrics_df['Test MAE'].values]
        else:
            values = [float(v) for v in metrics_df['Test RMSE'].values]
        
        bars = ax.bar(models, values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_ylabel(metric_to_plot)
        ax.set_title(f'Model Comparison: {metric_to_plot}')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        # Feature importance (if available)
        if hasattr(model, 'feature_importances_') and preprocessor:
            st.subheader("Feature Importance")
            feature_names = preprocessor.get('feature_columns', [])
            if feature_names:
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False).head(15)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.barh(importance_df['Feature'], importance_df['Importance'])
                ax.set_xlabel('Importance')
                ax.set_title('Top 15 Feature Importances')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
    else:
        st.info("Model evaluation results not found. Run the main script to generate results.")


def show_predictions(model, preprocessor, df):
    """Allow users to input data and see predictions."""
    st.header("🔮 Make Predictions")
    
    if model is None or preprocessor is None:
        st.error("⚠️ Model or preprocessor not found. Please run the main script first.")
        return
    
    st.subheader("Input Features")
    
    # Get feature columns from preprocessor
    feature_columns = preprocessor.get('feature_columns', [])
    
    if not feature_columns:
        # Fallback: get numerical columns excluding target
        feature_columns = [col for col in df.columns 
                          if col not in ['PM2_5', 'dataset_source'] 
                          and df[col].dtype in [np.float64, np.int64]]
    
    # Create input form
    input_data = {}
    
    # Organize inputs in columns
    n_cols = 3
    cols = st.columns(n_cols)
    
    for idx, feature in enumerate(feature_columns):
        col_idx = idx % n_cols
        with cols[col_idx]:
            # Get default value from dataset
            default_val = df[feature].mean() if feature in df.columns else 0.0
            min_val = float(df[feature].min()) if feature in df.columns else 0.0
            max_val = float(df[feature].max()) if feature in df.columns else 100.0
            
            input_data[feature] = st.number_input(
                feature,
                min_value=min_val,
                max_value=max_val,
                value=float(default_val),
                step=0.1
            )
    
    # Prediction button
    if st.button("🔮 Predict PM2.5", type="primary", use_container_width=True):
        try:
            # Prepare input data
            input_df = pd.DataFrame([input_data])
            
            # Reorder columns to match training data
            input_df = input_df[feature_columns]
            
            # Apply preprocessing
            scaler = preprocessor.get('scaler')
            if scaler:
                input_scaled = scaler.transform(input_df)
            else:
                input_scaled = input_df.values
            
            # Make prediction
            prediction = model.predict(input_scaled)[0]
            
            # Display result
            st.success(f"### Predicted PM2.5: **{prediction:.2f}**")
            
            # Show comparison with dataset statistics
            if 'PM2_5' in df.columns:
                st.info(f"""
                **Context:**
                - Dataset mean PM2.5: {df['PM2_5'].mean():.2f}
                - Dataset std PM2.5: {df['PM2_5'].std():.2f}
                - Your prediction: {prediction:.2f}
                - Difference from mean: {prediction - df['PM2_5'].mean():.2f}
                """)
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
    
    # Batch prediction option
    st.divider()
    st.subheader("Batch Prediction")
    
    uploaded_file = st.file_uploader("Upload CSV file with features", type=['csv'])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write("Uploaded data preview:")
            st.dataframe(batch_df.head())
            
            if st.button("🔮 Predict Batch", type="primary"):
                # Ensure all required columns are present
                missing_cols = set(feature_columns) - set(batch_df.columns)
                if missing_cols:
                    st.error(f"Missing columns: {missing_cols}")
                else:
                    # Prepare data
                    batch_input = batch_df[feature_columns]
                    
                    # Apply preprocessing
                    scaler = preprocessor.get('scaler')
                    if scaler:
                        batch_scaled = scaler.transform(batch_input)
                    else:
                        batch_scaled = batch_input.values
                    
                    # Make predictions
                    predictions = model.predict(batch_scaled)
                    
                    # Add predictions to dataframe
                    result_df = batch_df.copy()
                    result_df['Predicted_PM2_5'] = predictions
                    
                    st.success(f"Predictions complete! Generated {len(predictions)} predictions.")
                    st.dataframe(result_df, use_container_width=True)
                    
                    # Download button
                    csv = result_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Predictions CSV",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"Error processing batch file: {str(e)}")


if __name__ == "__main__":
    main()
