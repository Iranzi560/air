# Air Quality ML Pipeline

A comprehensive machine learning pipeline for air quality prediction with data processing, exploratory analysis, model training, and an interactive dashboard.

## Project Structure

```
.
├── data_processor.py      # Data loading, merging, and preprocessing
├── eda.py                 # Exploratory data analysis with visualizations
├── model_trainer.py       # Model training and evaluation
├── dashboard.py           # Streamlit interactive dashboard
├── main.py                # Main execution script
├── requirements.txt       # Python dependencies
├── dataset_a_100k.csv     # Dataset A
├── dataset_b_100k.csv     # Dataset B
├── dataset_c_100k.csv     # Dataset C
└── README.md              # This file
```

## Features

### 1. Data Processing (`data_processor.py`)
- **Loading**: Loads multiple CSV datasets
- **Merging**: Combines datasets with duplicate handling
- **Missing Values**: Imputes missing values using mean strategy
- **Encoding**: Encodes categorical variables (if any)
- **Feature Engineering**: Creates new features:
  - Air Quality Index (composite score)
  - Temperature-Humidity interaction
  - Wind speed categories
  - PM ratio (PM2.5/PM10)
- **Scaling**: Standardizes numerical features

### 2. Exploratory Data Analysis (`eda.py`)
- Basic statistical summaries
- Correlation analysis with heatmaps
- Distribution analysis
- Target variable analysis
- Feature-target relationship visualizations
- Missing values analysis
- Automated insights generation

### 3. Model Training (`model_trainer.py`)
- **Baseline Models**:
  - Linear Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Evaluation Metrics**:
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
  - R² Score
- **Model Selection**: Automatically selects best model
- **Feature Importance**: Extracts and visualizes feature importance
- **Model Persistence**: Saves trained models to disk

### 4. Interactive Dashboard (`dashboard.py`)
- **Dataset Overview**: Statistics, preview, and column information
- **Exploratory Analysis**: Interactive visualizations
- **Model Performance**: Metrics comparison and feature importance
- **Predictions**: 
  - Single prediction with manual input
  - Batch prediction from CSV upload

## Installation

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Process Data and Train Models

Run the main pipeline to process data, perform EDA, and train models:

```bash
python main.py
```

This will:
- Load and merge the three CSV datasets
- Handle missing values and perform feature engineering
- Generate EDA visualizations and insights
- Train multiple baseline models
- Save the best model and preprocessor

**Generated Files**:
- `processed_data.csv`: Merged and processed dataset
- `preprocessor.pkl`: Fitted preprocessor
- `best_model.pkl`: Trained best model
- `model_results.pkl`: All model evaluation results
- `feature_importance.csv`: Feature importance rankings
- `correlation_heatmap.png`: Correlation visualization
- `distributions.png`: Feature distribution plots
- `target_analysis.png`: Target variable analysis
- `feature_target_relationships.png`: Feature-target relationships

### Step 2: Launch Dashboard

Start the interactive Streamlit dashboard:

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Dashboard Features

### 📊 Dataset Overview
- View dataset statistics and preview
- Column information and data types
- Statistical summaries

### 📈 Exploratory Analysis
- Target variable distribution
- Correlation heatmap
- Feature distributions
- Feature vs target relationships

### 🤖 Model Performance
- Model comparison metrics
- Performance visualizations
- Feature importance rankings

### 🔮 Make Predictions
- **Single Prediction**: Input feature values manually and get PM2.5 prediction
- **Batch Prediction**: Upload a CSV file with features and get predictions for all rows

## Model Details

The pipeline trains three baseline models:

1. **Linear Regression**: Simple linear model
2. **Random Forest**: Ensemble of decision trees (100 trees, max depth 10)
3. **Gradient Boosting**: Sequential ensemble model (100 estimators, learning rate 0.1)

The best model is selected based on test R² score and saved for use in the dashboard.

## Data Format

Expected CSV format:
- Columns: `PM10`, `NO2`, `SO2`, `CO`, `O3`, `temperature_C`, `humidity_%`, `wind_speed_m_s`, `PM2_5`
- Target variable: `PM2_5` (PM2.5 concentration)
- All features are numerical

## Customization

### Adding New Models

Edit `model_trainer.py` to add new models to the `train_baseline_models()` method:

```python
models_to_train = {
    'Your Model': YourModelClass(),
    # ... existing models
}
```

### Modifying Preprocessing

Edit `data_processor.py` to customize:
- Missing value imputation strategy
- Feature engineering logic
- Scaling methods

### Dashboard Customization

Edit `dashboard.py` to:
- Add new visualizations
- Modify page layouts
- Add new features

## Requirements

- Python 3.8+
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- streamlit >= 1.28.0
- scipy >= 1.11.0

## Notes

- The pipeline automatically handles duplicate rows across datasets
- Missing values are imputed using mean strategy
- Features are standardized using StandardScaler
- Train/test split uses 80/20 ratio with random_state=42 for reproducibility
- All models are evaluated on both training and test sets

## Troubleshooting

**Issue**: "No processed data found" in dashboard
- **Solution**: Run `python main.py` first to generate processed data

**Issue**: "No trained model found" in dashboard
- **Solution**: Ensure `best_model.pkl` exists (generated by `main.py`)

**Issue**: Import errors
- **Solution**: Install all dependencies: `pip install -r requirements.txt`

## License

This project is provided as-is for educational and research purposes.
