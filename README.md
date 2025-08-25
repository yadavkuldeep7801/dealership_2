# Dealership KPI Analytics & Prediction Dashboard

## Overview
This project provides a robust, production-ready analytics and prediction dashboard for dealership KPIs. It leverages real dealership data, advanced regression models, and interactive visualizations to enable data-driven decision making.

## Features
- **Data Preparation**: Cleans and preprocesses real dealership data for analysis and modeling.
- **Model Training & Selection**: Trains multiple regression models (Random Forest, XGBoost, LightGBM) for each KPI, selects the best model based on RMSE, and saves models for future use.
- **Prediction Dashboard**: Loads pretrained models, generates predictions for KPIs, and visualizes results.
- **Correlation Analysis**: Calculates correlations and impact factors between KPIs, with robust sampling and heatmap visualizations.
- **Interactive Dash App**: Provides a web-based dashboard for exploring predictions, scenario analysis, and KPI relationships. Robust to missing models/data and does not retrain models in production.

## File Structure
- `data_preparation.py`: Loads, cleans, and saves dealership data. Groups by KPI and prepares data for modeling.
- `prediction_model.py`: Trains, selects, saves, and loads regression models for each KPI. Includes robust error handling and diagnostics.
- `correlation_analysis.py`: Performs correlation analysis, calculates impact factors, and generates heatmap visualizations.
- `predicted_dashboard.py`: Loads models, generates predictions, saves dashboard data, and creates SVG charts.
- `dash_app.py`: Loads processed data and pretrained models, sets up interactive dashboard with dropdowns, sliders, scenario analysis, and summary tables.
- `requirements.txt`: Lists all required Python packages.
- `README.md`: This documentation file.
- `cleaned_dataset.csv`: Output of cleaned dealership data.
- `predicted_kpi_dashboard.csv`, `predicted_kpi_dashboard.svg`: Output files for predicted KPI dashboard.
- `correlation_heatmap.svg`, `Correlational_analysis of 500 KPIs.png`: Output files for correlation analysis visualizations.
- `data/`: Contains raw dealership data files.
- `prediction_models.pkl`: Pickle file containing all trained models for KPIs.

## Usage
### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Prepare Data
Run the data preparation script to clean and preprocess raw data:
```powershell
python data_preparation.py
```
Output: `cleaned_dataset.csv`

### 3. Train & Save Models
Train regression models for each KPI and save them:
```powershell
python prediction_model.py
```
Output: `prediction_models.pkl`

### 4. Run Correlation Analysis
Analyze correlations and generate visualizations:
```powershell
python correlation_analysis.py
```
Output: `correlation_heatmap.svg`, `Correlational_analysis of 500 KPIs.png`

### 5. Generate Predicted Dashboard Data
Create predictions and dashboard charts:
```powershell
python predicted_dashboard.py
```
Output: `predicted_kpi_dashboard.csv`, `predicted_kpi_dashboard.svg`

### 6. Launch Interactive Dash App
Start the web dashboard for interactive exploration:
```powershell
python dash_app.py
```
Access at: [http://127.0.0.1:8050](http://127.0.0.1:8050)

## Model Selection Logic
- For each KPI, three models are trained: Random Forest, XGBoost, LightGBM.
- The best model is selected based on lowest RMSE on validation data.
- All models and their training data are saved in `prediction_models.pkl` for robust loading and prediction.
- The dashboard only uses pretrained models and does not retrain in production.

## Error Handling & Diagnostics
- If a KPI model is missing training data, prediction is skipped and a warning is printed.
- The Dash app prints errors if no models are loaded and does not attempt retraining.
- All scripts include robust error handling and fallback logic for missing data/models.

## Data Flow
1. Raw data (`data/FS-data-80475.csv`, etc.) → `data_preparation.py` → `cleaned_dataset.csv`
2. Cleaned data → `prediction_model.py` → `prediction_models.pkl`
3. Models + cleaned data → `predicted_dashboard.py` → `predicted_kpi_dashboard.csv`, `predicted_kpi_dashboard.svg`
4. Cleaned data + models → `correlation_analysis.py` → `correlation_heatmap.svg`, `Correlational_analysis of 500 KPIs.png`
5. All outputs → `dash_app.py` → Interactive dashboard

## Advanced Features
- **Scenario Analysis**: Adjust input features to see predicted impact on KPIs.
- **Heatmaps & Visualizations**: Explore KPI relationships and impact factors visually.
- **Summary Tables**: View predicted values, model diagnostics, and correlation summaries.
- **Robustness**: All scripts and dashboards are robust to missing data/models and provide clear diagnostics.

## Troubleshooting
- If you see warnings about missing `training_data`, retrain and save models for those KPIs using `prediction_model.py`.
- If the dashboard shows zero data, ensure all required models are present in `prediction_models.pkl`.
- For any errors, check the console output for diagnostics and follow the recommended steps.

## License
This project is provided for educational and analytical purposes. Please contact the author for commercial use or redistribution.

