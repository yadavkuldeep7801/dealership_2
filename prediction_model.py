import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
warnings.filterwarnings('ignore')

class KPIPredictionModel:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.predictions = {}
        self.forecast_months = 3
        
    def create_features(self, data, include_seasonal=True):
        """Create features for time series prediction"""
        dates = pd.to_datetime(data['date']) if 'date' in data else data.index
        
        features = []
        feature_names = []
        
        # Time trend
        time_features = np.arange(len(dates)).reshape(-1, 1)
        features.append(time_features)
        feature_names.append('trend')
        
        if include_seasonal and len(dates) >= 12:
            # Monthly seasonality
            months = np.array([d.month for d in dates])
            for month in range(1, 13):
                seasonal_feature = (months == month).astype(int).reshape(-1, 1)
                features.append(seasonal_feature)
                feature_names.append(f'month_{month}')
        
        # Lag features (if enough data)
        if len(dates) >= 6:
            values = data['monthly_value'].values if 'monthly_value' in data else data.values
            lag_1 = np.concatenate([[values[0]], values[:-1]]).reshape(-1, 1)
            features.append(lag_1)
            feature_names.append('lag_1')
            
            if len(dates) >= 12:
                lag_12 = np.concatenate([values[:12], values[:-12]]).reshape(-1, 1)
                features.append(lag_12)
                feature_names.append('lag_12')
        
        X = np.concatenate(features, axis=1)
        return X, feature_names
    
    def train_model(self, kpi_data, kpi_id):
        """Train and select the best model for a specific KPI"""
        try:
            if isinstance(kpi_data, dict):
                data = kpi_data['data']
            else:
                data = kpi_data
            if len(data) < 4:
                print(f"Not enough data for KPI {kpi_id}. Need at least 4 data points.")
                return False
            # Prepare features and target
            X, feature_names = self.create_features(data)
            y = data['monthly_value'].values
            models = {
                'LinearRegression': LinearRegression(),
                'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
                'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
                'LightGBM': LGBMRegressor(n_estimators=100, random_state=42)
            }
            results = {}
            for name, model in models.items():
                try:
                    model.fit(X, y)
                    y_pred = model.predict(X)
                    mae = mean_absolute_error(y, y_pred)
                    rmse = np.sqrt(mean_squared_error(y, y_pred))
                    results[name] = {
                        'model': model,
                        'mae': mae,
                        'rmse': rmse,
                        'y_pred': y_pred
                    }
                except Exception as e:
                    print(f"Error training {name} for {kpi_id}: {str(e)}")
            # Select best model by RMSE
            best_model_name = min(results, key=lambda k: results[k]['rmse'])
            best = results[best_model_name]
            self.models[kpi_id] = {
                'model': best['model'],
                'feature_names': feature_names,
                'last_date': data['date'].max(),
                'last_value': y[-1],
                'training_data': data,
                'mean_value': np.mean(y),
                'std_value': np.std(y),
                'mae': best['mae'],
                'rmse': best['rmse'],
                'model_name': best_model_name
            }
            print(f"Best model for {kpi_id}: {best_model_name} - MAE: {best['mae']:.4f}, RMSE: {best['rmse']:.4f}")
            return True
        except Exception as e:
            print(f"Error training model for {kpi_id}: {str(e)}")
            return False
    
    def predict_next_months(self, kpi_id, months=3):
        """Predict next N months for a specific KPI"""
        if kpi_id not in self.models:
            print(f"No model found for KPI {kpi_id}")
            return None
            
        try:
            model_info = self.models[kpi_id]
            model = model_info['model']
            training_data = model_info.get('training_data')
            if training_data is None:
                print(f"Warning: No training_data found for {kpi_id}. Prediction skipped.")
                return None
            last_date = model_info['last_date']
            predictions = []
            prediction_dates = []
            # Extend the data for prediction
            extended_data = training_data.copy()
            for month in range(1, months + 1):
                next_date = last_date + timedelta(days=30 * month)
                prediction_dates.append(next_date)
                # Create a temporary row for feature generation
                temp_row = {
                    'date': next_date,
                    'monthly_value': model_info['last_value']  # Placeholder
                }
                temp_df = pd.concat([extended_data, pd.DataFrame([temp_row])], ignore_index=True)
                # Generate features for the new data point
                X_new, _ = self.create_features(temp_df)
                # Predict
                pred_value = model.predict(X_new[-1:])
                predictions.append(pred_value[0])
                # Add prediction to extended data for next iteration
                new_row = {
                    'date': next_date,
                    'year': next_date.year,
                    'month': next_date.month,
                    'monthly_value': pred_value[0]
                }
                extended_data = pd.concat([extended_data, pd.DataFrame([new_row])], ignore_index=True)
            self.predictions[kpi_id] = {
                'dates': prediction_dates,
                'values': predictions,
                'historical_dates': training_data['date'].tolist(),
                'historical_values': training_data['monthly_value'].tolist()
            }
            return {
                'dates': prediction_dates,
                'values': predictions
            }
        except Exception as e:
            import traceback
            print(f"Error predicting for {kpi_id}: {str(e)}")
            traceback.print_exc()
            print(f"Model info: {self.models.get(kpi_id, {})}")
            return None
    
    def get_all_predictions(self):
        """Get predictions for all trained models"""
        all_predictions = {}
        for kpi_id in self.models.keys():
            pred = self.predict_next_months(kpi_id, self.forecast_months)
            if pred:
                all_predictions[kpi_id] = pred
        return all_predictions
    
    def update_prediction_with_scenario(self, kpi_id, change_percentage, target_month_offset=1):
        """Update prediction with what-if scenario"""
        if kpi_id not in self.predictions:
            self.predict_next_months(kpi_id)
            
        if kpi_id not in self.predictions:
            return None
            
        # Create scenario prediction
        scenario_pred = self.predictions[kpi_id].copy()
        scenario_values = scenario_pred['values'].copy()
        
        # Apply change to target month and propagate effect
        if target_month_offset <= len(scenario_values):
            # Apply direct change to target month
            original_value = scenario_values[target_month_offset - 1]
            new_value = original_value * (1 + change_percentage / 100)
            scenario_values[target_month_offset - 1] = new_value
            
            # Propagate effect to subsequent months (with diminishing impact)
            for i in range(target_month_offset, len(scenario_values)):
                decay_factor = 0.8 ** (i - target_month_offset + 1)
                impact = (new_value - original_value) * decay_factor
                scenario_values[i] += impact
        
        return {
            'dates': scenario_pred['dates'],
            'original_values': self.predictions[kpi_id]['values'],
            'scenario_values': scenario_values,
            'change_percentage': change_percentage,
            'target_month': target_month_offset
        }
    
    def get_model_performance(self, kpi_id):
        """Get model performance metrics"""
        if kpi_id not in self.models:
            return None
            
        model_info = self.models[kpi_id]
        return {
            'mae': model_info.get('mae', 0),
            'rmse': model_info.get('rmse', 0),
            'data_points': len(model_info['training_data']),
            'features': model_info['feature_names']
        }
    
    def save_models(self, file_path='prediction_models.pkl'):
        """Save trained models"""
        import pickle
        # Remove non-serializable objects if any
        models_to_save = {}
        for kpi_id, model_info in self.models.items():
            models_to_save[kpi_id] = {
                'model': model_info['model'],
                'feature_names': model_info['feature_names'],
                'last_date': model_info['last_date'],
                'last_value': model_info['last_value'],
                'mae': model_info.get('mae', 0),
                'rmse': model_info.get('rmse', 0),
                'mean_value': model_info['mean_value'],
                'std_value': model_info['std_value'],
                'training_data': model_info.get('training_data')
            }
        
        with open(file_path, 'wb') as f:
            pickle.dump({'models': models_to_save, 'predictions': self.predictions}, f)
        print(f"Models saved to {file_path}")
    
    def load_models(self, file_path='prediction_models.pkl'):
        """Load trained models"""
        import pickle
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            self.models = data['models']
            self.predictions = data['predictions']
            print(f"Models loaded from {file_path}")
            return True
        except FileNotFoundError:
            print(f"File {file_path} not found")
            return False

# Simple ensemble model for better predictions
class EnsemblePredictionModel(KPIPredictionModel):
    def __init__(self):
        super().__init__()
        self.ensemble_models = {}
    
    def train_ensemble_model(self, kpi_data, kpi_id):
        """Train ensemble of models for better prediction"""
        if isinstance(kpi_data, dict):
            data = kpi_data['data']
        else:
            data = kpi_data
            
        if len(data) < 6:
            return self.train_model(kpi_data, kpi_id)
        
        try:
            # Prepare features
            X, feature_names = self.create_features(data)
            y = data['monthly_value'].values
            
            # Train multiple models
            models = {}
            
            # Linear model
            linear_model = LinearRegression()
            linear_model.fit(X, y)
            models['linear'] = linear_model
            
            # Polynomial model (if enough data)
            if len(data) >= 12:
                poly_features = PolynomialFeatures(degree=2, include_bias=False)
                X_poly = poly_features.fit_transform(X)
                poly_model = LinearRegression()
                poly_model.fit(X_poly, y)
                models['polynomial'] = (poly_model, poly_features)
            
            # Store ensemble
            self.ensemble_models[kpi_id] = {
                'models': models,
                'feature_names': feature_names,
                'last_date': data['date'].max(),
                'last_value': y[-1],
                'training_data': data,
                'mean_value': np.mean(y),
                'std_value': np.std(y)
            }
            
            # Use linear model as primary for simplicity
            self.models[kpi_id] = {
                'model': linear_model,
                'feature_names': feature_names,
                'last_date': data['date'].max(),
                'last_value': y[-1],
                'training_data': data,
                'mean_value': np.mean(y),
                'std_value': np.std(y)
            }
            
            return True
            
        except Exception as e:
            print(f"Error training ensemble model for {kpi_id}: {str(e)}")
            return False

if __name__ == "__main__":
    # Example usage
    from data_preparation import DataPreparation
    
    # Load and prepare data
    dp = DataPreparation()
    data = dp.load_data()
    processed_data = dp.clean_and_prepare()
    
    # Train models
    model = KPIPredictionModel()
    for kpi_id, kpi_data in processed_data.items():
        model.train_model(kpi_data, kpi_id)
    print("Trained models:", list(model.models.keys()))

    # Make predictions
    predictions = model.get_all_predictions()
    print("\nPredictions generated for all KPIs!")
    for kpi_id, pred in predictions.items():
        print(f"KPI: {kpi_id}, Prediction: {pred}")

    # Save models
    model.save_models('prediction_models.pkl')
    print("Models saved to prediction_models.pkl")

    # Example scenario analysis
    if processed_data:
        kpi_id = list(processed_data.keys())[0]
        scenario = model.update_prediction_with_scenario(kpi_id, 10.0, 1)
        if scenario:
            print(f"\nScenario analysis for {kpi_id}:")
            print(f"Original next month value: {scenario['original_values'][0]:.2f}")
            print(f"Scenario value (+10%): {scenario['scenario_values'][0]:.2f}")