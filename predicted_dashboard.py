import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from prediction_model import KPIPredictionModel
from data_preparation import DataPreparation

# Load processed data and models
if __name__ == "__main__":
    dp = DataPreparation()
    dp.load_data()
    processed_data = dp.clean_and_prepare()

    model = KPIPredictionModel()
    loaded = model.load_models('prediction_models.pkl')
    print("Loaded models:", list(model.models.keys()))
    if not model.models:
        print("No models loaded. Please run the training workflow and save models using model.save_models('prediction_models.pkl') before running this dashboard script.")
    predictions = model.get_all_predictions()
    print("Predictions output:", predictions)

    dashboard_data = []
    for kpi_id, pred in predictions.items():
        if pred and 'dates' in pred and 'values' in pred:
            for date, value in zip(pred['dates'], pred['values']):
                dashboard_data.append({
                    'KPI': kpi_id,
                    'Date': date,
                    'Predicted Value': value
                })
    print(f"Dashboard data length: {len(dashboard_data)}")
    if not dashboard_data:
        print("No predicted data available. Attempting to retrain models...")
        # Fallback: retrain and predict
        from data_preparation import DataPreparation
        dp = DataPreparation()
        dp.load_data()
        processed_data = dp.clean_and_prepare()
        model = KPIPredictionModel()
        for kpi_id, kpi_data in processed_data.items():
            model.train_model(kpi_data, kpi_id)
        predictions = model.get_all_predictions()
        dashboard_data = []
        for kpi_id, pred in predictions.items():
            if pred and 'dates' in pred and 'values' in pred:
                for date, value in zip(pred['dates'], pred['values']):
                    dashboard_data.append({
                        'KPI': kpi_id,
                        'Date': date,
                        'Predicted Value': value
                    })
        print(f"Dashboard data length after retrain: {len(dashboard_data)}")
    if dashboard_data:
        df_dashboard = pd.DataFrame(dashboard_data)
        print("Dashboard DataFrame columns:", df_dashboard.columns.tolist())
        # Plot predicted values for top 5 KPIs
        top_kpis = df_dashboard['KPI'].value_counts().index[:5]
        plt.figure(figsize=(14, 8))
        for kpi in top_kpis:
            df_kpi = df_dashboard[df_dashboard['KPI'] == kpi]
            plt.plot(df_kpi['Date'], df_kpi['Predicted Value'], marker='o', label=kpi)
        plt.title('Predicted KPI Values (Top 5 KPIs)')
        plt.xlabel('Date')
        plt.ylabel('Predicted Value')
        plt.legend()
        plt.tight_layout()
        plt.savefig('predicted_kpi_dashboard.svg', format='svg')
        plt.close()
        print('Dashboard chart saved as predicted_kpi_dashboard.svg')

        # Optional: Save dashboard data to CSV
        df_dashboard.to_csv('predicted_kpi_dashboard.csv', index=False)
        print('Dashboard data saved as predicted_kpi_dashboard.csv')
