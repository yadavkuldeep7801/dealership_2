from data_preparation import DataPreparation
from prediction_model import KPIPredictionModel

if __name__ == "__main__":
    # Step 1: Prepare data
    dp = DataPreparation()
    dp.load_data()  # Loads from CSV files in data folder
    processed_data = dp.clean_and_prepare()  # Cleans and saves cleaned_dataset.csv

    # Step 2: Train models for each KPI
    model = KPIPredictionModel()
    for kpi_id, kpi_data in processed_data.items():
        model.train_model(kpi_data, kpi_id)

    # Step 3: Save trained models
    model.save_models('prediction_models.pkl')

    # Step 4: Make predictions for all KPIs
    predictions = model.get_all_predictions()
    print("\nPredictions for all KPIs:")
    for kpi_id, pred in predictions.items():
        print(f"KPI: {kpi_id}")
        print(f"Dates: {pred['dates']}")
        print(f"Predicted Values: {pred['values']}")
        print()
