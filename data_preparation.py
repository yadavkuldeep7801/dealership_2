import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataPreparation:
    def __init__(self):
        self.raw_data = None
        self.processed_data = {}
        self.kpi_list = []
        
    def load_data(self, file_paths=None):
        """Load and concatenate data from CSV files in the data folder"""
        if file_paths is None:
            file_paths = [
                'data/FS-data-80475.csv',
                'data/FS-data-80475-2025-all-months.csv'
            ]
        dfs = []
        for fp in file_paths:
            try:
                df = pd.read_csv(fp)
                dfs.append(df)
            except Exception as e:
                print(f"Error loading {fp}: {e}")
        if not dfs:
            raise ValueError("No data loaded from CSV files.")
        self.raw_data = pd.concat(dfs, ignore_index=True)
        print(f"Loaded {len(self.raw_data)} records from {len(file_paths)} files.")
        return self.raw_data
    
    def clean_and_prepare(self):
        """Clean and prepare data for analysis, save cleaned dataset"""
        if self.raw_data is None:
            raise ValueError("No data loaded. Please load data first.")
        df = self.raw_data.copy()
        # Remove rows with missing account_id or year
        df = df.dropna(subset=['account_id', 'year', 'month', 'monthly_value'])
        # Remove rows with NULL or empty english_name
        df = df[df['english_name'].notnull()]
        # Convert types
        df['year'] = df['year'].astype(int)
        df['month'] = df['month'].astype(int)
        df['monthly_value'] = pd.to_numeric(df['monthly_value'], errors='coerce')
        df['yearly_value'] = pd.to_numeric(df['yearly_value'], errors='coerce')
        # Create date column
        df['date'] = pd.to_datetime(df[['year', 'month']].assign(day=1))
        # Sort by date
        df = df.sort_values(['account_id', 'date'])
        # Save cleaned dataset
        df.to_csv('cleaned_dataset.csv', index=False)
        print("Cleaned dataset saved as cleaned_dataset.csv")
        self.raw_data = df
        # Get unique KPIs
        self.kpi_list = df['account_id'].unique().tolist()
        # Group data by KPI
        for kpi in self.kpi_list:
            kpi_data = df[df['account_id'] == kpi].copy()
            kpi_name = kpi_data['english_name'].iloc[0]
            self.processed_data[kpi] = {
                'name': kpi_name,
                'data': kpi_data,
                'values': kpi_data['monthly_value'].values,
                'dates': kpi_data['date'].values
            }
        return self.processed_data
    
    def get_statistics(self):
        """Get basic statistics of the data"""
        stats = {}
        for kpi, data in self.processed_data.items():
            values = data['values']
            stats[kpi] = {
                'name': data['name'],
                'count': len(values),
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'latest': values[-1] if len(values) > 0 else 0,
                'growth_rate': self._calculate_growth_rate(values)
            }
        return stats
    
    def _calculate_growth_rate(self, values):
        """Calculate average growth rate"""
        if len(values) < 2:
            return 0
        
        growth_rates = []
        for i in range(1, len(values)):
            if values[i-1] != 0:
                growth_rates.append((values[i] - values[i-1]) / values[i-1])
        
        return np.mean(growth_rates) * 100 if growth_rates else 0
    
    def get_data_for_kpi(self, kpi_id):
        """Get data for specific KPI"""
        return self.processed_data.get(kpi_id, {})
    
    def save_processed_data(self, file_path='processed_data.pkl'):
        """Save processed data to pickle file"""
        import pickle
        with open(file_path, 'wb') as f:
            pickle.dump(self.processed_data, f)
        print(f"Processed data saved to {file_path}")
    
    def load_processed_data(self, file_path='processed_data.pkl'):
        """Load processed data from pickle file"""
        import pickle
        try:
            with open(file_path, 'rb') as f:
                self.processed_data = pickle.load(f)
            self.kpi_list = list(self.processed_data.keys())
            print(f"Processed data loaded from {file_path}")
            return True
        except FileNotFoundError:
            print(f"File {file_path} not found")
            return False

if __name__ == "__main__":
    # Example usage
    dp = DataPreparation()
    data = dp.load_data()  # Loads from CSV files in data folder
    processed = dp.clean_and_prepare()  # Cleans and saves cleaned_dataset.csv
    stats = dp.get_statistics()
    print("Data preparation completed!")
    print(f"Number of KPIs: {len(dp.kpi_list)}")
    for kpi in dp.kpi_list:
        print(f"- {kpi}: {stats[kpi]['name']} ({stats[kpi]['count']} data points)")