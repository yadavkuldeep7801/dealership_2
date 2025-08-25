import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

class KPICorrelationAnalysis:
    def plot_correlation_heatmap(self, file_path='correlation_heatmap.svg'):
        """Plot and save a heatmap of the correlation matrix as SVG."""
        if not self.correlation_matrix:
            print("No correlation matrix found. Run calculate_correlations first.")
            return
        matrix = self.correlation_matrix['matrix']
        kpi_names = self.correlation_matrix['kpi_names']
        plt.figure(figsize=(12, 10))
        sns.heatmap(matrix, xticklabels=kpi_names, yticklabels=kpi_names, cmap='coolwarm', center=0)
        plt.title('KPI Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(file_path, format='svg')
        plt.close()
        print(f"Correlation heatmap saved as {file_path}")
    def calculate_impact_factors(self, processed_data):
        """Calculate impact factors for KPI relationships, handling zero/NaN mean."""
        relationships = self.kpi_relationships
        impact_factors = {}
        for kpi_id, kpi_info in relationships.items():
            kpi_values = np.array(processed_data[kpi_id]['values'])
            mean_kpi = np.nanmean(kpi_values)
            std_kpi = np.nanstd(kpi_values)
            kpi_volatility = std_kpi / mean_kpi if mean_kpi != 0 else 0

            impacts = []
            for related_kpi in kpi_info.get('related_kpis', []):
                related_id = related_kpi['kpi_id']
                correlation = related_kpi['correlation']
                related_values = np.array(processed_data[related_id]['values'])
                mean_related = np.nanmean(related_values)
                std_related = np.nanstd(related_values)
                related_volatility = std_related / mean_related if mean_related != 0 else 0
                impact_factor = abs(correlation) * (related_volatility / (kpi_volatility + 1e-6)) if kpi_volatility != 0 else 0
                impacts.append({
                    'target_kpi': related_id,
                    'target_name': related_kpi['kpi_name'],
                    'correlation': correlation,
                    'impact_factor': impact_factor,
                    'expected_change_ratio': correlation
                })
            impact_factors[kpi_id] = {
                'kpi_name': kpi_info['kpi_name'],
                'volatility': kpi_volatility,
                'impacts': sorted(impacts, key=lambda x: abs(x['impact_factor']), reverse=True)
            }
        self.impact_factors = impact_factors
        return impact_factors
    def __init__(self):
        self.correlation_matrix = {}
        self.correlation_strength = {}
        self.kpi_relationships = {}
        self.impact_factors = {}
        
    def calculate_correlations(self, processed_data):
        """Calculate correlation matrix between all KPIs"""
        kpi_ids = list(processed_data.keys())
        kpi_names = [processed_data[kpi]['name'] for kpi in kpi_ids]
        
        # Prepare data matrix
        max_length = max(len(processed_data[kpi]['values']) for kpi in kpi_ids)
        data_matrix = np.full((len(kpi_ids), max_length), np.nan)
        
        for i, kpi_id in enumerate(kpi_ids):
            values = processed_data[kpi_id]['values']
            data_matrix[i, :len(values)] = values
        
        # Calculate correlations
        correlation_matrix = np.zeros((len(kpi_ids), len(kpi_ids)))
        p_values = np.zeros((len(kpi_ids), len(kpi_ids)))
        
        for i in range(len(kpi_ids)):
            for j in range(len(kpi_ids)):
                if i == j:
                    correlation_matrix[i, j] = 1.0
                    p_values[i, j] = 0.0
                else:
                    # Get overlapping data points
                    valid_mask = ~(np.isnan(data_matrix[i]) | np.isnan(data_matrix[j]))
                    if np.sum(valid_mask) >= 3:  # Need at least 3 data points
                        x = data_matrix[i][valid_mask]
                        y = data_matrix[j][valid_mask]
                        corr, p_val = pearsonr(x, y)
                        correlation_matrix[i, j] = corr if not np.isnan(corr) else 0
                        p_values[i, j] = p_val if not np.isnan(p_val) else 1
                    else:
                        correlation_matrix[i, j] = 0
                        p_values[i, j] = 1
        
        # Store results
        self.correlation_matrix = {
            'matrix': correlation_matrix,
            'kpi_ids': kpi_ids,
            'kpi_names': kpi_names,
            'p_values': p_values
        }
        
        # Calculate correlation strength categories
        self._categorize_correlations()
        
        return self.correlation_matrix
    def calculate_correlations(self, processed_data, sample_size=100):
        """Calculate correlation matrix for a sample of KPIs (default 100)"""
        all_kpi_ids = list(processed_data.keys())
        # Select top N KPIs by number of data points
        if len(all_kpi_ids) > sample_size:
            sorted_kpis = sorted(all_kpi_ids, key=lambda k: len(processed_data[k]['values']), reverse=True)
            kpi_ids = sorted_kpis[:sample_size]
        else:
            kpi_ids = all_kpi_ids
        kpi_names = [processed_data[kpi]['name'] for kpi in kpi_ids]
        max_length = max(len(processed_data[kpi]['values']) for kpi in kpi_ids)
        data_matrix = np.full((len(kpi_ids), max_length), np.nan)
        for i, kpi_id in enumerate(kpi_ids):
            values = processed_data[kpi_id]['values']
            data_matrix[i, :len(values)] = values
        correlation_matrix = np.zeros((len(kpi_ids), len(kpi_ids)))
        p_values = np.zeros((len(kpi_ids), len(kpi_ids)))
        print(f"Calculating correlations for {len(kpi_ids)} KPIs...")
        for i in range(len(kpi_ids)):
            if i % 10 == 0:
                print(f"Processing KPI {i+1}/{len(kpi_ids)}: {kpi_names[i]}")
            for j in range(len(kpi_ids)):
                if i == j:
                    correlation_matrix[i, j] = 1.0
                    p_values[i, j] = 0.0
                else:
                    valid_mask = ~(np.isnan(data_matrix[i]) | np.isnan(data_matrix[j]))
                    if np.sum(valid_mask) >= 3:
                        x = data_matrix[i][valid_mask]
                        y = data_matrix[j][valid_mask]
                        corr, p_val = pearsonr(x, y)
                        correlation_matrix[i, j] = corr if not np.isnan(corr) else 0
                        p_values[i, j] = p_val if not np.isnan(p_val) else 1
                    else:
                        correlation_matrix[i, j] = 0
                        p_values[i, j] = 1
        self.correlation_matrix = {
            'matrix': correlation_matrix,
            'kpi_ids': kpi_ids,
            'kpi_names': kpi_names,
            'p_values': p_values
        }
        self._categorize_correlations()
        return self.correlation_matrix
    
    def _categorize_correlations(self):
        """Categorize correlations by strength"""
        matrix = self.correlation_matrix['matrix']
        kpi_ids = self.correlation_matrix['kpi_ids']
        
        strong_positive = []
        moderate_positive = []
        weak_positive = []
        weak_negative = []
        moderate_negative = []
        strong_negative = []
        
        for i in range(len(kpi_ids)):
            for j in range(i + 1, len(kpi_ids)):  # Avoid duplicates and self-correlation
                corr = matrix[i, j]
                pair = (kpi_ids[i], kpi_ids[j], corr)
                
                if corr >= 0.7:
                    strong_positive.append(pair)
                elif corr >= 0.3:
                    moderate_positive.append(pair)
                elif corr > 0:
                    weak_positive.append(pair)
                elif corr <= -0.7:
                    strong_negative.append(pair)
                elif corr <= -0.3:
                    moderate_negative.append(pair)
                else:
                    weak_negative.append(pair)
        
        self.correlation_strength = {
            'strong_positive': strong_positive,
            'moderate_positive': moderate_positive,
            'weak_positive': weak_positive,
            'weak_negative': weak_negative,
            'moderate_negative': moderate_negative,
            'strong_negative': strong_negative
        }
    
    def get_kpi_relationships(self, threshold=0.3):
        """Get significant relationships for each KPI"""
        matrix = self.correlation_matrix['matrix']
        kpi_ids = self.correlation_matrix['kpi_ids']
        kpi_names = self.correlation_matrix['kpi_names']
        
        relationships = {}
        
        for i, kpi_id in enumerate(kpi_ids):
            related_kpis = []
            
            for j, other_kpi_id in enumerate(kpi_ids):
                if i != j:
                    corr = matrix[i, j]
                    if abs(corr) >= threshold:
                        related_kpis.append({
                            'kpi_id': other_kpi_id,
                            'kpi_name': kpi_names[j],
                            'correlation': corr,
                            'strength': self._get_correlation_strength_label(corr),
                            'direction': 'positive' if corr > 0 else 'negative'
                        })
            
            # Sort by absolute correlation strength
            related_kpis.sort(key=lambda x: abs(x['correlation']), reverse=True)
            
            relationships[kpi_id] = {
                'kpi_name': kpi_names[i],
                'related_kpis': related_kpis,
                'total_relationships': len(related_kpis)
            }
        
        self.kpi_relationships = relationships
        return relationships
    
    def _get_correlation_strength_label(self, correlation):
        """Get correlation strength label"""
        abs_corr = abs(correlation)
        if abs_corr >= 0.7:
            return 'Strong'
        elif abs_corr >= 0.3:
            return 'Moderate'
        else:
            return 'Weak'
        print(f"KPI relationships exported to {file_path}")
    
    def simulate_kpi_impact(self, source_kpi_id, change_percentage, processed_data):
        """Simulate impact of changing one KPI on related KPIs"""
        if source_kpi_id not in self.impact_factors:
            return {}
        
        source_info = self.impact_factors[source_kpi_id]
        source_current_value = processed_data[source_kpi_id]['values'][-1]
        source_new_value = source_current_value * (1 + change_percentage / 100)
        
        impact_results = {
            'source_kpi': {
                'id': source_kpi_id,
                'name': source_info['kpi_name'],
                'original_value': source_current_value,
                'new_value': source_new_value,
                'change_percentage': change_percentage
            },
            'impacted_kpis': []
        }
        
        for impact in source_info['impacts']:
            target_kpi_id = impact['target_kpi']
            correlation = impact['correlation']
            
            # Calculate expected change in target KPI
            expected_change_percentage = change_percentage * correlation
            
            target_current_value = processed_data[target_kpi_id]['values'][-1]
            target_new_value = target_current_value * (1 + expected_change_percentage / 100)
            
            impact_results['impacted_kpis'].append({
                'id': target_kpi_id,
                'name': impact['target_name'],
                'original_value': target_current_value,
                'new_value': target_new_value,
                'change_percentage': expected_change_percentage,
                'correlation': correlation,
                'confidence': abs(correlation) * 100  # Confidence based on correlation strength
            })
        
        return impact_results
    
    def get_correlation_summary(self):
        """Get summary of correlation analysis"""
        if not self.correlation_strength:
            return {}
        
        summary = {
            'total_kpis': len(self.correlation_matrix['kpi_ids']),
            'strong_relationships': len(self.correlation_strength['strong_positive']) + len(self.correlation_strength['strong_negative']),
            'moderate_relationships': len(self.correlation_strength['moderate_positive']) + len(self.correlation_strength['moderate_negative']),
            'weak_relationships': len(self.correlation_strength['weak_positive']) + len(self.correlation_strength['weak_negative']),
            'strongest_positive': max(self.correlation_strength['strong_positive'], key=lambda x: x[2]) if self.correlation_strength['strong_positive'] else None,
            'strongest_negative': min(self.correlation_strength['strong_negative'], key=lambda x: x[2]) if self.correlation_strength['strong_negative'] else None
        }
        
        return summary
    
    def export_correlation_matrix(self, file_path='correlation_matrix.csv'):
        """Export correlation matrix to CSV"""
        if not self.correlation_matrix:
            print("No correlation matrix available. Run calculate_correlations first.")
            return
        
        matrix = self.correlation_matrix['matrix']
        kpi_names = self.correlation_matrix['kpi_names']
        
        df = pd.DataFrame(matrix, columns=kpi_names, index=kpi_names)
        df.to_csv(file_path)
        print(f"Correlation matrix exported to {file_path}")
    
    def get_correlation_for_pair(self, kpi1_id, kpi2_id):
        """Get correlation between two specific KPIs"""
        kpi_ids = self.correlation_matrix['kpi_ids']
        
        try:
            i = kpi_ids.index(kpi1_id)
            j = kpi_ids.index(kpi2_id)
            correlation = self.correlation_matrix['matrix'][i, j]
            p_value = self.correlation_matrix['p_values'][i, j]
            
            return {
                'correlation': correlation,
                'p_value': p_value,
                'strength': self._get_correlation_strength_label(correlation),
                'direction': 'positive' if correlation > 0 else 'negative',
                'significant': p_value < 0.05
            }
        except ValueError:
            return None

if __name__ == "__main__":
    # Example usage
    from data_preparation import DataPreparation
    
    # Load and prepare data
    dp = DataPreparation()
    data = dp.load_data()
    processed_data = dp.clean_and_prepare()
    
    # Perform correlation analysis (sample 100 KPIs for speed)
    corr_analysis = KPICorrelationAnalysis()
    correlation_matrix = corr_analysis.calculate_correlations(processed_data, sample_size=100)
    relationships = corr_analysis.get_kpi_relationships()
    impact_factors = corr_analysis.calculate_impact_factors(processed_data)

    print("Correlation Analysis Complete!")
    print(f"Analyzed {len(correlation_matrix['kpi_ids'])} KPIs (sample)")

    # Show correlation summary
    summary = corr_analysis.get_correlation_summary()
    print(f"\nCorrelation Summary:")
    print(f"- Strong relationships: {summary['strong_relationships']}")
    print(f"- Moderate relationships: {summary['moderate_relationships']}")

    # Example impact simulation
    kpi_ids = correlation_matrix['kpi_ids']
    if kpi_ids:
        impact_result = corr_analysis.simulate_kpi_impact(kpi_ids[0], 10.0, processed_data)
        print(f"\nImpact simulation for {impact_result['source_kpi']['name']} (+10%):")
        for impact in impact_result['impacted_kpis'][:3]:  # Show top 3 impacts
            print(f"- {impact['name']}: {impact['change_percentage']:.2f}% change")
    corr_analysis.plot_correlation_heatmap('correlation_heatmap.svg')