import dash
from dash import dcc, html, Input, Output, callback, dash_table
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_preparation import DataPreparation
from prediction_model import KPIPredictionModel
from correlation_analysis import KPICorrelationAnalysis

class KPIDashboard:
    def __init__(self):
        self.app = dash.Dash(__name__)
        self.dp = DataPreparation()
        self.prediction_model = KPIPredictionModel()
        self.correlation_analysis = KPICorrelationAnalysis()
        
        # Data containers
        self.processed_data = {}
        self.predictions = {}
        self.correlations = {}
        self.stats = {}
        
        # Initialize with sample data
        self.load_and_process_data()
        self.setup_layout()
        self.setup_callbacks()
    
    def load_and_process_data(self):
        """Load and process data, use pretrained models only"""
        print("Loading and processing data...")
        # Load data
        raw_data = self.dp.load_data()
        self.processed_data = self.dp.clean_and_prepare()
        self.stats = self.dp.get_statistics()
        # Load pretrained models and predictions
        print("Loading pretrained models...")
        loaded = self.prediction_model.load_models('prediction_models.pkl')
        if not self.prediction_model.models:
            print("ERROR: No pretrained models found. Please train and save models before running the dashboard.")
            self.predictions = {}
        else:
            self.predictions = self.prediction_model.get_all_predictions()
        # Calculate correlations
        print("Calculating correlations...")
        self.correlations = self.correlation_analysis.calculate_correlations(self.processed_data)
        self.correlation_analysis.get_kpi_relationships()
        self.correlation_analysis.calculate_impact_factors(self.processed_data)
        print("Data processing complete!")
    
    def setup_layout(self):
        """Setup the dashboard layout"""
        kpi_options = [
            {'label': f"{kpi_id}: {self.processed_data[kpi_id]['name']}", 'value': kpi_id}
            for kpi_id in self.processed_data.keys()
        ]
        
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🚗 KPI Prediction & Analysis System", 
                       className="header-title"),
                html.P("Advanced forecasting and correlation analysis for dealership KPIs",
                       className="header-subtitle")
            ], className="header"),
            
            # Main content
            html.Div([
                # Data Upload Section
                html.Div([
                    html.H3("📁 Data Upload"),
                    dcc.Upload(
                        id='upload-data',
                        children=html.Div([
                            'Drag and Drop or ',
                            html.A('Select Files')
                        ]),
                        style={
                            'width': '100%', 'height': '60px',
                            'lineHeight': '60px', 'borderWidth': '1px',
                            'borderStyle': 'dashed', 'borderRadius': '5px',
                            'textAlign': 'center', 'margin': '10px'
                        }
                    ),
                    html.Button("Use Sample Data", id="sample-data-btn", n_clicks=0,
                              className="btn-primary"),
                    html.Div(id="upload-status", className="alert-info")
                ], className="card"),
                
                # Statistics Overview
                html.Div([
                    html.H3("📊 KPI Overview"),
                    html.Div(id="stats-overview"),
                    dcc.Graph(id="overview-chart")
                ], className="card"),
                
                # Prediction Section
                html.Div([
                    html.H3("🔮 KPI Predictions (Next 3 Months)"),
                    html.Div([
                        html.Label("Select KPI:"),
                        dcc.Dropdown(
                            id='kpi-dropdown',
                            options=kpi_options,
                            value=list(self.processed_data.keys())[0] if self.processed_data else None,
                            className="dropdown"
                        )
                    ], className="controls"),
                    dcc.Graph(id="prediction-chart")
                ], className="card"),
                
                # Correlation Analysis
                html.Div([
                    html.H3("🔗 KPI Correlation Matrix"),
                    dcc.Graph(id="correlation-heatmap"),
                    html.Div(id="correlation-summary")
                ], className="card"),
                
                # What-If Scenario Analysis
                html.Div([
                    html.H3("🎯 What-If Scenario Analysis"),
                    html.Div([
                        html.Div([
                            html.Label("Select KPI to Modify:"),
                            dcc.Dropdown(
                                id='scenario-kpi-dropdown',
                                options=kpi_options,
                                value=list(self.processed_data.keys())[0] if self.processed_data else None,
                                className="dropdown"
                            )
                        ], className="control-group"),
                        
                        html.Div([
                            html.Label("Change Percentage (%):"),
                            dcc.Slider(
                                id='change-slider',
                                min=-50, max=100, step=1, value=10,
                                marks={i: f'{i}%' for i in range(-50, 101, 25)},
                                tooltip={"placement": "bottom", "always_visible": True}
                            )
                        ], className="control-group"),
                        
                        html.Div([
                            html.Label("Target Month:"),
                            dcc.RadioItems(
                                id='target-month-radio',
                                options=[
                                    {'label': 'Month 1', 'value': 1},
                                    {'label': 'Month 2', 'value': 2},
                                    {'label': 'Month 3', 'value': 3}
                                ],
                                value=1,
                                inline=True,
                                className="radio-group"
                            )
                        ], className="control-group")
                    ], className="scenario-controls"),
                    
                    dcc.Graph(id="scenario-chart"),
                    html.Div(id="impact-analysis")
                ], className="card")
                
            ], className="main-content")
        ], className="container")
    
    def setup_callbacks(self):
        """Setup dashboard callbacks"""
        
        @self.app.callback(
            Output('upload-status', 'children'),
            Input('sample-data-btn', 'n_clicks')
        )
        def use_sample_data(n_clicks):
            if n_clicks > 0:
                return html.Div("✅ Sample data loaded successfully!", className="alert-success")
            return ""
        
        @self.app.callback(
            Output('stats-overview', 'children'),
            Input('sample-data-btn', 'n_clicks')
        )
        def update_stats_overview(n_clicks):
            if not self.stats:
                return html.Div("No data available")
            
            stats_cards = []
            for kpi_id, stat in self.stats.items():
                card = html.Div([
                    html.H4(stat['name'][:30] + "..." if len(stat['name']) > 30 else stat['name']),
                    html.P(f"Latest Value: {stat['latest']:.2f}"),
                    html.P(f"Growth Rate: {stat['growth_rate']:.1f}%"),
                    html.P(f"Data Points: {stat['count']}")
                ], className="stat-card")
                stats_cards.append(card)
            
            return html.Div(stats_cards, className="stats-grid")
        
        @self.app.callback(
            Output('overview-chart', 'figure'),
            Input('sample-data-btn', 'n_clicks')
        )
        def update_overview_chart(n_clicks):
            if not self.processed_data:
                return go.Figure()
            
            fig = go.Figure()
            
            colors = px.colors.qualitative.Set1
            for i, (kpi_id, kpi_data) in enumerate(self.processed_data.items()):
                dates = pd.to_datetime(kpi_data['data']['date'])
                values = kpi_data['data']['monthly_value']
                
                fig.add_trace(go.Scatter(
                    x=dates, y=values,
                    name=kpi_data['name'][:20] + "..." if len(kpi_data['name']) > 20 else kpi_data['name'],
                    line=dict(color=colors[i % len(colors)], width=2),
                    mode='lines+markers'
                ))
            
            fig.update_layout(
                title="KPI Trends Overview",
                xaxis_title="Date",
                yaxis_title="Value",
                height=400,
                showlegend=True,
                hovermode='x unified'
            )
            
            return fig
        
        @self.app.callback(
            Output('prediction-chart', 'figure'),
            [Input('kpi-dropdown', 'value')]
        )
        def update_prediction_chart(selected_kpi):
            if not selected_kpi or selected_kpi not in self.processed_data:
                return go.Figure()
            
            # Historical data
            kpi_data = self.processed_data[selected_kpi]
            hist_dates = pd.to_datetime(kpi_data['data']['date'])
            hist_values = kpi_data['data']['monthly_value']
            
            fig = go.Figure()
            
            # Historical line
            fig.add_trace(go.Scatter(
                x=hist_dates, y=hist_values,
                name="Historical Data",
                line=dict(color='blue', width=2),
                mode='lines+markers'
            ))
            
            # Predictions
            if selected_kpi in self.predictions:
                pred_data = self.predictions[selected_kpi]
                pred_dates = pd.to_datetime(pred_data['dates'])
                pred_values = pred_data['values']
                
                # Connect last historical point to first prediction
                connection_dates = [hist_dates.iloc[-1], pred_dates[0]]
                connection_values = [hist_values.iloc[-1], pred_values[0]]
                
                fig.add_trace(go.Scatter(
                    x=connection_dates, y=connection_values,
                    line=dict(color='red', width=2, dash='dot'),
                    showlegend=False
                ))
                
                fig.add_trace(go.Scatter(
                    x=pred_dates, y=pred_values,
                    name="Predictions",
                    line=dict(color='red', width=2, dash='dash'),
                    mode='lines+markers'
                ))
            
            kpi_name = kpi_data['name']
            fig.update_layout(
                title=f"Predictions for {kpi_name[:40]}{'...' if len(kpi_name) > 40 else ''}",
                xaxis_title="Date",
                yaxis_title="Value",
                height=400,
                showlegend=True
            )
            
            return fig
        
        @self.app.callback(
            Output('correlation-heatmap', 'figure'),
            Input('sample-data-btn', 'n_clicks')
        )
        def update_correlation_heatmap(n_clicks):
            if not self.correlations or 'matrix' not in self.correlations:
                return go.Figure()
            
            matrix = self.correlations['matrix']
            kpi_names = [name[:15] + "..." if len(name) > 15 else name 
                        for name in self.correlations['kpi_names']]
            
            fig = go.Figure(data=go.Heatmap(
                z=matrix,
                x=kpi_names,
                y=kpi_names,
                colorscale='RdBu',
                zmid=0,
                colorbar=dict(title="Correlation")
            ))
            
            fig.update_layout(
                title="KPI Correlation Matrix",
                height=500,
                xaxis=dict(tickangle=45),
                yaxis=dict(tickangle=0)
            )
            
            return fig
        
        @self.app.callback(
            Output('correlation-summary', 'children'),
            Input('sample-data-btn', 'n_clicks')
        )
        def update_correlation_summary(n_clicks):
            summary = self.correlation_analysis.get_correlation_summary()
            if not summary:
                return html.Div("No correlation data available")
            
            return html.Div([
                html.H4("Correlation Summary"),
                html.P(f"Total KPIs analyzed: {summary['total_kpis']}"),
                html.P(f"Strong relationships: {summary['strong_relationships']}"),
                html.P(f"Moderate relationships: {summary['moderate_relationships']}"),
                html.P(f"Weak relationships: {summary['weak_relationships']}")
            ])
        
        @self.app.callback(
            [Output('scenario-chart', 'figure'),
             Output('impact-analysis', 'children')],
            [Input('scenario-kpi-dropdown', 'value'),
             Input('change-slider', 'value'),
             Input('target-month-radio', 'value')]
        )
        def update_scenario_analysis(selected_kpi, change_percentage, target_month):
            if not selected_kpi:
                return go.Figure(), html.Div("Select a KPI to analyze")
            
            # Get scenario prediction
            scenario_data = self.prediction_model.update_prediction_with_scenario(
                selected_kpi, change_percentage, target_month
            )
            
            if not scenario_data:
                return go.Figure(), html.Div("Unable to generate scenario")
            
            fig = go.Figure()
            
            # Original predictions
            dates = pd.to_datetime(scenario_data['dates'])
            original_values = scenario_data['original_values']
            scenario_values = scenario_data['scenario_values']
            
            fig.add_trace(go.Scatter(
                x=dates, y=original_values,
                name="Original Prediction",
                line=dict(color='blue', width=2),
                mode='lines+markers'
            ))
            
            fig.add_trace(go.Scatter(
                x=dates, y=scenario_values,
                name=f"Scenario (+{change_percentage}%)",
                line=dict(color='red', width=2, dash='dash'),
                mode='lines+markers'
            ))
            
            kpi_name = self.processed_data[selected_kpi]['name']
            fig.update_layout(
                title=f"Scenario Analysis: {kpi_name[:30]}{'...' if len(kpi_name) > 30 else ''}",
                xaxis_title="Date",
                yaxis_title="Value",
                height=400,
                showlegend=True
            )
            
            # Impact analysis
            impact_result = self.correlation_analysis.simulate_kpi_impact(
                selected_kpi, change_percentage, self.processed_data
            )
            
            impact_cards = []
            if 'impacted_kpis' in impact_result:
                for impact in impact_result['impacted_kpis'][:5]:  # Show top 5 impacts
                    card = html.Div([
                        html.H5(impact['name'][:25] + "..." if len(impact['name']) > 25 else impact['name']),
                        html.P(f"Expected Change: {impact['change_percentage']:.2f}%"),
                        html.P(f"New Value: {impact['new_value']:.2f}"),
                        html.P(f"Confidence: {impact['confidence']:.1f}%")
                    ], className="impact-card")
                    impact_cards.append(card)
            
            impact_section = html.Div([
                html.H4("Impact on Related KPIs"),
                html.Div(impact_cards, className="impact-grid") if impact_cards 
                else html.P("No significant impacts detected")
            ])
            
            return fig, impact_section
    
    def run(self, debug=False, host='127.0.0.1', port=8050):
        """Run the dashboard"""
        print(f"Starting KPI Dashboard at http://{host}:{port}")
        print("Loaded models:", list(self.prediction_model.models.keys()))
        self.app.run(debug=debug, host=host, port=port)

# CSS Styling
external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']

# Add custom CSS
def add_custom_css():
    return """
    .container {
        max-width: 1400px;
        margin: 0 auto;
        padding: 20px;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .header {
        text-align: center;
        margin-bottom: 30px;
        padding: 30px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 15px;
    }
    
    .header-title {
        font-size: 2.5rem;
        margin-bottom: 10px;
    }
    
    .header-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    .card {
        background: white;
        border-radius: 10px;
        padding: 25px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border: 1px solid #e2e8f0;
    }
    
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 15px;
        margin-bottom: 20px;
    }
    
    .stat-card {
        background: #f7fafc;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    
    .controls {
        display: flex;
        gap: 20px;
        margin-bottom: 20px;
        flex-wrap: wrap;
    }
    
    .control-group {
        flex: 1;
        min-width: 200px;
    }
    
    .scenario-controls {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
        margin-bottom: 20px;
    }
    
    .impact-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
        gap: 15px;
    }
    
    .impact-card {
        background: #e6fffa;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #38b2ac;
    }
    
    .btn-primary {
        background: #667eea;
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
        cursor: pointer;
        font-weight: 600;
    }
    
    .btn-primary:hover {
        background: #5a67d8;
    }
    
    .alert-success {
        background: #c6f6d5;
        color: #22543d;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .alert-info {
        background: #bee3f8;
        color: #2a4365;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .dropdown {
        width: 100%;
    }
    
    .radio-group {
        display: flex;
        gap: 15px;
    }
    """

if __name__ == "__main__":
    dashboard = KPIDashboard()
    dashboard.run(debug=True)