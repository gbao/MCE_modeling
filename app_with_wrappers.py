"""
Main Dash application file - Clean architecture with separated concerns.
Contains only layout definition and callback decorators.
All business logic is moved to dedicated modules.
"""

import dash
from dash import Input, Output, State, callback
import dash_bootstrap_components as dbc

# Import UI components
from components.ui_elements import (
    create_header,
    create_file_uploader,
    create_analysis_charts,
    create_simulation_panel,
    create_store_components
)

# Import callback handlers
from callbacks import (
    handle_file_upload,
    perform_failure_analysis,
    update_analysis_visualizations,
    execute_monte_carlo_simulation
)

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Major Component Replacement (MCR) Modeling"

# Main Layout - Clean and focused
app.layout = dbc.Container([
    # Store components for state management
    *create_store_components(),
    
    # Header
    create_header(),
    
    # Main content with responsive layout
    dbc.Row([
        # Left Column - Analysis (smaller for file upload and basic charts)
        dbc.Col([
            create_file_uploader(),
            create_analysis_charts()
        ], width=4),
        
        # Right Column - Simulation (larger for detailed results)
        dbc.Col([
            create_simulation_panel()
        ], width=8)
    ])
], fluid=True)

# Callback Decorators - Clean separation of concerns

@callback(
    [Output('raw-rates-store', 'data'),
     Output('preview-table', 'columns'),
     Output('preview-table', 'data'),
     Output('upload-alert', 'children'),
     Output('upload-alert', 'is_open'),
     Output('upload-alert', 'color'),
     Output('run-simulation-btn', 'disabled')],
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')]
)
def handle_file_upload_callback(contents, filename):
    return handle_file_upload(contents, filename)

@callback(
    [Output('rates-for-analysis-store', 'data'),
     Output('failure-analysis-store', 'data'),
     Output('filtered-failure-analysis-store', 'data'),
     Output('analysis-table', 'columns'),
     Output('analysis-table', 'data')],
    [Input('raw-rates-store', 'data'),
     Input('n-turbines', 'value')]
)
def analysis_callback(raw_rates, n_turbines):
    """Perform failure analysis - delegates to callbacks module."""
    return perform_failure_analysis(raw_rates, n_turbines)

@callback(
    [Output('total-failures-chart', 'figure'),
     Output('failures-by-year-chart', 'figure'),
     Output('stacked-failures-chart', 'figure'),
     Output('stacked-data-table', 'columns'),
     Output('stacked-data-table', 'data')],
    [Input('filtered-failure-analysis-store', 'data')]
)
def visualization_callback(filtered_data):
    """Update analysis charts - delegates to callbacks module."""
    return update_analysis_visualizations(filtered_data)

@callback(
    [Output('simulation-results-store', 'data'),
     Output('simulation-duration', 'children'),
     Output('simulation-duration', 'is_open'),
     Output('threshold-cards', 'children'),
     Output('simulation-histogram', 'figure'),
     Output('simulation-summary-chart', 'figure')],
    [Input('run-simulation-btn', 'n_clicks')],
    [State('rates-for-analysis-store', 'data'),
     State('n-turbines', 'value'),
     State('num-simulations', 'value'),
     State('random-seed', 'value')]
)
def simulation_callback(n_clicks, rates_for_analysis, n_turbines, num_simulations, random_seed):
    """Execute Monte Carlo simulation - delegates to callbacks module."""
    return execute_monte_carlo_simulation(n_clicks, rates_for_analysis, n_turbines, num_simulations, random_seed)

if __name__ == '__main__':
    app.run(debug=True)