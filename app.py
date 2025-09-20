"""
Ultra-clean Dash application - Direct callback assignment without wrapper functions.
Eliminates all unnecessary indirection layers.
"""

import dash
from dash import Input, Output, State, callback, ctx, html
import dash_bootstrap_components as dbc

# Import UI components
from components.ui_elements import (
    create_header,
    create_file_uploader,
    create_analysis_charts,
    create_simulation_panel,
    create_store_components,
    create_simulation_results_layout
)

# Import callback handlers directly
from callbacks import (
    handle_file_upload,
    perform_failure_analysis,
    update_analysis_visualizations,
    execute_monte_carlo_simulation,
    update_simulation_visualizations
)

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Major Component Replacement (MCR) Modeling"

# Main Layout
app.layout = dbc.Container([
    *create_store_components(),
    create_header(),
    # Top section: Component Failure Rate Data
    dbc.Row([
        dbc.Col([
            create_file_uploader()
        ], width=12)
    ]),
    # Second section: Analysis Charts (initially hidden)
    html.Div(id='analysis-charts-container', style={'display': 'none'}, children=[
        dbc.Row([
            dbc.Col([
                create_analysis_charts()
            ], width=12)
        ])
    ]),
    # Third section: Simulation Panel
    dbc.Row([
        dbc.Col([
            create_simulation_panel()
        ], width=12)
    ]),
    # Fourth section: Simulation Results
    dbc.Row([
        dbc.Col([
            create_simulation_results_layout()
        ], width=12)
    ])
], fluid=True)

# --- Callback Definitions ---

# File upload callback
app.callback(
    [Output('raw-rates-store', 'data'),
     Output('preview-table', 'columns'),
     Output('preview-table', 'data'),
     Output('upload-alert', 'children'),
     Output('upload-alert', 'is_open'),
     Output('upload-alert', 'color'),
     Output('run-simulation-btn', 'disabled'),
     Output('replacement-years-table-container', 'children')],
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')]
)(handle_file_upload)

# Analysis callback (triggered by button)
app.callback(
    [Output('rates-for-analysis-store', 'data'),
     Output('failure-analysis-store', 'data'),
     Output('filtered-failure-analysis-store', 'data'),
     Output('analysis-table', 'columns'),
     Output('analysis-table', 'data')],
    [Input('run-analysis-btn', 'n_clicks')],
    [State('raw-rates-store', 'data'),
     State('n-turbines', 'value')]
)(perform_failure_analysis)

# Analysis results visibility callback
@app.callback(
    [Output('analysis-table-container', 'style'),
     Output('analysis-charts-container', 'style')],
    [Input('run-analysis-btn', 'n_clicks'),
     Input('upload-data', 'contents')]
)
def manage_analysis_visibility(run_clicks, upload_contents):
    triggered_id = ctx.triggered_id
    if triggered_id == 'run-analysis-btn' and run_clicks:
        return {'display': 'block'}, {'display': 'block'}
    return {'display': 'none'}, {'display': 'none'}

# Visualization callback (triggered by analysis results)
app.callback(
    [Output('total-failures-chart', 'figure'),
     Output('stacked-failures-chart', 'figure'),
     Output('total-failures-summary-chart', 'figure'),
     Output('stacked-data-table', 'columns'),
     Output('stacked-data-table', 'data')],
    [Input('filtered-failure-analysis-store', 'data'),
     Input('raw-rates-store', 'data')]
)(update_analysis_visualizations)

# Simulation callback
app.callback(
    [Output('simulation-results-store', 'data'),
     Output('simulation-duration', 'children'),
     Output('simulation-duration', 'is_open'),
     Output('threshold-cards', 'children'),
     Output('simulation-histogram', 'figure'),
     Output('simulation-summary-chart', 'figure'),
     Output('failures-by-component-store', 'data'),
     Output('failures-by-year-store', 'data'),
     Output('failed-turbines-store', 'data'),
     Output('failures-by-year-component-store', 'data')],
    [Input('run-simulation-btn', 'n_clicks')],
    [State('rates-for-analysis-store', 'data'),
     State('n-turbines', 'value'),
     State('num-simulations', 'value'),
     State('random-seed', 'value')]
)(execute_monte_carlo_simulation)

# New simulation visualization callback
app.callback(
    [Output('component-failures-boxplot', 'figure'),
     Output('yearly-failures-boxplot', 'figure'),
     Output('failed-turbines-histogram', 'figure'),
     Output('year-component-heatmap', 'figure')],
    [Input('failures-by-component-store', 'data'),
     Input('failures-by-year-store', 'data'),
     Input('failed-turbines-store', 'data'),
     Input('failures-by-year-component-store', 'data'),
     State('num-simulations', 'value')]
)(update_simulation_visualizations)


if __name__ == '__main__':
    app.run(debug=True)