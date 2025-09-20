import dash
from dash import Input, Output, State, callback
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Import custom modules
from components.ui_elements import (
    create_header,
    create_file_uploader,
    create_analysis_charts,
    create_simulation_panel,
    create_threshold_cards,
    create_store_components
)
from utils import (
    parse_uploaded_file,
    run_simulations_cached,
    calculate_dynamic_thresholds
)
from analysis_failure import (
    ComponentFailureAnalyzer,
    analyze_component_failure_cached,
    keep_results_columns,
    get_component_failures_by_year_for_stacked_chart
)

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Major Component Replacement (MCR) Modeling"

# Main Layout
app.layout = dbc.Container([
    # Store components
    *create_store_components(),
    
    # Header
    create_header(),
    
    # Main content
    dbc.Row([
        # Left Column - Analysis
        dbc.Col([
            create_file_uploader(),
            create_analysis_charts()
        ], width=4),
        
        # Right Column - Simulation
        dbc.Col([
            create_simulation_panel()
        ], width=8)
    ])
], fluid=True)

# Callbacks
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
def handle_file_upload(contents, filename):
    """Handle file upload and parsing."""
    if contents is None:
        return {}, [], [], "", False, "info", True
    
    try:
        raw_rates = parse_uploaded_file(contents, filename)
        
        # Create preview dataframe
        preview_data = []
        for component, rates in raw_rates.items():
            for year, rate in enumerate(rates, 1):
                preview_data.append({
                    'Component': component,
                    'Year': year,
                    'Failure_Rate': rate
                })
        
        preview_df = pd.DataFrame(preview_data)
        columns = [{"name": col, "id": col, "type": "numeric", "format": {"specifier": ".3f"}} 
                   if col == 'Failure_Rate' else {"name": col, "id": col} for col in preview_df.columns]
        data = preview_df.to_dict('records')
        
        success_msg = f"✅ Successfully uploaded {filename}. Found {len(raw_rates)} components with failure rate data."
        
        return raw_rates, columns, data, success_msg, True, "success", False
        
    except Exception as e:
        error_msg = f"❌ Error parsing {filename}: {str(e)}"
        return {}, [], [], error_msg, True, "danger", True

@callback(
    [Output('rates-for-analysis-store', 'data'),
     Output('failure-analysis-store', 'data'),
     Output('filtered-failure-analysis-store', 'data'),
     Output('analysis-table', 'columns'),
     Output('analysis-table', 'data')],
    [Input('raw-rates-store', 'data'),
     Input('n-turbines', 'value')]
)
def perform_failure_analysis(raw_rates, n_turbines):
    """Use ComponentFailureAnalyzer class for optimized failure analysis."""
    if not raw_rates or not n_turbines:
        return {}, {}, {}, [], []
    
    # Initialize analyzer with current turbine count
    analyzer = ComponentFailureAnalyzer(n_turbines)
    
    # Validate data format first
    is_valid, message = analyzer.validate_data_format(raw_rates)
    if not is_valid:
        print(f"Data validation failed: {message}")
        return {}, {}, {}, [], []
    
    # Convert rates for analysis using analyzer's built-in logic
    rates_for_analysis = {}
    for component, rates in raw_rates.items():
        # Use analyzer's rate validation and conversion
        rates_tuple = tuple(rates)
        validated_rates = analyzer._validate_and_convert_rates(rates_tuple)
        rates_for_analysis[component] = validated_rates.tolist()
    
    # Run optimized analysis using the analyzer
    failure_analysis_df = analyzer.analyze_component_failure(rates_for_analysis)
    filtered_df = analyzer.keep_results_columns(failure_analysis_df)
    
    # Create columns with proper formatting
    columns = [
        {"name": col, "id": col, "type": "numeric", "format": {"specifier": ".2f"}} 
        if col in ['Failure_Rate_Percent', 'Expected_Failures'] 
        else {"name": col, "id": col} for col in filtered_df.columns
    ]
    data = filtered_df.to_dict('records')
    
    return (rates_for_analysis, failure_analysis_df.to_dict('records'), 
            filtered_df.to_dict('records'), columns, data)

@callback(
    [Output('total-failures-chart', 'figure'),
     Output('failures-by-year-chart', 'figure'),
     Output('stacked-failures-chart', 'figure'),
     Output('stacked-data-table', 'columns'),
     Output('stacked-data-table', 'data')],
    [Input('filtered-failure-analysis-store', 'data')]
)
def update_analysis_visualizations(filtered_data):
    """Update analysis charts and tables."""
    empty_fig = go.Figure()
    empty_fig.add_annotation(text="No data available", xref="paper", yref="paper", 
                            x=0.5, y=0.5, showarrow=False)
    
    if not filtered_data:
        return empty_fig, empty_fig, empty_fig, [], []
    
    df = pd.DataFrame(filtered_data)
    
    # Total failures by component
    total_by_component = df.groupby('Component')['Expected_Failures'].sum().reset_index()
    fig1 = px.bar(total_by_component, x='Component', y='Expected_Failures',
                  title="Total Expected Failures by Component",
                  color='Expected_Failures',
                  color_continuous_scale='viridis')
    fig1.update_layout(showlegend=False)
    
    # Failures by year
    total_by_year = df.groupby('Year')['Expected_Failures'].sum().reset_index()
    fig2 = px.line(total_by_year, x='Year', y='Expected_Failures',
                   title="Total Expected Failures by Year", markers=True,
                   line_shape='spline')
    fig2.update_traces(line_color='#1f77b4', marker_color='#1f77b4')
    
    # Stacked chart data using analyzer's optimized method
    stacked_df = ComponentFailureAnalyzer.get_component_failures_by_year_for_stacked_chart(df)
    fig3 = go.Figure()
    
    colors = px.colors.qualitative.Set3
    for i, component in enumerate(stacked_df.columns):
        if component != 'Year':
            fig3.add_trace(go.Bar(
                name=component,
                x=stacked_df['Year'],
                y=stacked_df[component],
                marker_color=colors[i % len(colors)]
            ))
    
    fig3.update_layout(
        title="Expected Failures by Component and Year (Stacked)",
        barmode='stack',
        xaxis_title="Year",
        yaxis_title="Expected Failures"
    )
    
    # Stacked data table
    stacked_columns = [{"name": col, "id": col, "type": "numeric", "format": {"specifier": ".2f"}} 
                       if col != 'Year' else {"name": col, "id": col} for col in stacked_df.columns]
    stacked_data = stacked_df.to_dict('records')
    
    return fig1, fig2, fig3, stacked_columns, stacked_data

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
def execute_monte_carlo_simulation(n_clicks, rates_for_analysis, n_turbines, num_simulations, random_seed):
    """Execute Monte Carlo simulation and display results."""
    empty_fig = go.Figure()
    empty_fig.add_annotation(text="Click 'Run Simulation' to generate results", 
                            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    
    if not n_clicks or not rates_for_analysis:
        return {}, "", False, [], empty_fig, empty_fig
    
    # Set random seed if provided
    if random_seed:
        np.random.seed(random_seed)
    
    # Run simulations
    _, total_failures_summary, failures_by_year_summary, failures_by_turbine_summary, duration = run_simulations_cached(
        rates_for_analysis, num_simulations, n_turbines
    )
    
    # Calculate thresholds
    thresholds = calculate_dynamic_thresholds(total_failures_summary['Total_Failures'].tolist())
    
    # Create threshold cards
    threshold_cards = create_threshold_cards(thresholds)
    
    # Create histogram
    histogram_fig = px.histogram(
        total_failures_summary, 
        x='Total_Failures',
        nbins=50,
        title=f"Distribution of Total Failures ({num_simulations:,} simulations)",
        labels={'Total_Failures': 'Total Failures', 'count': 'Frequency'}
    )
    
    # Add threshold lines
    histogram_fig.add_vline(x=thresholds['average'], line_dash="dash", 
                           annotation_text=f"Average: {thresholds['average']:.1f}", 
                           line_color="red", annotation_position="top")
    histogram_fig.add_vline(x=thresholds['p10'], line_dash="dot", 
                           annotation_text=f"P10: {thresholds['p10']:.1f}", 
                           line_color="blue", annotation_position="top left")
    histogram_fig.add_vline(x=thresholds['p90'], line_dash="dot", 
                           annotation_text=f"P90: {thresholds['p90']:.1f}", 
                           line_color="orange", annotation_position="top right")
    
    # Create summary chart
    if not failures_by_year_summary.empty:
        summary_fig = px.bar(
            failures_by_year_summary,
            x='Year',
            y='Average_Failures',
            title="Average Failures by Year (Simulation Results)",
            error_y='Max_Failures',
            color='Average_Failures',
            color_continuous_scale='plasma'
        )
        summary_fig.update_layout(showlegend=False)
    else:
        summary_fig = go.Figure()
        summary_fig.add_annotation(text="No year-based data available", 
                                  xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    
    duration_text = f"✅ Simulation completed in {duration:.2f} seconds with {num_simulations:,} iterations"
    
    # Store simulation results for potential future use
    simulation_results = {
        'total_failures': total_failures_summary.to_dict('records'),
        'thresholds': thresholds,
        'duration': duration
    }
    
    return simulation_results, duration_text, True, threshold_cards, histogram_fig, summary_fig

if __name__ == '__main__':
    app.run(debug=True)