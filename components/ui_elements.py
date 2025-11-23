import dash_bootstrap_components as dbc
from dash import dcc, html, dash_table
import pandas as pd
import io


def create_formatted_preview_table(component_failure_rates: dict) -> tuple:
    """
    Create a formatted preview table similar to Streamlit version.
    Returns columns and data for dash_table.DataTable.
    """
    if not component_failure_rates:
        return [], []
    
    # Convert dictionary to DataFrame for display
    df_display = pd.DataFrame.from_dict(component_failure_rates, orient='columns')
    df_display.index = [f"Year {i+1}" for i in range(len(df_display))]
    
    # Format as percentages for display (multiply by 100)
    df_display_formatted = df_display.applymap(
        lambda x: f"{x * 100:.2f}%" if pd.notnull(x) else ""
    )
    
    # Prepare for DataTable
    df_display_formatted = df_display_formatted.reset_index()
    df_display_formatted.rename(columns={'index': 'Year'}, inplace=True)
    
    # Create columns definition
    columns = [{"name": col, "id": col} for col in df_display_formatted.columns]
    
    # Get data (limit to first 6 rows)
    data = df_display_formatted.head(6).to_dict('records')
    
    return columns, data

def create_replacement_years_table(component_names: list):
    """Creates a table for users to input years to replacement for each component."""
    if not component_names:
        return None

    header = html.Thead(html.Tr([html.Th("Component"), html.Th("Years to Replacement (0-3)")]))
    
    rows = []
    for name in component_names:
        row = html.Tr([
            html.Td(name),
            html.Td(dcc.Dropdown(
                id={'type': 'replacement-year-dropdown', 'index': name},
                options=[{'label': str(i), 'value': i} for i in range(0, 4)],
                value=0,  # Default value
                clearable=False,
                style={'width': '100px'}
            ))
        ])
        rows.append(row)
        
    body = html.Tbody(rows)
    
    return dbc.Table([header, body], bordered=True, striped=True, hover=True, responsive=True, className="mt-4")

def create_header():
    """Create the main header component."""
    return dbc.Row([
        dbc.Col([
            html.H1("Major Component Replacement Modeling", className="text-center mb-2"),
            html.H5("Failure Rate - Analysis - Simulation", className="text-center text-muted mb-4")
        ])
    ])

def create_file_uploader():
    """Create the file upload component with enhanced styling."""
    return dbc.Card([
        dbc.CardHeader([
            html.H5("Component Failure Rate Data", 
                   style={'color': '#34495e', 'margin': '0', 'fontWeight': 'bold'})
        ]),
        dbc.CardBody([
            dbc.Row([
                # Left column (1/4): Upload and Parameters
                dbc.Col([
                    # File Upload
                    html.H6("Upload failure rate data (Excel file)", 
                           style={'marginBottom': '15px'}),
                    dcc.Upload(
                        id='upload-data',
                        children=html.Div([
                            html.I(className="fas fa-upload", style={'marginRight': '10px'}),
                            'Drag and Drop or ',
                            html.A('Select Files', style={'color': '#007bff', 'textDecoration': 'underline'})
                        ]),
                        style={
                            'width': '100%', 
                            'height': '60px', 
                            'lineHeight': '60px',
                            'borderWidth': '2px', 
                            'borderStyle': 'dashed',
                            'borderColor': '#007bff',
                            'borderRadius': '8px', 
                            'textAlign': 'center', 
                            'margin': '10px 0',
                            'backgroundColor': '#f8f9fa',
                            'cursor': 'pointer',
                            'transition': 'all 0.3s ease'
                        },
                        multiple=False
                    ),
                    
                    # Upload status and errors
                    dbc.Alert(id='upload-alert', is_open=False, dismissable=True),
                    
                    # Parameters - Compact style
                    html.Hr(),
                    html.H6("Parameters", style={'marginBottom': '10px'}),
                    dbc.Label("Number of Turbines", style={'fontSize': '14px', 'marginBottom': '5px'}),
                    dbc.Input(
                        id='n-turbines', 
                        type='number', 
                        value=10, 
                        min=1, 
                        max=300,
                        size='sm',
                        style={'width': '120px'}
                    ),
                    html.Div(id='replacement-years-table-container', className='mt-4'),
                    dbc.Button("Run Analysis", id='run-analysis-btn', color="primary", className="mt-4")
                ], width=3),
                
                # Right column (3/4): Preview table
                dbc.Col([
                    html.H6("Uploaded Component Failure Rates for Preview", 
                           style={'marginTop': '0', 'marginBottom': '15px'}),
                    dcc.Loading([
                        dash_table.DataTable(
                            id='preview-table',
                            columns=[],
                            data=[],
                            style_table={
                                'overflowX': 'auto',
                                'marginBottom': '15px'
                            },
                            style_cell={
                                'textAlign': 'center', 
                                'fontSize': 11,
                                'padding': '8px',
                                'fontFamily': 'Arial, sans-serif'
                            },
                            style_header={
                                'backgroundColor': '#f8f9fa',
                                'fontWeight': 'bold',
                                'border': '1px solid #dee2e6'
                            },
                            style_data={
                                'border': '1px solid #dee2e6'
                            },
                            page_size=6  # Show only first 6 rows like Streamlit
                        )
                    ]),
                    
                    # Info note similar to Streamlit
                    html.Div([
                        html.P("The data above shows the failure rates for each component over the years.",
                              style={
                                  'color': '#FF6666',
                                  'margin': '0',
                                  'fontSize': '14px',
                                  'fontStyle': 'italic'
                              })
                    ], style={
                        'backgroundColor': '#2E2E2E',
                        'padding': '10px',
                        'borderRadius': '5px',
                        'marginTop': '10px'
                    })
                ], width=9)
            ]),
            
            html.Hr(),
            
            # Analysis Results
            html.Div(id='analysis-table-container', style={'display': 'none'}, children=[
                html.H6("Failure Analysis"),
                dcc.Loading([
                    dash_table.DataTable(
                        id='analysis-table',
                        columns=[],
                        data=[],
                        style_table={
                            'overflowX': 'auto',
                            'height': '400px',
                            'overflowY': 'scroll'
                        },
                        style_cell={'textAlign': 'left', 'fontSize': 12},
                        export_format='xlsx'
                    )
                ])
            ])
        ])
    ], className="mb-3")

def create_analysis_charts():
    """Create the analysis charts component."""
    return dbc.Card([
        dbc.CardHeader("Analysis Charts"),
        dbc.CardBody([
            dcc.Loading([
                # Row 1: Total failures chart (1/4) and Summary chart (1/4)
                dbc.Row([
                    dbc.Col([
                        dcc.Graph(id='total-failures-chart')
                    ], width=6),  # 1/4 + 1/4 = 1/2 of row (6/12)
                    dbc.Col([
                        dcc.Graph(id='total-failures-summary-chart')
                    ], width=6)   # 1/4 + 1/4 = 1/2 of row (6/12)
                ], className="mb-3"),
                
                # Row 2: Stacked failures chart (2/4 = full width)
                dbc.Row([
                    dbc.Col([
                        dcc.Graph(id='stacked-failures-chart')
                    ], width=12)  # 2/4 = full width (12/12)
                ], className="mb-3"),
                
                # Stacked chart source table
                html.H6("Stacked Chart Data", className="mt-3"),
                dash_table.DataTable(
                    id='stacked-data-table',
                    columns=[],
                    data=[],
                    style_table={'overflowX': 'auto'},
                    style_cell={'textAlign': 'left', 'fontSize': 12},
                    export_format='xlsx'
                )
            ])
        ])
    ])

def create_simulation_panel():
    """Create the Monte Carlo simulation panel with extended range up to 100K simulations."""
    return dbc.Card([
        dbc.CardHeader([
            html.H5("Monte Carlo Simulation", style={'margin': '0', 'fontWeight': 'bold'}),
            html.Small("Optimized engine with Numba JIT compilation", className="text-muted")
        ]),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Label("Number of Simulations"),
                    dcc.Slider(
                        id='num-simulations',
                        min=100,
                        max=100000,
                        step=100,
                        value=1000,
                        marks={
                            100: '100',
                            1000: '1K',
                            5000: '5K',
                            10000: '10K',
                            25000: '25K',
                            50000: '50K',
                            100000: '100K'
                        },
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], width=12)
            ], className="mb-3"),

            dbc.Row([
                dbc.Col([
                    dbc.Label("Random Seed (Optional)"),
                    dbc.Input(id='random-seed', type='number', value=42, placeholder="Enter seed for reproducible results")
                ], width=12)
            ], className="mb-3"),

            dbc.Row([
                dbc.Col([
                    dbc.Button(
                        "Run Simulation",
                        id='run-simulation-btn',
                        color="primary",
                        size="lg",
                        className="w-100",
                        disabled=True
                    )
                ], width=12)
            ], className="mb-3"),

            # Simulation Duration Alert
            dbc.Alert(id='simulation-duration', is_open=False, duration=8000, color="success"),

            # Dynamic Thresholds - Enhanced with P50
            html.Div(id='threshold-cards', className="mb-3"),

            # Simulation Results
            dcc.Loading([
                dcc.Graph(id='simulation-histogram'),
                dcc.Graph(id='simulation-summary-chart')
            ])
        ])
    ])

def create_simulation_results_layout():
    """Create the enhanced layout for displaying simulation results with new visualizations."""
    return dbc.Card([
        dbc.CardHeader([
            html.H5("Simulation Results", style={'margin': '0', 'fontWeight': 'bold'}),
            html.Small("P10/P50/P90 Statistical Analysis", className="text-muted")
        ]),
        dbc.CardBody([
            # Enhanced Statistics Cards
            html.Div(id='enhanced-stats-cards', className="mb-4"),

            dcc.Loading([
                # Row 1: CDF Charts
                dbc.Row([
                    dbc.Col([
                        html.H6("Cumulative Distribution - Total Failures", className="text-center"),
                        dcc.Graph(id='cdf-total-failures')
                    ], width=6),
                    dbc.Col([
                        html.H6("Cumulative Distribution - Failure Rate", className="text-center"),
                        dcc.Graph(id='cdf-failure-rate')
                    ], width=6)
                ], className="mb-4"),

                # Row 2: Component Analysis
                dbc.Row([
                    dbc.Col([
                        html.H6("Component Contribution", className="text-center"),
                        dcc.Graph(id='component-contribution-pie')
                    ], width=4),
                    dbc.Col([
                        html.H6("P10/P50/P90 by Component", className="text-center"),
                        dcc.Graph(id='component-failures-boxplot')
                    ], width=8)
                ], className="mb-4"),

                # Row 3: Yearly Analysis with Confidence Bands
                dbc.Row([
                    dbc.Col([
                        html.H6("Yearly Failures with Confidence Bands (P10-P90)", className="text-center"),
                        dcc.Graph(id='yearly-confidence-bands')
                    ], width=12)
                ], className="mb-4"),

                # Row 4: Box Plots
                dbc.Row([
                    dbc.Col([
                        dcc.Graph(id='yearly-failures-boxplot')
                    ], width=6),
                    dbc.Col([
                        dcc.Graph(id='failed-turbines-histogram')
                    ], width=6)
                ], className="mb-4"),

                # Row 5: Heatmap
                dbc.Row([
                    dbc.Col([
                        html.H6("Component-Year Heatmap", className="text-center"),
                        dcc.Graph(id='year-component-heatmap')
                    ], width=12)
                ], className="mb-4"),

                # Row 6: Expected Failures Table
                dbc.Row([
                    dbc.Col([
                        html.H6("Expected Failures per Turbine per Year", className="mb-2"),
                        html.Div(id='failures-per-turbine-year-table')
                    ], width=12)
                ])
            ])
        ])
    ], className="mt-3")

def create_threshold_cards(thresholds):
    """Create dynamic threshold cards with P10/P50/P90."""
    p50 = thresholds.get('p50', thresholds.get('average', 0))
    return dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{thresholds['average']:.1f}", className="text-danger text-center"),
                    html.P("Mean", className="mb-0 text-center small")
                ])
            ], color="light", outline=True)
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{thresholds['p10']:.1f}", className="text-info text-center"),
                    html.P("P10 (Best)", className="mb-0 text-center small")
                ])
            ], color="light", outline=True)
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{p50:.1f}", className="text-success text-center"),
                    html.P("P50 (Median)", className="mb-0 text-center small")
                ])
            ], color="light", outline=True)
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{thresholds['p90']:.1f}", className="text-warning text-center"),
                    html.P("P90 (Worst)", className="mb-0 text-center small")
                ])
            ], color="light", outline=True)
        ], width=3)
    ])


def create_enhanced_stats_cards(stats_dict):
    """Create enhanced statistics cards showing multiple metrics with P10/P50/P90."""
    cards = []

    for key, stat in stats_dict.items():
        card = dbc.Col([
            dbc.Card([
                dbc.CardHeader(stat['title'], className="text-center py-1"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.Small("P10", className="text-muted"),
                            html.H6(f"{stat['p10']:.2f}", className="text-info mb-0")
                        ], width=3, className="text-center"),
                        dbc.Col([
                            html.Small("P50", className="text-muted"),
                            html.H6(f"{stat['p50']:.2f}", className="text-success mb-0")
                        ], width=3, className="text-center"),
                        dbc.Col([
                            html.Small("Mean", className="text-muted"),
                            html.H6(f"{stat['mean']:.2f}", className="text-danger mb-0")
                        ], width=3, className="text-center"),
                        dbc.Col([
                            html.Small("P90", className="text-muted"),
                            html.H6(f"{stat['p90']:.2f}", className="text-warning mb-0")
                        ], width=3, className="text-center")
                    ])
                ], className="py-2")
            ], className="h-100")
        ], width=4)
        cards.append(card)

    return dbc.Row(cards, className="g-2")

def create_store_components():
    """Create data store components."""
    return [
        dcc.Store(id='raw-rates-store'),
        dcc.Store(id='rates-for-analysis-store'),
        dcc.Store(id='failure-analysis-store'),
        dcc.Store(id='filtered-failure-analysis-store'),
        dcc.Store(id='simulation-results-store'),
        dcc.Store(id='failures-by-component-store'),
        dcc.Store(id='failures-by-year-store'),
        dcc.Store(id='failed-turbines-store'),
        dcc.Store(id='failures-by-year-component-store'),
        # New stores for enhanced simulation results
        dcc.Store(id='simulation-stats-store'),
        dcc.Store(id='component-stats-store'),
        dcc.Store(id='yearly-stats-store'),
        dcc.Store(id='turbine-stats-store'),
        dcc.Store(id='failure-rate-stats-store')
    ]