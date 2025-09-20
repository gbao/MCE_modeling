"""
Callbacks module containing all business logic for the Dash app.
Separates business logic from UI components and main app structure.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import base64
import io
from typing import Dict, List, Tuple, Any

from analysis_failure import (
    ComponentFailureAnalyzer,
    analyze_component_failure_cached,
    keep_results_columns,
    get_component_failures_by_year_for_stacked_chart
)
from utils import (
    parse_uploaded_file,
    run_simulations_optimized,
    calculate_dynamic_thresholds
)
from components.ui_elements import (
    create_threshold_cards,
    create_formatted_preview_table,
    create_replacement_years_table
)
from visualizations import (
    create_stacked_failures_by_component_year_chart,
    create_total_failures_chart,
    create_failures_by_year_chart,
    display_total_failures_summary_chart
)
from simulation_visualizations import (
    create_total_failures_histogram,
    create_component_failures_boxplot,
    create_yearly_failures_boxplot,
    create_failed_turbines_histogram,
    create_year_component_heatmap
)

class FailureAnalysisCallbacks:
    """Handler for failure analysis related callbacks."""
    
    @staticmethod
    def handle_file_upload(contents: str, filename: str) -> Tuple[Dict, List, List, str, bool, str, bool, Any]:
        """Handle file upload and parsing - Excel files only."""
        if contents is None:
            return {}, [], [], "", False, "info", True, None
        
        try:
            # Use single parse_uploaded_file function for Excel files only
            raw_rates = parse_uploaded_file(contents, filename)
            
            if not raw_rates:
                error_msg = "❌ Failed to load component failure rates. Please check the Excel file content."
                return {}, [], [], error_msg, True, "danger", True, None
            
            # Create formatted preview using the new function
            columns, data = create_formatted_preview_table(raw_rates)
            success_msg = f"✅ Successfully loaded component failure rates from {filename}. Found {len(raw_rates)} components."
            
            # Create replacement years table
            replacement_years_table = create_replacement_years_table(list(raw_rates.keys()))
            
            return raw_rates, columns, data, success_msg, True, "success", False, replacement_years_table
            
        except Exception as e:
            error_msg = f"❌ There was an error processing this file: {str(e)}"
            return {}, [], [], error_msg, True, "danger", True, None

    @staticmethod
    def perform_failure_analysis(n_clicks: int, raw_rates: Dict, n_turbines: int) -> Tuple[Dict, List, List, List, List]:
        """Use ComponentFailureAnalyzer class for optimized failure analysis."""
        if n_clicks is None or not raw_rates or not n_turbines:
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
        
        # Create columns with proper formatting for FULL failure_analysis_df
        columns = [
            {"name": col, "id": col, "type": "numeric", "format": {"specifier": ".2f"}} 
            if col.endswith('_rate') or col.endswith('_random')
            else {"name": col, "id": col} for col in failure_analysis_df.columns
        ]
        data = failure_analysis_df.to_dict('records')
        
        return (rates_for_analysis, failure_analysis_df.to_dict('records'), 
                filtered_df.to_dict('records'), columns, data)

class VisualizationCallbacks:
    """Handler for visualization related callbacks."""
    
    @staticmethod
    def update_analysis_visualizations(filtered_data: List[Dict], raw_rates: Dict) -> Tuple[go.Figure, go.Figure, go.Figure, List, List]:
        """Update analysis charts and tables using new visualization functions."""
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="No data available", xref="paper", yref="paper", 
                                x=0.5, y=0.5, showarrow=False)
        
        if not filtered_data or not raw_rates:
            return empty_fig, empty_fig, empty_fig, [], []
        
        df = pd.DataFrame(filtered_data)
        
        # Use new visualization functions
        fig1 = create_total_failures_chart(df, raw_rates)
        fig3 = create_stacked_failures_by_component_year_chart(df, raw_rates)
        fig4 = display_total_failures_summary_chart(df)  # New summary chart
        
        # Get stacked data for table using the same function that fig3 uses
        try:
            stacked_df = get_component_failures_by_year_for_stacked_chart(df, raw_rates)
            if not stacked_df.empty:
                # Reset index to make Year a regular column for the table
                stacked_df_for_table = stacked_df.reset_index()
                stacked_columns = [{"name": col, "id": col, "type": "numeric", "format": {"specifier": ".0f"}} 
                                 if col != 'Year' else {"name": col, "id": col} for col in stacked_df_for_table.columns]
                stacked_data = stacked_df_for_table.to_dict('records')
            else:
                stacked_columns = []
                stacked_data = []
        except Exception as e:
            print(f"Error creating stacked data table: {e}")
            stacked_columns = []
            stacked_data = []
        
        return fig1, fig3, fig4, stacked_columns, stacked_data

class SimulationCallbacks:
    """Handler for Monte Carlo simulation related callbacks."""
    
    @staticmethod
    def execute_monte_carlo_simulation(n_clicks: int, rates_for_analysis: Dict, n_turbines: int, 
                                     num_simulations: int, random_seed: int) -> Tuple[Dict, str, bool, Any, go.Figure, go.Figure, Dict, Dict, Dict, Dict]:
        """Execute Monte Carlo simulation and display results."""
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="Click 'Run Simulation' to generate results", 
                                xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        
        if not n_clicks or not rates_for_analysis:
            return {}, "", False, [], empty_fig, empty_fig, {}, {}, {}, {}
        
        # Set random seed if provided
        if random_seed:
            np.random.seed(random_seed)
        
        # Run simulations
        total_failures_summary_df, failures_by_component_df, failures_by_year_df, failed_turbines_summary_df, failures_by_year_component_df, duration = run_simulations_optimized(
            rates_for_analysis, n_turbines, num_simulations
        )
        
        # Calculate thresholds for total failures
        thresholds = calculate_dynamic_thresholds(total_failures_summary_df['Total_Failures'].tolist())
        
        # Create threshold cards
        threshold_cards = create_threshold_cards(thresholds)
        
        # Create histogram for total failures
        histogram_fig = px.histogram(
            total_failures_summary_df, 
            x='Total_Failures',
            nbins=50,
            title=f"Distribution of Total Failures ({num_simulations:,} simulations)",
            labels={'Total_Failures': 'Total Failures', 'count': 'Frequency'}
        )
        
        # Add threshold lines to histogram
        histogram_fig.add_vline(x=thresholds['average'], line_dash="dash", 
                               annotation_text=f"Average: {thresholds['average']:.1f}", 
                               line_color="red", annotation_position="top")
        histogram_fig.add_vline(x=thresholds['p10'], line_dash="dot", 
                               annotation_text=f"P10: {thresholds['p10']:.1f}", 
                               line_color="blue", annotation_position="top left")
        histogram_fig.add_vline(x=thresholds['p90'], line_dash="dot", 
                               annotation_text=f"P90: {thresholds['p90']:.1f}", 
                               line_color="orange", annotation_position="top right")
        
        # Create summary chart for average failures by year
        avg_failures_by_year = failures_by_year_df.mean().reset_index()
        avg_failures_by_year.columns = ['Year', 'Average_Failures']

        if not avg_failures_by_year.empty:
            summary_fig = px.bar(
                avg_failures_by_year,
                x='Year',
                y='Average_Failures',
                title="Average Failures by Year (Simulation Results)",
                color='Average_Failures',
                color_continuous_scale='plasma'
            )
            summary_fig.update_layout(showlegend=False)
        else:
            summary_fig = go.Figure()
            summary_fig.add_annotation(text="No year-based data available", 
                                      xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        
        duration_text = f"✅ Simulation completed in {duration:.2f} seconds with {num_simulations:,} iterations"
        
        # Prepare data for storing
        simulation_results_store = {
            'total_failures': total_failures_summary_df.to_dict('records'),
            'thresholds': thresholds,
            'duration': duration
        }
        
        return (
            simulation_results_store, 
            duration_text, 
            True, 
            threshold_cards, 
            histogram_fig, 
            summary_fig,
            failures_by_component_df.to_dict('records'),
            failures_by_year_df.to_dict('records'),
            failed_turbines_summary_df.to_dict('records'),
            failures_by_year_component_df.to_dict('records')
        )

class SimulationVisualizationCallbacks:
    """Handler for simulation visualization related callbacks."""
    
    @staticmethod
    def update_simulation_visualizations(by_component_data: List[Dict], by_year_data: List[Dict], 
                                         failed_turbines_data: List[Dict], by_year_component_data: List[Dict], num_simulations: int) -> Tuple[go.Figure, go.Figure, go.Figure, go.Figure]:
        """Update simulation visualization charts."""
        
        if not by_component_data:
            empty_fig = go.Figure()
            empty_fig.add_annotation(text="Run simulation to see results", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
            return empty_fig, empty_fig, empty_fig, empty_fig

        by_component_df = pd.DataFrame(by_component_data)
        by_year_df = pd.DataFrame(by_year_data)
        failed_turbines_df = pd.DataFrame(failed_turbines_data)
        by_year_component_df = pd.DataFrame(by_year_component_data)

        component_failures_boxplot = create_component_failures_boxplot(by_component_df)
        yearly_failures_boxplot = create_yearly_failures_boxplot(by_year_df)
        failed_turbines_hist = create_failed_turbines_histogram(failed_turbines_df, num_simulations)
        year_component_heatmap = create_year_component_heatmap(by_year_component_df)

        return component_failures_boxplot, yearly_failures_boxplot, failed_turbines_hist, year_component_heatmap


# Convenience instances for easy importing
failure_analysis_callbacks = FailureAnalysisCallbacks()
visualization_callbacks = VisualizationCallbacks()
simulation_callbacks = SimulationCallbacks()
simulation_visualization_callbacks = SimulationVisualizationCallbacks() # New instance

# Export individual callback functions for easy importing
handle_file_upload = failure_analysis_callbacks.handle_file_upload
perform_failure_analysis = failure_analysis_callbacks.perform_failure_analysis
update_analysis_visualizations = visualization_callbacks.update_analysis_visualizations
execute_monte_carlo_simulation = simulation_callbacks.execute_monte_carlo_simulation
update_simulation_visualizations = simulation_visualization_callbacks.update_simulation_visualizations # New export