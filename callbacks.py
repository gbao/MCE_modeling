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
from dash import html, dash_table
import dash_bootstrap_components as dbc

from analysis_failure import (
    ComponentFailureAnalyzer,
    analyze_component_failure_cached,
    keep_results_columns,
    get_component_failures_by_year_for_stacked_chart
)
from utils import (
    parse_uploaded_file,
    run_simulations_optimized,
    run_simulations_v2,
    calculate_dynamic_thresholds,
    NUMBA_AVAILABLE
)
from components.ui_elements import (
    create_threshold_cards,
    create_formatted_preview_table,
    create_replacement_years_table,
    create_enhanced_stats_cards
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
from enhanced_visualizations import (
    create_total_failures_cdf,
    create_failures_per_turbine_year_cdf,
    create_component_contribution_pie,
    create_component_contribution_bar,
    create_yearly_confidence_bands,
    create_component_yearly_heatmap,
    create_enhanced_histogram,
    create_failures_per_turbine_year_table,
    create_summary_statistics_cards
)
from simulation_engine import SimulationResults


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
                error_msg = "Failed to load component failure rates. Please check the Excel file content."
                return {}, [], [], error_msg, True, "danger", True, None

            # Create formatted preview using the new function
            columns, data = create_formatted_preview_table(raw_rates)
            success_msg = f"Successfully loaded component failure rates from {filename}. Found {len(raw_rates)} components."

            # Create replacement years table
            replacement_years_table = create_replacement_years_table(list(raw_rates.keys()))

            return raw_rates, columns, data, success_msg, True, "success", False, replacement_years_table

        except Exception as e:
            error_msg = f"There was an error processing this file: {str(e)}"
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
                                     num_simulations: int, random_seed: int) -> Tuple:
        """Execute Monte Carlo simulation using the optimized engine and return all results."""
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="Click 'Run Simulation' to generate results",
                                xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)

        # Default empty returns for all outputs
        empty_returns = (
            {},  # simulation-results-store
            "",  # simulation-duration
            False,  # simulation-duration is_open
            [],  # threshold-cards
            empty_fig,  # simulation-histogram
            empty_fig,  # simulation-summary-chart
            {},  # failures-by-component-store
            {},  # failures-by-year-store
            {},  # failed-turbines-store
            {},  # failures-by-year-component-store
            {},  # simulation-stats-store
            {},  # component-stats-store
            {},  # yearly-stats-store
            {}   # failure-rate-stats-store
        )

        if not n_clicks or not rates_for_analysis:
            return empty_returns

        # Run optimized simulation using new engine
        (
            sim_results,
            total_failures_summary_df,
            failures_by_component_df,
            failures_by_year_df,
            failed_turbines_summary_df,
            failures_by_year_component_df
        ) = run_simulations_v2(
            rates_for_analysis,
            n_turbines,
            num_simulations,
            random_seed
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
                               annotation_text=f"Mean: {thresholds['average']:.1f}",
                               line_color="red", annotation_position="top")
        histogram_fig.add_vline(x=thresholds['p10'], line_dash="dot",
                               annotation_text=f"P10: {thresholds['p10']:.1f}",
                               line_color="blue", annotation_position="top left")
        histogram_fig.add_vline(x=thresholds['p50'], line_dash="dot",
                               annotation_text=f"P50: {thresholds['p50']:.1f}",
                               line_color="green", annotation_position="top")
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

        # Format duration with Numba status
        engine_type = "Numba JIT" if NUMBA_AVAILABLE else "NumPy"
        duration_text = f"Simulation completed in {sim_results.duration_seconds:.2f}s ({engine_type}) - {num_simulations:,} iterations"

        # Prepare data for storing
        simulation_results_store = {
            'total_failures': total_failures_summary_df.to_dict('records'),
            'thresholds': thresholds,
            'duration': sim_results.duration_seconds,
            'num_simulations': num_simulations,
            'num_turbines': n_turbines,
            'num_years': sim_results.num_years,
            'component_names': sim_results.component_names
        }

        # Get statistics for stores
        total_stats = sim_results.get_total_failures_stats()
        rate_stats = sim_results.get_failures_per_turbine_per_year_rate()
        failed_turbine_stats = sim_results.get_failed_turbines_stats()

        simulation_stats_store = create_summary_statistics_cards(sim_results)

        # Component stats
        component_stats_df = sim_results.get_component_stats()
        component_stats_store = component_stats_df.to_dict('records')

        # Yearly stats
        yearly_stats_df = sim_results.get_yearly_stats()
        yearly_stats_store = yearly_stats_df.to_dict('records')

        # Failure rate stats
        failure_rate_stats_store = rate_stats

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
            failures_by_year_component_df.to_dict('records'),
            simulation_stats_store,
            component_stats_store,
            yearly_stats_store,
            failure_rate_stats_store
        )


class EnhancedVisualizationCallbacks:
    """Handler for enhanced visualization callbacks."""

    @staticmethod
    def update_enhanced_visualizations(
        simulation_results_store: Dict,
        component_stats_store: List,
        yearly_stats_store: List,
        failure_rate_stats_store: Dict,
        by_component_data: List[Dict],
        by_year_data: List[Dict],
        failed_turbines_data: List[Dict],
        by_year_component_data: List[Dict],
        num_simulations: int
    ) -> Tuple:
        """Update all enhanced visualizations."""
        empty_fig = go.Figure()
        empty_fig.add_annotation(text="Run simulation to see results",
                                xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)

        # Default returns
        empty_returns = (
            [],  # enhanced-stats-cards
            empty_fig,  # cdf-total-failures
            empty_fig,  # cdf-failure-rate
            empty_fig,  # component-contribution-pie
            empty_fig,  # component-failures-boxplot
            empty_fig,  # yearly-confidence-bands
            empty_fig,  # yearly-failures-boxplot
            empty_fig,  # failed-turbines-histogram
            empty_fig,  # year-component-heatmap
            None  # failures-per-turbine-year-table
        )

        if not simulation_results_store or not by_component_data:
            return empty_returns

        # Recreate DataFrames
        by_component_df = pd.DataFrame(by_component_data)
        by_year_df = pd.DataFrame(by_year_data)
        failed_turbines_df = pd.DataFrame(failed_turbines_data)
        by_year_component_df = pd.DataFrame(by_year_component_data) if by_year_component_data else pd.DataFrame()

        # Get total failures array
        total_failures = np.array([r['Total_Failures'] for r in simulation_results_store.get('total_failures', [])])
        failed_turbines = np.array(failed_turbines_df['Failed_Turbines']) if not failed_turbines_df.empty else np.array([])

        num_turbines = simulation_results_store.get('num_turbines', 1)
        num_years = simulation_results_store.get('num_years', 1)

        # Create enhanced stats cards
        if simulation_results_store.get('simulation_stats_store'):
            stats_cards = create_enhanced_stats_cards(simulation_results_store['simulation_stats_store'])
        else:
            # Build from available data
            stats_dict = {
                'total_failures': {
                    'title': 'Total Failures',
                    'mean': np.mean(total_failures) if len(total_failures) > 0 else 0,
                    'p10': np.percentile(total_failures, 10) if len(total_failures) > 0 else 0,
                    'p50': np.percentile(total_failures, 50) if len(total_failures) > 0 else 0,
                    'p90': np.percentile(total_failures, 90) if len(total_failures) > 0 else 0
                },
                'failure_rate': {
                    'title': 'Failures/Turbine/Year',
                    'mean': failure_rate_stats_store.get('mean_rate', 0) if failure_rate_stats_store else 0,
                    'p10': failure_rate_stats_store.get('p10_rate', 0) if failure_rate_stats_store else 0,
                    'p50': failure_rate_stats_store.get('p50_rate', 0) if failure_rate_stats_store else 0,
                    'p90': failure_rate_stats_store.get('p90_rate', 0) if failure_rate_stats_store else 0
                },
                'failed_turbines': {
                    'title': 'Turbines with Failures',
                    'mean': np.mean(failed_turbines) if len(failed_turbines) > 0 else 0,
                    'p10': np.percentile(failed_turbines, 10) if len(failed_turbines) > 0 else 0,
                    'p50': np.percentile(failed_turbines, 50) if len(failed_turbines) > 0 else 0,
                    'p90': np.percentile(failed_turbines, 90) if len(failed_turbines) > 0 else 0
                }
            }
            stats_cards = create_enhanced_stats_cards(stats_dict)

        # CDF for total failures
        if len(total_failures) > 0:
            cdf_total = create_cdf_from_array(total_failures, "CDF of Total Failures", "Total Failures")
        else:
            cdf_total = empty_fig

        # CDF for failure rate
        if len(total_failures) > 0 and num_turbines > 0 and num_years > 0:
            failure_rates = total_failures / (num_turbines * num_years)
            cdf_rate = create_cdf_from_array(failure_rates, "CDF of Failure Rate per Turbine-Year", "Failures per Turbine per Year")
        else:
            cdf_rate = empty_fig

        # Component contribution pie
        if not by_component_df.empty:
            mean_by_comp = by_component_df.mean()
            component_pie = go.Figure(data=[go.Pie(
                labels=mean_by_comp.index.tolist(),
                values=mean_by_comp.values,
                textinfo='label+percent',
                hovertemplate='<b>%{label}</b><br>Mean Failures: %{value:.1f}<br>Contribution: %{percent}<extra></extra>'
            )])
            component_pie.update_layout(title="Component Contribution to Total Failures", template='plotly_white')
        else:
            component_pie = empty_fig

        # Component boxplot
        component_boxplot = create_component_failures_boxplot(by_component_df)

        # Yearly confidence bands
        if yearly_stats_store:
            yearly_stats_df = pd.DataFrame(yearly_stats_store)
            yearly_bands = create_yearly_confidence_bands_from_df(yearly_stats_df)
        else:
            yearly_bands = empty_fig

        # Yearly boxplot
        yearly_boxplot = create_yearly_failures_boxplot(by_year_df)

        # Failed turbines histogram
        failed_turbines_hist = create_failed_turbines_histogram(failed_turbines_df, num_simulations)

        # Year-component heatmap
        year_component_heatmap = create_year_component_heatmap(by_year_component_df)

        # Failures per turbine per year table
        if failure_rate_stats_store and yearly_stats_store:
            table_df = create_failures_table_from_stats(yearly_stats_store, failure_rate_stats_store, num_turbines)
            table_component = create_datatable_from_df(table_df)
        else:
            table_component = html.Div("No data available")

        return (
            stats_cards,
            cdf_total,
            cdf_rate,
            component_pie,
            component_boxplot,
            yearly_bands,
            yearly_boxplot,
            failed_turbines_hist,
            year_component_heatmap,
            table_component
        )


def create_cdf_from_array(data: np.ndarray, title: str, x_label: str) -> go.Figure:
    """Create CDF chart from numpy array."""
    sorted_data = np.sort(data)
    n = len(sorted_data)
    cdf = np.arange(1, n + 1) / n * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sorted_data,
        y=cdf,
        mode='lines',
        name='CDF',
        line=dict(color='#2E86AB', width=2),
        fill='tozeroy',
        fillcolor='rgba(46, 134, 171, 0.2)'
    ))

    # Add percentile lines
    p10 = np.percentile(data, 10)
    p50 = np.percentile(data, 50)
    p90 = np.percentile(data, 90)

    fig.add_vline(x=p10, line_dash="dash", line_color="#3498db", annotation_text=f"P10: {p10:.1f}")
    fig.add_vline(x=p50, line_dash="dash", line_color="#27ae60", annotation_text=f"P50: {p50:.1f}")
    fig.add_vline(x=p90, line_dash="dash", line_color="#e74c3c", annotation_text=f"P90: {p90:.1f}")

    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title="Cumulative Probability (%)",
        yaxis=dict(range=[0, 100]),
        template='plotly_white'
    )

    return fig


def create_yearly_confidence_bands_from_df(stats_df: pd.DataFrame) -> go.Figure:
    """Create confidence bands chart from yearly stats DataFrame."""
    fig = go.Figure()

    # Add P10-P90 band
    fig.add_trace(go.Scatter(
        x=list(stats_df['Year']) + list(stats_df['Year'][::-1]),
        y=list(stats_df['P90']) + list(stats_df['P10'][::-1]),
        fill='toself',
        fillcolor='rgba(52, 152, 219, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='P10-P90 Range'
    ))

    # Add P50 line
    fig.add_trace(go.Scatter(
        x=stats_df['Year'],
        y=stats_df['P50'],
        mode='lines+markers',
        name='P50 (Median)',
        line=dict(color='#27ae60', width=3)
    ))

    # Add Mean line
    fig.add_trace(go.Scatter(
        x=stats_df['Year'],
        y=stats_df['Mean'],
        mode='lines+markers',
        name='Mean',
        line=dict(color='#e74c3c', width=2, dash='dash')
    ))

    fig.update_layout(
        title="Failures by Year with Confidence Bands (P10-P90)",
        xaxis_title="Year",
        yaxis_title="Number of Failures",
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )

    return fig


def create_failures_table_from_stats(yearly_stats: List, rate_stats: Dict, num_turbines: int) -> pd.DataFrame:
    """Create failures per turbine per year table from stats."""
    rows = []
    for stat in yearly_stats:
        rows.append({
            'Year': int(stat['Year']),
            'Mean Failures': f"{stat['Mean']:.2f}",
            'P10': f"{stat['P10']:.2f}",
            'P50': f"{stat['P50']:.2f}",
            'P90': f"{stat['P90']:.2f}",
            'Per Turbine (Mean)': f"{stat['Mean'] / num_turbines:.4f}" if num_turbines > 0 else "N/A"
        })

    # Add summary row
    rows.append({
        'Year': 'Overall Rate',
        'Mean Failures': '-',
        'P10': f"{rate_stats.get('p10_rate', 0):.4f}",
        'P50': f"{rate_stats.get('p50_rate', 0):.4f}",
        'P90': f"{rate_stats.get('p90_rate', 0):.4f}",
        'Per Turbine (Mean)': f"{rate_stats.get('mean_rate', 0):.4f}"
    })

    return pd.DataFrame(rows)


def create_datatable_from_df(df: pd.DataFrame):
    """Create a Dash DataTable component from DataFrame."""
    return dash_table.DataTable(
        columns=[{"name": col, "id": col} for col in df.columns],
        data=df.to_dict('records'),
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'center', 'fontSize': 12, 'padding': '8px'},
        style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold'},
        export_format='xlsx'
    )


# Legacy compatibility
class SimulationVisualizationCallbacks:
    """Handler for simulation visualization related callbacks (legacy)."""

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
simulation_visualization_callbacks = SimulationVisualizationCallbacks()
enhanced_visualization_callbacks = EnhancedVisualizationCallbacks()

# Export individual callback functions for easy importing
handle_file_upload = failure_analysis_callbacks.handle_file_upload
perform_failure_analysis = failure_analysis_callbacks.perform_failure_analysis
update_analysis_visualizations = visualization_callbacks.update_analysis_visualizations
execute_monte_carlo_simulation = simulation_callbacks.execute_monte_carlo_simulation
update_simulation_visualizations = simulation_visualization_callbacks.update_simulation_visualizations
update_enhanced_visualizations = enhanced_visualization_callbacks.update_enhanced_visualizations
