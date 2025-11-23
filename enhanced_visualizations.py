"""
Enhanced Visualizations for MCR Modeling.

This module provides advanced visualizations including:
- CDF (Cumulative Distribution Function) curves
- Confidence interval bands
- Component contribution breakdown
- Expected failures per turbine per year tables
- P10/P50/P90 statistical displays
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from simulation_engine import SimulationResults


def create_cdf_chart(
    data: np.ndarray,
    title: str = "Cumulative Distribution Function",
    x_label: str = "Value",
    show_percentiles: bool = True
) -> go.Figure:
    """
    Create a CDF chart with P10/P50/P90 markers.

    Args:
        data: 1D array of values
        title: Chart title
        x_label: X-axis label
        show_percentiles: Whether to show P10/P50/P90 lines
    """
    # Sort data for CDF
    sorted_data = np.sort(data)
    n = len(sorted_data)
    cdf = np.arange(1, n + 1) / n * 100  # As percentage

    fig = go.Figure()

    # Main CDF line
    fig.add_trace(go.Scatter(
        x=sorted_data,
        y=cdf,
        mode='lines',
        name='CDF',
        line=dict(color='#2E86AB', width=2),
        fill='tozeroy',
        fillcolor='rgba(46, 134, 171, 0.2)'
    ))

    if show_percentiles:
        # Calculate percentiles
        p10 = np.percentile(data, 10)
        p50 = np.percentile(data, 50)
        p90 = np.percentile(data, 90)

        # Add vertical lines for percentiles
        for pval, plabel, color in [
            (p10, 'P10', '#3498db'),
            (p50, 'P50 (Median)', '#27ae60'),
            (p90, 'P90', '#e74c3c')
        ]:
            fig.add_vline(
                x=pval,
                line_dash="dash",
                line_color=color,
                annotation_text=f"{plabel}: {pval:.1f}",
                annotation_position="top"
            )

            # Add horizontal line at the percentile level
            pct_level = float(plabel.replace('P', '').split()[0])
            fig.add_hline(
                y=pct_level,
                line_dash="dot",
                line_color=color,
                opacity=0.5
            )

    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title="Cumulative Probability (%)",
        yaxis=dict(range=[0, 100]),
        showlegend=False,
        template='plotly_white'
    )

    return fig


def create_total_failures_cdf(results: 'SimulationResults') -> go.Figure:
    """Create CDF chart for total failures."""
    return create_cdf_chart(
        results.total_failures_per_sim,
        title=f"CDF of Total Failures ({results.num_simulations:,} simulations)",
        x_label="Total Failures"
    )


def create_failures_per_turbine_year_cdf(results: 'SimulationResults') -> go.Figure:
    """Create CDF chart for failures per turbine per year rate."""
    rates = results.total_failures_per_sim / (results.num_turbines * results.num_years)
    return create_cdf_chart(
        rates,
        title="CDF of Failure Rate per Turbine-Year",
        x_label="Failures per Turbine per Year"
    )


def create_component_contribution_pie(results: 'SimulationResults') -> go.Figure:
    """Create pie chart showing component contribution to total failures."""
    # Get mean failures per component
    mean_failures = results.failures_by_component_per_sim.mean(axis=0)
    total = mean_failures.sum()

    # Calculate percentages
    percentages = (mean_failures / total * 100) if total > 0 else np.zeros_like(mean_failures)

    fig = go.Figure(data=[go.Pie(
        labels=results.component_names,
        values=mean_failures,
        textinfo='label+percent',
        textposition='inside',
        hovertemplate='<b>%{label}</b><br>Mean Failures: %{value:.1f}<br>Contribution: %{percent}<extra></extra>',
        marker=dict(colors=px.colors.qualitative.Set2)
    )])

    fig.update_layout(
        title="Component Contribution to Total Failures (Average)",
        template='plotly_white'
    )

    return fig


def create_component_contribution_bar(results: 'SimulationResults') -> go.Figure:
    """Create stacked bar chart showing P10/P50/P90 for each component."""
    stats = results.get_component_stats()

    fig = go.Figure()

    # Add bars for P10, P50, P90
    fig.add_trace(go.Bar(
        name='P10 (Best Case)',
        x=stats['Component'],
        y=stats['P10'],
        marker_color='#3498db'
    ))

    fig.add_trace(go.Bar(
        name='P50 (Median)',
        x=stats['Component'],
        y=stats['P50'] - stats['P10'],
        marker_color='#27ae60',
        base=stats['P10']
    ))

    fig.add_trace(go.Bar(
        name='P90 (Worst Case)',
        x=stats['Component'],
        y=stats['P90'] - stats['P50'],
        marker_color='#e74c3c',
        base=stats['P50']
    ))

    # Add mean markers
    fig.add_trace(go.Scatter(
        name='Mean',
        x=stats['Component'],
        y=stats['Mean'],
        mode='markers',
        marker=dict(symbol='diamond', size=12, color='black', line=dict(width=2, color='white'))
    ))

    fig.update_layout(
        title="Failures by Component: P10/P50/P90 Range",
        xaxis_title="Component",
        yaxis_title="Number of Failures",
        barmode='stack',
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )

    return fig


def create_yearly_confidence_bands(results: 'SimulationResults') -> go.Figure:
    """Create time series with P10-P90 confidence bands for yearly failures."""
    stats = results.get_yearly_stats()

    fig = go.Figure()

    # Add P10-P90 band (shaded area)
    fig.add_trace(go.Scatter(
        x=list(stats['Year']) + list(stats['Year'][::-1]),
        y=list(stats['P90']) + list(stats['P10'][::-1]),
        fill='toself',
        fillcolor='rgba(52, 152, 219, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='P10-P90 Range',
        showlegend=True
    ))

    # Add P50 line
    fig.add_trace(go.Scatter(
        x=stats['Year'],
        y=stats['P50'],
        mode='lines+markers',
        name='P50 (Median)',
        line=dict(color='#27ae60', width=3),
        marker=dict(size=8)
    ))

    # Add Mean line
    fig.add_trace(go.Scatter(
        x=stats['Year'],
        y=stats['Mean'],
        mode='lines+markers',
        name='Mean',
        line=dict(color='#e74c3c', width=2, dash='dash'),
        marker=dict(size=6)
    ))

    # Add P10 and P90 lines
    fig.add_trace(go.Scatter(
        x=stats['Year'],
        y=stats['P10'],
        mode='lines',
        name='P10',
        line=dict(color='#3498db', width=1, dash='dot')
    ))

    fig.add_trace(go.Scatter(
        x=stats['Year'],
        y=stats['P90'],
        mode='lines',
        name='P90',
        line=dict(color='#9b59b6', width=1, dash='dot')
    ))

    fig.update_layout(
        title="Failures by Year with Confidence Bands",
        xaxis_title="Year",
        yaxis_title="Number of Failures",
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )

    return fig


def create_turbine_stats_heatmap(results: 'SimulationResults', max_turbines: int = 50) -> go.Figure:
    """Create heatmap showing P50 failures per turbine per year."""
    # Limit turbines for readability
    num_show = min(results.num_turbines, max_turbines)

    # Get P50 for each turbine-year combination
    p50_matrix = np.percentile(results.failures_per_turbine_year_per_sim[:, :num_show, :], 50, axis=0)

    fig = go.Figure(data=go.Heatmap(
        z=p50_matrix.T,  # Transpose so years are rows, turbines are columns
        x=[f"T{i+1}" for i in range(num_show)],
        y=[f"Y{i+1}" for i in range(results.num_years)],
        colorscale='YlOrRd',
        colorbar=dict(title='P50 Failures')
    ))

    fig.update_layout(
        title=f"P50 Failures per Turbine per Year (First {num_show} Turbines)",
        xaxis_title="Turbine",
        yaxis_title="Year",
        template='plotly_white'
    )

    return fig


def create_failures_per_turbine_year_table(results: 'SimulationResults') -> pd.DataFrame:
    """Create table of expected failures per turbine per year with P10/P50/P90."""
    stats = results.get_failures_per_turbine_per_year_stats()

    # Add overall rate
    rate_stats = results.get_failures_per_turbine_per_year_rate()

    # Add summary row
    summary_row = pd.DataFrame([{
        'Year': 'Overall Rate',
        'Mean_Per_Turbine': rate_stats['mean_rate'],
        'Std_Per_Turbine': np.nan,
        'P10_Per_Turbine': rate_stats['p10_rate'],
        'P50_Per_Turbine': rate_stats['p50_rate'],
        'P90_Per_Turbine': rate_stats['p90_rate']
    }])

    result_df = pd.concat([stats, summary_row], ignore_index=True)

    # Rename columns for clarity
    result_df.columns = ['Year', 'Mean', 'Std', 'P10', 'P50', 'P90']

    return result_df


def create_summary_statistics_cards(results: 'SimulationResults') -> Dict:
    """Create dictionary of summary statistics for display cards."""
    total_stats = results.get_total_failures_stats()
    rate_stats = results.get_failures_per_turbine_per_year_rate()
    turbine_stats = results.get_failed_turbines_stats()

    return {
        'total_failures': {
            'title': 'Total Failures',
            'mean': total_stats['mean'],
            'p10': total_stats['p10'],
            'p50': total_stats['p50'],
            'p90': total_stats['p90']
        },
        'failure_rate': {
            'title': 'Failures/Turbine/Year',
            'mean': rate_stats['mean_rate'],
            'p10': rate_stats['p10_rate'],
            'p50': rate_stats['p50_rate'],
            'p90': rate_stats['p90_rate']
        },
        'failed_turbines': {
            'title': 'Turbines with Failures',
            'mean': turbine_stats['mean'],
            'p10': turbine_stats['p10'],
            'p50': turbine_stats['p50'],
            'p90': turbine_stats['p90']
        }
    }


def create_enhanced_histogram(
    data: np.ndarray,
    title: str,
    x_label: str,
    num_simulations: int,
    show_stats: bool = True
) -> go.Figure:
    """Create enhanced histogram with P10/P50/P90 lines and statistics."""
    fig = go.Figure()

    # Add histogram
    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=50,
        marker_color='#3498db',
        opacity=0.7,
        name='Distribution'
    ))

    if show_stats:
        # Calculate statistics
        mean_val = np.mean(data)
        p10 = np.percentile(data, 10)
        p50 = np.percentile(data, 50)
        p90 = np.percentile(data, 90)

        # Add vertical lines
        fig.add_vline(x=mean_val, line_dash="dash", line_color="red",
                      annotation_text=f"Mean: {mean_val:.1f}")
        fig.add_vline(x=p10, line_dash="dot", line_color="blue",
                      annotation_text=f"P10: {p10:.1f}")
        fig.add_vline(x=p50, line_dash="dot", line_color="green",
                      annotation_text=f"P50: {p50:.1f}")
        fig.add_vline(x=p90, line_dash="dot", line_color="orange",
                      annotation_text=f"P90: {p90:.1f}")

    fig.update_layout(
        title=f"{title} ({num_simulations:,} simulations)",
        xaxis_title=x_label,
        yaxis_title="Frequency",
        template='plotly_white',
        showlegend=False
    )

    return fig


def create_component_yearly_heatmap(results: 'SimulationResults') -> go.Figure:
    """Create heatmap of average failures by component and year."""
    # Calculate mean failures for each component-year combination
    # We need to compute this from the per-turbine data

    num_components = len(results.component_names)
    num_years = results.num_years

    # Average across simulations and turbines
    mean_by_year = results.failures_by_year_per_sim.mean(axis=0)
    mean_by_component = results.failures_by_component_per_sim.mean(axis=0)

    # For a proper heatmap, we'd need component-year breakdown
    # This is approximated by distributing proportionally
    total_mean = mean_by_year.sum()
    if total_mean > 0:
        component_proportions = mean_by_component / mean_by_component.sum()
        year_proportions = mean_by_year / mean_by_year.sum()

        # Create approximate heatmap data
        heatmap_data = np.outer(component_proportions, year_proportions) * total_mean
    else:
        heatmap_data = np.zeros((num_components, num_years))

    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        x=[f"Year {i+1}" for i in range(num_years)],
        y=results.component_names,
        colorscale='YlOrRd',
        colorbar=dict(title='Avg Failures')
    ))

    fig.update_layout(
        title="Average Failures by Component and Year",
        xaxis_title="Year",
        yaxis_title="Component",
        template='plotly_white'
    )

    return fig


def create_percentile_comparison_chart(results: 'SimulationResults') -> go.Figure:
    """Create grouped bar chart comparing P10/P50/P90 across metrics."""
    # Get stats for different metrics
    total_stats = results.get_total_failures_stats()
    rate_stats = results.get_failures_per_turbine_per_year_rate()
    turbine_stats = results.get_failed_turbines_stats()

    # Normalize to percentage of mean for comparison
    metrics = ['Total Failures', 'Failure Rate', 'Failed Turbines']

    fig = go.Figure()

    # Add bars for each percentile
    for pct, color, name in [
        ('p10', '#3498db', 'P10 (Best Case)'),
        ('p50', '#27ae60', 'P50 (Median)'),
        ('p90', '#e74c3c', 'P90 (Worst Case)')
    ]:
        values = [
            total_stats[pct],
            rate_stats[f'{pct}_rate'] * 100,  # Convert to percentage for display
            turbine_stats[pct]
        ]
        fig.add_trace(go.Bar(
            name=name,
            x=metrics,
            y=values,
            marker_color=color,
            text=[f'{v:.1f}' for v in values],
            textposition='auto'
        ))

    fig.update_layout(
        title="P10/P50/P90 Comparison Across Metrics",
        xaxis_title="Metric",
        yaxis_title="Value",
        barmode='group',
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )

    return fig


def create_all_visualizations(results: 'SimulationResults') -> Dict[str, go.Figure]:
    """Create all enhanced visualizations and return as dictionary."""
    return {
        'cdf_total_failures': create_total_failures_cdf(results),
        'cdf_failure_rate': create_failures_per_turbine_year_cdf(results),
        'component_contribution_pie': create_component_contribution_pie(results),
        'component_contribution_bar': create_component_contribution_bar(results),
        'yearly_confidence_bands': create_yearly_confidence_bands(results),
        'component_yearly_heatmap': create_component_yearly_heatmap(results),
        'histogram_total_failures': create_enhanced_histogram(
            results.total_failures_per_sim,
            "Distribution of Total Failures",
            "Total Failures",
            results.num_simulations
        ),
        'histogram_failed_turbines': create_enhanced_histogram(
            results.failed_turbines_per_sim,
            "Distribution of Failed Turbines",
            "Number of Failed Turbines",
            results.num_simulations
        )
    }
