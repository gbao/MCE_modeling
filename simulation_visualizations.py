import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List

# --------------------------------------------------------------------------------------------------

def create_total_failures_histogram(total_failures_summary_df: pd.DataFrame, num_simulations: int) -> go.Figure:
    """
    Creates a histogram for the distribution of total failures from the simulation results.
    """
    if total_failures_summary_df.empty:
        return go.Figure()

    # Calculate thresholds
    failures = total_failures_summary_df['Total_Failures']
    thresholds = {
        'p10': failures.quantile(0.10),
        'p50': failures.quantile(0.50),
        'p90': failures.quantile(0.90),
        'average': failures.mean()
    }

    fig = px.histogram(
        total_failures_summary_df,
        x='Total_Failures',
        nbins=50,
        title=f"Distribution of Total Failures ({num_simulations:,} simulations)",
        labels={'Total_Failures': 'Total Failures', 'count': 'Frequency'}
    )

    fig.add_vline(x=thresholds['average'], line_dash="dash", annotation_text=f"Average: {thresholds['average']:.1f}", line_color="red")
    fig.add_vline(x=thresholds['p10'], line_dash="dot", annotation_text=f"P10: {thresholds['p10']:.1f}", line_color="blue")
    fig.add_vline(x=thresholds['p50'], line_dash="dot", annotation_text=f"P50 (Median): {thresholds['p50']:.1f}", line_color="green")
    fig.add_vline(x=thresholds['p90'], line_dash="dot", annotation_text=f"P90: {thresholds['p90']:.1f}", line_color="orange")

    return fig

# --------------------------------------------------------------------------------------------------

def create_component_failures_boxplot(failures_by_component_df: pd.DataFrame) -> go.Figure:
    """
    Creates a box plot for the distribution of failures for each component.
    """
    if failures_by_component_df.empty:
        return go.Figure()

    fig = px.box(
        failures_by_component_df.melt(),
        x='variable',
        y='value',
        title="Distribution of Failures per Component",
        labels={'variable': 'Component', 'value': 'Number of Failures'}
    )
    return fig

# --------------------------------------------------------------------------------------------------

def create_yearly_failures_boxplot(failures_by_year_df: pd.DataFrame) -> go.Figure:
    """
    Creates a box plot for the distribution of failures for each year.
    """
    if failures_by_year_df.empty:
        return go.Figure()

    fig = px.box(
        failures_by_year_df.melt(),
        x='variable',
        y='value',
        title="Distribution of Failures per Year",
        labels={'variable': 'Year', 'value': 'Number of Failures'}
    )
    return fig

# --------------------------------------------------------------------------------------------------

def create_failed_turbines_histogram(failed_turbines_summary_df: pd.DataFrame, num_simulations: int) -> go.Figure:
    """
    Creates a histogram for the distribution of the number of failed turbines.
    """
    if failed_turbines_summary_df.empty:
        return go.Figure()

    failures = failed_turbines_summary_df['Failed_Turbines']
    thresholds = {
        'p10': failures.quantile(0.10),
        'p50': failures.quantile(0.50),
        'p90': failures.quantile(0.90),
        'average': failures.mean()
    }

    fig = px.histogram(
        failed_turbines_summary_df,
        x='Failed_Turbines',
        nbins=20,
        title=f"Distribution of Number of Failed Turbines ({num_simulations:,} simulations)",
        labels={'Failed_Turbines': 'Number of Failed Turbines', 'count': 'Frequency'}
    )

    fig.add_vline(x=thresholds['average'], line_dash="dash", annotation_text=f"Average: {thresholds['average']:.1f}", line_color="red")
    fig.add_vline(x=thresholds['p10'], line_dash="dot", annotation_text=f"P10: {thresholds['p10']:.1f}", line_color="blue")
    fig.add_vline(x=thresholds['p50'], line_dash="dot", annotation_text=f"P50 (Median): {thresholds['p50']:.1f}", line_color="green")
    fig.add_vline(x=thresholds['p90'], line_dash="dot", annotation_text=f"P90: {thresholds['p90']:.1f}", line_color="orange")

    return fig

# --------------------------------------------------------------------------------------------------

def create_year_component_heatmap(failures_by_year_component_df: pd.DataFrame) -> go.Figure:
    """
    Creates a heatmap of the average number of failures per component per year.
    """
    if failures_by_year_component_df.empty:
        return go.Figure()

    # Aggregate to get the average failures
    heatmap_data = failures_by_year_component_df.groupby(['year', 'component'])['failures'].mean().reset_index()
    
    # Pivot the data for the heatmap
    heatmap_pivot = heatmap_data.pivot(index='component', columns='year', values='failures')

    fig = px.imshow(
        heatmap_pivot,
        labels=dict(x="Year", y="Component", color="Average Failures"),
        x=heatmap_pivot.columns,
        y=heatmap_pivot.index,
        title="Average Failures per Component per Year"
    )
    return fig
