"""
Visualization functions for the MCE modeling application.
Contains chart creation and display functions for failure analysis.
"""

import pandas as pd
import plotly.graph_objects as go
from analysis_failure import get_component_failures_by_year_for_stacked_chart
from summary import total_failure_summary_from_failure_analysis_df


def create_stacked_failures_by_component_year_chart(
    filtered_failure_analysis_df: pd.DataFrame,
    component_failure_rates: dict  # Pass the dictionary for base component names
) -> go.Figure:
    """
    Creates a stacked bar chart of failures by base component and year.
    
    Args:
        filtered_failure_analysis_df (pd.DataFrame): DataFrame with failure analysis results
        component_failure_rates (dict): Dictionary containing the original component names
                                        and their failure rates for base component extraction
    
    Returns:
        go.Figure: Plotly figure object with stacked bar chart
    """
    # Call the function to get the data for the stacked chart, passing the rates dictionary
    failures_by_year_df = get_component_failures_by_year_for_stacked_chart(
        filtered_failure_analysis_df,
        component_failure_rates
    )

    if failures_by_year_df.empty:
        # Return empty figure with message
        fig = go.Figure()
        fig.add_annotation(
            text="No component failure data available to display stacked chart",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        return fig

    # Create the stacked bar chart
    fig = go.Figure()
    
    # Add bars for each component
    for component in failures_by_year_df.columns:
        fig.add_trace(
            go.Bar(
                x=failures_by_year_df.index,
                y=failures_by_year_df[component],
                name=component,
                hovertemplate=(
                    "<b>Year:</b> %{x}<br>"  # Year (from x-axis)
                    "<b>Component:</b> " + component + "<br>"  # Component name
                    "<b>Failures:</b> %{y}<br>"  # Failures count for this segment (from y-axis)
                    "<extra></extra>"  # Removes the default trace name from the bottom of the tooltip
                ),
                text=failures_by_year_df[component].apply(lambda x: f"{int(x)}"),
                textposition='auto',
                textfont=dict(size=12, color='black')
            )
        )
    
    # Add yearly totals as text on top of bars
    yearly_totals = failures_by_year_df.sum(axis=1)
    fig.add_trace(
        go.Scatter(
            x=yearly_totals.index,
            y=yearly_totals,
            mode='text',
            text=yearly_totals.apply(lambda x: f"{int(x)}"),  # Format as integer string
            textposition='top center',  # Position the text above the bars
            textfont=dict(size=14, color='black'),  # Adjust font size and color
            showlegend=False,  # Don't show this 'Total' in the legend
            hoverinfo='skip'  # Do not show hover information for the total text itself
        )
    )

    # Update layout
    fig.update_layout(
        title_text='Failures by Base Component and Year',
        xaxis_title='Year',
        yaxis_title='Total Failures',
        barmode='stack',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#34495e',
        height=400,
        xaxis=dict(tickmode='array', tickvals=failures_by_year_df.index)
    )
    
    return fig


def create_total_failures_chart(df: pd.DataFrame, raw_rates: dict) -> go.Figure:
    """
    Create a bar chart showing total expected failures by component.
    
    Args:
        df (pd.DataFrame): DataFrame with failure analysis data
        raw_rates (dict): Dictionary of raw rates to get base component names.
        
    Returns:
        go.Figure: Plotly figure object
    """
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", xref="paper", yref="paper", 
                          x=0.5, y=0.5, showarrow=False)
        return fig

    base_components = list(raw_rates.keys())
    component_totals = {comp: 0 for comp in base_components}

    # Iterate through the dataframe columns to sum up failures
    for col in df.columns:
        if col == 'Year':
            continue
        
        # Find which base component this column belongs to
        # Sort base_components by length descending to match longer names first
        for base_comp in sorted(base_components, key=len, reverse=True):
            if col.startswith(base_comp):
                component_totals[base_comp] += df[col].sum()
                break  # Move to next column once matched
    
    if not any(component_totals.values()):
        fig = go.Figure()
        fig.add_annotation(text="No component data available", xref="paper", yref="paper", 
                          x=0.5, y=0.5, showarrow=False)
        return fig
    
    components = list(component_totals.keys())
    totals = list(component_totals.values())
    
    fig = go.Figure(data=[
        go.Bar(x=components, y=totals,
               marker=dict(color=totals, colorscale='viridis'),
               text=[f"{int(t)}" for t in totals],
               textposition='auto')
    ])
    
    fig.update_layout(
        title="Total Expected Failures by Component",
        xaxis_title="Component",
        yaxis_title="Total Failures",
        showlegend=False
    )
    
    return fig


def create_failures_by_year_chart(df: pd.DataFrame) -> go.Figure:
    """
    Create a line chart showing total failures by year.
    
    Args:
        df (pd.DataFrame): DataFrame with failure analysis data
        
    Returns:
        go.Figure: Plotly figure object
    """
    if df.empty or 'Year' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available", xref="paper", yref="paper", 
                          x=0.5, y=0.5, showarrow=False)
        return fig
    
    # Sum failures by year (across all components and turbines)
    yearly_totals = df.set_index('Year').sum(axis=1)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=yearly_totals.index,
        y=yearly_totals.values,
        mode='lines+markers',
        name='Total Failures',
        line=dict(color='#1f77b4', shape='spline'),
        marker=dict(color='#1f77b4')
    ))
    
    fig.update_layout(
        title="Total Expected Failures by Year",
        xaxis_title="Year",
        yaxis_title="Total Failures"
    )
    
    return fig


def display_total_failures_summary_chart(filtered_failure_analysis_df: pd.DataFrame) -> go.Figure:
    """
    Create a horizontal bar chart showing total failures summary.
    
    Args:
        filtered_failure_analysis_df (pd.DataFrame): DataFrame with failure analysis results
        
    Returns:
        go.Figure: Plotly figure object with horizontal bar chart
    """
    if filtered_failure_analysis_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available for summary", xref="paper", yref="paper", 
                          x=0.5, y=0.5, showarrow=False)
        return fig
    
    # Get summary data using the existing function
    summary = total_failure_summary_from_failure_analysis_df(filtered_failure_analysis_df)
    
    # Create data for horizontal bar chart
    categories = ['Total Failures', 'Components Failed Multiple Times']
    values = [summary['total_failures'], summary['components_failed_multiple_times']]
    colors = ['#2E86AB', '#A23B72']  # Professional blue and red
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=categories,
        x=values,
        orientation='h',
        marker=dict(color=colors),
        text=[f"{int(v)}" for v in values],
        textposition='auto',
        textfont=dict(size=14, color='white'),
        hovertemplate=(
            "<b>%{y}:</b> %{x}<br>"
            "<extra></extra>"
        )
    ))
    
    fig.update_layout(
        title="Failure Analysis Summary",
        xaxis_title="Count",
        yaxis_title="",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#34495e',
        height=250,
        showlegend=False,
        margin=dict(l=150, r=50, t=80, b=50)
    )
    
    return fig