import pandas as pd
import numpy as np
import io
import base64
import json
from typing import Dict, List, Tuple, Optional
from functools import lru_cache
import time
from multiprocessing import Pool, cpu_count
from analysis_failure import ComponentFailureAnalyzer, keep_results_columns
from summary import total_failure_summary_from_failure_analysis_df, failure_summary_by_year, failure_summary_by_turbine

# Import the new optimized simulation engine
from simulation_engine import (
    SimulationConfig,
    SimulationResults,
    run_simulation_chunked,
    NUMBA_AVAILABLE
)


def parse_uploaded_file(contents: str, filename: str) -> Dict[str, List[float]]:
    """
    Parse uploaded Excel file into component failure rates dictionary.
    Only Excel files (.xlsx, .xls) are supported.
    
    Args:
        contents: Base64 encoded file contents
        filename: Name of the uploaded file
        
    Returns:
        Dictionary with component names as keys and failure rates as values
        
    Raises:
        ValueError: If file format is unsupported or parsing fails
    """
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        
        # Only support Excel files
        if not filename.endswith(('.xlsx', '.xls')):
            raise ValueError("Only Excel files (.xlsx, .xls) are supported.")
        
        # Read Excel file
        df = pd.read_excel(io.BytesIO(decoded))
        
        # Convert DataFrame to dictionary format
        # Each column (component) becomes a key with list of failure rates
        component_rates = {}
        
        for column in df.columns:
            # Clean column name (strip whitespace)
            clean_column = str(column).strip()
            # Convert to list, handling NaN values
            rates = df[column].dropna().tolist()
            if rates:  # Only add if there are valid rates
                component_rates[clean_column] = rates
        
        return component_rates
        
    except Exception as e:
        raise ValueError(f"Error parsing Excel file: {str(e)}")

def run_single_simulation_for_aggregation(args: Tuple) -> Dict:
    """
    Helper function for multiprocessing. Runs a single simulation and returns detailed summaries.
    """
    component_rates, num_turbines, sim_index = args
    
    analyzer = ComponentFailureAnalyzer(num_turbines=num_turbines)
    failure_analysis_df = analyzer.analyze_component_failure(component_rates)
    
    if failure_analysis_df.empty:
        return {
            'simulation': sim_index + 1,
            'total_failures': 0,
            'failures_by_component': {},
            'failures_by_year': {},
            'failed_turbines': 0,
            'failures_by_year_component': {}
        }

    result_columns = [col for col in failure_analysis_df.columns if col.endswith('_result')]
    
    # 1. Total Failures
    total_failures = failure_analysis_df[result_columns].values.sum()
    
    # 2. Failures by Component
    failures_by_component = {}
    base_components = list(component_rates.keys())
    for base_comp in base_components:
        comp_cols = [col for col in result_columns if col.startswith(base_comp)]
        failures_by_component[base_comp] = int(failure_analysis_df[comp_cols].values.sum())

    # 3. Failures by Year
    failures_by_year = failure_analysis_df.set_index('Year')[result_columns].sum(axis=1).astype(int).to_dict()

    # 4. Number of Failed Turbines
    failed_turbines = 0
    for i in range(1, num_turbines + 1):
        turbine_cols = [col for col in result_columns if f'_{i}_' in col]
        if failure_analysis_df[turbine_cols].values.sum() > 0:
            failed_turbines += 1
            
    # 5. Failures by Year and Component
    failures_by_year_component = {}
    for base_comp in base_components:
        comp_cols = [col for col in result_columns if col.startswith(base_comp)]
        comp_failures_by_year = failure_analysis_df.set_index('Year')[comp_cols].sum(axis=1).astype(int)
        failures_by_year_component[base_comp] = comp_failures_by_year.to_dict()

    return {
        'simulation': sim_index + 1,
        'total_failures': int(total_failures),
        'failures_by_component': failures_by_component,
        'failures_by_year': failures_by_year,
        'failed_turbines': failed_turbines,
        'failures_by_year_component': failures_by_year_component
    }

def run_simulations_optimized(
    component_failure_rate: dict, 
    n_turbine: int, 
    num_simulations: int
) -> tuple:
    """
    Runs multiple simulation iterations in parallel and returns detailed aggregated results.
    """
    start_time = time.time()

    args = [(component_failure_rate, n_turbine, i) for i in range(num_simulations)]

    with Pool(processes=cpu_count()) as pool:
        results = pool.map(run_single_simulation_for_aggregation, args)

    duration = time.time() - start_time

    # --- Aggregate the detailed results ---

    # 1. Total Failures Summary
    total_failures_list = [{'Simulation': r['simulation'], 'Total_Failures': r['total_failures']} for r in results]
    total_failures_summary_df = pd.DataFrame(total_failures_list)

    # 2. Failures by Component Summary
    comp_failures_list = [r['failures_by_component'] for r in results]
    failures_by_component_df = pd.DataFrame(comp_failures_list)

    # 3. Failures by Year Summary
    year_failures_list = [r['failures_by_year'] for r in results]
    failures_by_year_df = pd.DataFrame(year_failures_list)

    # 4. Failed Turbines Summary
    failed_turbines_list = [{'Simulation': r['simulation'], 'Failed_Turbines': r['failed_turbines']} for r in results]
    failed_turbines_summary_df = pd.DataFrame(failed_turbines_list)
    
    # 5. Failures by Year and Component
    all_year_comp_failures = []
    for r in results:
        for comp, year_data in r['failures_by_year_component'].items():
            for year, failures in year_data.items():
                all_year_comp_failures.append({
                    'simulation': r['simulation'],
                    'component': comp,
                    'year': year,
                    'failures': failures
                })
    failures_by_year_component_df = pd.DataFrame(all_year_comp_failures)


    return (
        total_failures_summary_df,
        failures_by_component_df,
        failures_by_year_df,
        failed_turbines_summary_df,
        failures_by_year_component_df,
        duration
    )


def calculate_dynamic_thresholds(total_failures: List[int]) -> Dict[str, float]:
    """
    Calculate dynamic thresholds from simulation results.

    Args:
        total_failures: List of total failure counts from simulations

    Returns:
        Dictionary with average, P10, P50, and P90 thresholds
    """
    failures_array = np.array(total_failures)
    return {
        'average': np.mean(failures_array),
        'p10': np.percentile(failures_array, 10),
        'p50': np.percentile(failures_array, 50),
        'p90': np.percentile(failures_array, 90)
    }


def run_simulations_v2(
    component_failure_rate: dict,
    n_turbine: int,
    num_simulations: int,
    random_seed: Optional[int] = None
) -> Tuple[SimulationResults, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run optimized Monte Carlo simulation using the new vectorized engine.

    Returns both the new SimulationResults object and legacy DataFrames for backward compatibility.

    Args:
        component_failure_rate: Dictionary mapping component names to list of failure rates
        n_turbine: Number of turbines
        num_simulations: Number of simulation iterations
        random_seed: Optional random seed for reproducibility

    Returns:
        Tuple of (SimulationResults, total_failures_df, by_component_df, by_year_df,
                  failed_turbines_df, by_year_component_df)
    """
    # Configure simulation
    config = SimulationConfig(
        num_turbines=n_turbine,
        num_simulations=num_simulations,
        random_seed=random_seed,
        chunk_size=min(5000, num_simulations)  # Process in chunks of 5000
    )

    # Run optimized simulation
    results = run_simulation_chunked(component_failure_rate, config)

    # Convert to legacy DataFrames for backward compatibility
    # 1. Total Failures Summary
    total_failures_summary_df = pd.DataFrame({
        'Simulation': np.arange(1, num_simulations + 1),
        'Total_Failures': results.total_failures_per_sim
    })

    # 2. Failures by Component
    failures_by_component_df = pd.DataFrame(
        results.failures_by_component_per_sim,
        columns=results.component_names
    )

    # 3. Failures by Year
    failures_by_year_df = pd.DataFrame(
        results.failures_by_year_per_sim,
        columns=[i + 1 for i in range(results.num_years)]
    )

    # 4. Failed Turbines Summary
    failed_turbines_summary_df = pd.DataFrame({
        'Simulation': np.arange(1, num_simulations + 1),
        'Failed_Turbines': results.failed_turbines_per_sim
    })

    # 5. Failures by Year and Component (long format for heatmap)
    # Only include a sample for very large simulations to save memory
    sample_size = min(num_simulations, 1000)
    rows = []

    # We need to compute component-year breakdown from the data
    # Since we don't track this directly, we'll estimate proportionally
    for sim_idx in range(sample_size):
        total_sim_failures = results.total_failures_per_sim[sim_idx]
        if total_sim_failures == 0:
            continue

        comp_failures = results.failures_by_component_per_sim[sim_idx]
        year_failures = results.failures_by_year_per_sim[sim_idx]

        # Distribute proportionally (approximation)
        for comp_idx, comp in enumerate(results.component_names):
            comp_total = comp_failures[comp_idx]
            if comp_total == 0:
                continue

            # Distribute component failures across years proportionally
            year_total = year_failures.sum()
            if year_total > 0:
                for year in range(results.num_years):
                    year_prop = year_failures[year] / year_total
                    estimated_failures = int(round(comp_total * year_prop))
                    if estimated_failures > 0:
                        rows.append({
                            'simulation': sim_idx + 1,
                            'component': comp,
                            'year': year + 1,
                            'failures': estimated_failures
                        })

    failures_by_year_component_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=['simulation', 'component', 'year', 'failures']
    )

    return (
        results,
        total_failures_summary_df,
        failures_by_component_df,
        failures_by_year_df,
        failed_turbines_summary_df,
        failures_by_year_component_df
    )
