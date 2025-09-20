import pandas as pd
import numpy as np
from functools import lru_cache
import re
from typing import Dict, Tuple
from analysis_failure import ComponentFailureAnalyzer   

def total_failure_summary_from_failure_analysis_df(filtered_failure_analysis_df: pd.DataFrame) -> pd.Series:
    """
    Optimized: Summarizes the failure analysis results by calculating the total number of failures 
    throughout the lifetime of the wind park and number of components that failed multiple times.
    
    Optimizations:
    - Use .values for numpy speed
    - Early return for empty DataFrames
    - Ensure integer types for results
    """
    if filtered_failure_analysis_df.empty:
        return pd.Series({'total_failures': 0, 'components_failed_multiple_times': 0})

    # Exclude 'Year' column if it exists and calculate total failures
    if 'Year' in filtered_failure_analysis_df.columns:
        failure_columns = filtered_failure_analysis_df.drop(columns=['Year'])
    else:
        failure_columns = filtered_failure_analysis_df
    
    # Calculate total failures using numpy for faster computation (exclude Year column)
    total_failures = failure_columns.values.sum()  # .values converts to numpy array for speed

    # Calculate components failed multiple times (vectorized operation)
    component_turbine_failure_counts = failure_columns.sum(axis=0)
    components_failed_multiple_times = (component_turbine_failure_counts > 1).sum()

    return pd.Series({
        'total_failures': int(total_failures),  # Ensure integer type
        'components_failed_multiple_times': int(components_failed_multiple_times)
    })

def failure_summary_by_year(filtered_failure_analysis_df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimized: Summarizes failures by year using efficient vectorized operations.
    
    Optimizations:
    - Early return for empty DataFrames
    - More efficient DataFrame construction
    - Better column naming consistency
    """
    if filtered_failure_analysis_df.empty:
        return pd.DataFrame(columns=['total_failures_per_year'])
    
    # Vectorized sum across columns (axis=1) for each year
    total_failures_per_year = filtered_failure_analysis_df.sum(axis=1)

    # More efficient DataFrame construction
    result_df = pd.DataFrame({
        'total_failures_per_year': total_failures_per_year
    })

    return result_df

@lru_cache(maxsize=64)
def _extract_turbine_numbers_cached(columns_tuple: tuple) -> tuple:
    """Cached extraction of turbine numbers from column names using optimized regex."""
    result_columns = [col for col in columns_tuple if '_result' in col]
    
    # Compile regex once for better performance
    turbine_pattern = re.compile(r'_(\d+)_result$')
    turbine_numbers = set()
    
    for col in result_columns:
        match = turbine_pattern.search(col)
        if match:
            turbine_numbers.add(int(match.group(1)))
    
    return tuple(sorted(turbine_numbers))

def failure_summary_by_turbine(filtered_failure_analysis_df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimized: Summarizes failures by turbine with significant performance improvements.
    
    Optimizations:
    - Use cached turbine number extraction
    - Vectorized operations using regex patterns
    - Eliminated nested loops and multiple string operations
    - More efficient column filtering
    """
    if filtered_failure_analysis_df.empty:
        return pd.DataFrame(columns=['WTG_No', 'total_failures'])
    
    # Use cached function for turbine number extraction (major performance improvement)
    columns_tuple = tuple(filtered_failure_analysis_df.columns)
    turbine_numbers = _extract_turbine_numbers_cached(columns_tuple)
    
    if not turbine_numbers:
        return pd.DataFrame(columns=['WTG_No', 'total_failures'])
    
    # Create regex pattern once for efficiency
    turbine_pattern = re.compile(r'_(\d+)_result$')
    
    # Vectorized approach: create mapping of columns to turbine numbers
    col_to_turbine = {}
    for col in filtered_failure_analysis_df.columns:
        if '_result' in col:
            match = turbine_pattern.search(col)
            if match:
                col_to_turbine[col] = int(match.group(1))
    
    # Process turbines efficiently
    turbine_failures = []
    for turbine_num in turbine_numbers:
        # Filter columns for current turbine using pre-computed mapping
        turbine_cols = [col for col, turb_num in col_to_turbine.items() if turb_num == turbine_num]
        
        if turbine_cols:
            # Vectorized sum using .values for numpy speed
            total_failures = filtered_failure_analysis_df[turbine_cols].values.sum()
            turbine_failures.append({
                'WTG_No': f'WTG_{turbine_num}',
                'total_failures': int(total_failures)  # Ensure integer type
            })

    return pd.DataFrame(turbine_failures)

@lru_cache(maxsize=32)
def _create_column_mapping_cached(columns_tuple: tuple, base_components_tuple: tuple) -> Dict[str, str]:
    """Create optimized column to base component mapping with caching."""
    base_component_names_sorted = sorted(base_components_tuple, key=len, reverse=True)
    column_to_base_component_map = {}
    
    result_columns = [col for col in columns_tuple if '_result' in col]
    
    for result_col in result_columns:
        assigned = False
        for base_name in base_component_names_sorted:
            # Optimized pattern matching using startswith (faster than regex for simple cases)
            if result_col.startswith(f"{base_name}_"):
                suffix_after_base = result_col[len(f"{base_name}_"):]
                if (suffix_after_base.startswith('result') or 
                    (suffix_after_base and suffix_after_base[0].isdigit() and 
                     suffix_after_base.endswith('_result'))):
                    column_to_base_component_map[result_col] = base_name
                    assigned = True
                    break
            elif result_col == f"{base_name}_result":
                column_to_base_component_map[result_col] = base_name
                assigned = True
                break
        
        if not assigned:
            print(f"Warning: Column '{result_col}' could not be assigned to a known base component.")
    
    return column_to_base_component_map

def get_component_failures_by_year_for_stacked_chart(filtered_failure_analysis_df: pd.DataFrame, original_component_failure_rates: dict) -> pd.DataFrame:
    """
    Transforms the filtered failure analysis DataFrame into a format suitable for a stacked bar chart,
    showing total failures per base component per year.

    Args:
        iltered_failure_analysis_df (pd.DataFrame): DataFrame with 'Year' as index
                                                     and component_X_result columns (e.g., 'blade_1_result').
        original_component_failure_rates (dict): The dictionary containing the original component names
                                                  and their failure rates. Its keys define the base components.

    Returns:
        pd.DataFrame: A DataFrame with 'Year' as index and base component names as columns,
                      containing total failures for each component in that year.
    """
    # Make a copy to avoid modifying the original DataFrame if 'Year' needs to be set as index
    df = filtered_failure_analysis_df.copy()

    # Ensure 'Year' is the index. If it's a column, set it as index.
    if 'Year' in df.columns:
        df = df.set_index('Year')
    
    # Ensure the index is sorted for chronological plotting
    df.index.name = "Year"  # Set the index name to 'Year' for clarity
    df = df.sort_index()

    base_component_names_unique = ComponentFailureAnalyzer.get_base_component_names(original_component_failure_rates)
    # Sort base component names by length (longest first) to ensure correct matching
    base_component_names_unique_sorted = sorted(base_component_names_unique, key=len, reverse=True)

    # Extract base component names from the original component list
    all_result_columns = [col for col in df.columns if '_result' in col]

    # This dictionary will map each result column (e.g., 'Blade_1_result') to its *single* base component (e.g., 'Blade')
    column_to_base_component_map = {}

    for result_col in all_result_columns:
        assigned = False
        for base_name in base_component_names_unique_sorted: # Iterate through sorted base names (longest first)
            # Check for a precise match:
            # Does the column start with the base name followed by an underscore (for instance numbers)?
            # OR is it an exact match for a component name directly followed by '_result' (no instance number)?
            
            # Example:
            # base_name = 'Blade_Bearing'
            # result_col = 'Blade_Bearing_1_result' -> True for startsWith
            #
            # base_name = 'Blade'
            # result_col = 'Blade_Bearing_1_result' -> False for exact match 'Blade_' (because of the next char 'B')
            # This logic will need to be very precise.

            # More robust matching logic:
            # 1. Check if the column starts with the base_name followed by an underscore, AND the character after that underscore is a digit.
            #    (e.g., "Blade_1_result" for "Blade", "Blade_Bearing_1_result" for "Blade_Bearing")
            if result_col.startswith(f"{base_name}_"):
                suffix_after_base = result_col[len(f"{base_name}_"):]
                if suffix_after_base.startswith('result') or \
                   (suffix_after_base[0].isdigit() and f"_{suffix_after_base}".endswith('_result')):
                    column_to_base_component_map[result_col] = base_name
                    assigned = True
                    break # Break from inner loop once assigned (longest match found)
            # 2. Check if the column is exactly `base_name_result` (for components without instance numbers)
            elif result_col == f"{base_name}_result":
                 column_to_base_component_map[result_col] = base_name
                 assigned = True
                 break

        if not assigned:
            # This handles cases where a result column exists but doesn't match any derived base component.
            # This should ideally not happen if get_base_component_names is correct and covers all types.
            print(f"Warning: Column '{result_col}' could not be assigned to a known base component.")
            # You might consider putting these in an 'Other' category or ignoring them.

    # Initialize a DataFrame to hold failures by component for each year
    failures_by_component_year = pd.DataFrame(index=df.index.unique().sort_values())

    # Iterate over each base component name (in alphabetical order for consistent DataFrame columns)
    for component_name in sorted(base_component_names_unique): # Use sorted original for consistent column order
        cols_for_this_component = [col for col, base in column_to_base_component_map.items() if base == component_name]

        if cols_for_this_component:
            # Sum failures for the current component across its instances for each year,
            # then group by Year index and sum again to aggregate if multiple rows for a year exist.
            component_yearly_sum = df[cols_for_this_component].sum(axis=1).groupby(level='Year').sum()
            failures_by_component_year[component_name] = component_yearly_sum.reindex(failures_by_component_year.index, fill_value=0)
        else:
            # If no columns are found for a component for all years, ensure it gets a column of zeros
            failures_by_component_year[component_name] = 0 

    failures_by_component_year = failures_by_component_year.fillna(0) # Final fallback for any NaNs
    return failures_by_component_year