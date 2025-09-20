import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from functools import lru_cache
import warnings
warnings.filterwarnings('ignore')

class ComponentFailureAnalyzer:
    """Optimized component failure analysis for wind turbine major components."""
    
    def __init__(self, num_turbines: int = 100):
        self.num_turbines = num_turbines
        self._cache_clear_threshold = 1000
        
    @staticmethod
    @lru_cache(maxsize=256)
    def _validate_and_convert_rates(rates_tuple: tuple) -> np.ndarray:
        """Convert and validate failure rates with caching."""
        rates = np.array(rates_tuple, dtype=np.float64)
        # Handle NaN values
        rates = np.nan_to_num(rates, nan=0.0, posinf=0.0, neginf=0.0)
        # Convert decimal rates to percentages if needed
        rates = np.where(rates <= 1.0, rates * 100, rates)
        # Cap maximum failure rate at 100%
        rates = np.clip(rates, 0.0, 100.0)
        return rates
    
    def analyze_component_failure(self, component_rates: Dict[str, List[float]]) -> pd.DataFrame:
        """
        Analyzes component failure over time based on given failure rates
        and simulated random thresholds, expanded for multiple turbines.
        
        Args:
            component_rates: Dictionary with component names as keys and failure rates as values
                            (e.g., 0.05 for 0.05% failure rate)
            
        Returns:
            DataFrame with year index and columns ordered by turbine, then component:
            - ComponentName_TurbineNum_rate: Failure rate (as percentage 0-100)
            - ComponentName_TurbineNum_random: Random threshold (0-100)
            - ComponentName_TurbineNum_result: Failure result (0=Good, 1=Failed)
        """
        if not component_rates:
            return pd.DataFrame()
        
        # Determine number of years from the longest rate sequence
        num_years = max(len(rates) for rates in component_rates.values() if rates)
        if num_years == 0:
            return pd.DataFrame()
        
        # Keep original rates as-is for proper comparison logic
        # Input: 0.05 should compare with random 0-100, so convert to same scale
        validated_rates = {}
        for component, rates_list in component_rates.items():
            if rates_list:
                rates_array = np.array(rates_list, dtype=np.float64)
                # Handle NaN values
                rates_array = np.nan_to_num(rates_array, nan=0.0, posinf=0.0, neginf=0.0)
                # Keep rates as-is - 0.05 (0.05% failure rate) compares directly with random 0-100
                # No conversion needed - failures should be rare
                # Cap at 100%
                rates_array = np.clip(rates_array, 0.0, 100.0)
                validated_rates[component] = rates_array
        
        # Pre-allocate data structures for better performance
        ordered_columns = []
        df_data = {}
        
        # Generate all column names and random data upfront
        for turbine_idx in range(1, self.num_turbines + 1):
            for component_name in validated_rates.keys():
                rate_col = f"{component_name}_{turbine_idx}_rate"
                random_col = f"{component_name}_{turbine_idx}_random"
                result_col = f"{component_name}_{turbine_idx}_result"
                
                ordered_columns.extend([rate_col, random_col, result_col])
                
                # Pre-allocate arrays
                df_data[rate_col] = np.zeros(num_years, dtype=np.float64)
                df_data[random_col] = np.random.rand(num_years) * 100  # 0-100 range
                df_data[result_col] = np.zeros(num_years, dtype=np.int8)
        
        # Create DataFrame WITHOUT year index initially
        failure_analysis_df = pd.DataFrame(df_data)
        
        # Optimized failure simulation using vectorized operations where possible
        for turbine_idx in range(1, self.num_turbines + 1):
            for component_name, original_rates in validated_rates.items():
                rate_col = f"{component_name}_{turbine_idx}_rate"
                random_col = f"{component_name}_{turbine_idx}_random"
                result_col = f"{component_name}_{turbine_idx}_result"
                
                n_rates = len(original_rates)
                current_rate_index = 0
                
                # Get random values for this component/turbine (already generated)
                random_values = failure_analysis_df[random_col].values
                rate_values = failure_analysis_df[rate_col].values
                result_values = failure_analysis_df[result_col].values
                
                # Simulate year by year (can't fully vectorize due to dependency on previous failures)
                for year_idx in range(num_years):
                    # Set current rate based on component age since last failure
                    current_rate = original_rates[current_rate_index % n_rates]
                    rate_values[year_idx] = current_rate
                    
                    # CRITICAL: Compare failure rate (0-100) with random (0-100)
                    # If random <= failure_rate, then failure occurs
                    is_failed = random_values[year_idx] <= current_rate
                    result_values[year_idx] = int(is_failed)
                    
                    # Update rate index for next year
                    if is_failed:
                        current_rate_index = 0  # Reset after failure
                    else:
                        current_rate_index += 1  # Age the component
                
                # Update DataFrame with computed values
                failure_analysis_df[rate_col] = np.round(rate_values, 2)  # Round to 2 decimals
                failure_analysis_df[result_col] = result_values
        
        # Round all random columns to 2 decimal places
        for col in failure_analysis_df.columns:
            if '_random' in col:
                failure_analysis_df[col] = np.round(failure_analysis_df[col], 2)
        
        # Add Year column as first column (not as index for DataTable display)
        failure_analysis_df.insert(0, 'Year', np.arange(1, num_years + 1))
        
        # Reorder columns: Year first, then all ordered columns
        final_columns = ['Year'] + ordered_columns
        failure_analysis_df = failure_analysis_df[final_columns]
        
        return failure_analysis_df
    
    @staticmethod
    def keep_results_columns(failure_analysis_df: pd.DataFrame) -> pd.DataFrame:
        """
        Filters the DataFrame to keep only the Year column and result columns for each component and turbine.
        Shortens column names by removing the '_result' suffix.

        Args:
            failure_analysis_df (pd.DataFrame): The DataFrame containing failure analysis data.

        Returns:
            pd.DataFrame: A DataFrame containing Year and result columns with shortened names.
        """
        if failure_analysis_df.empty:
            return failure_analysis_df
        
        result_columns = [col for col in failure_analysis_df.columns if col.endswith('_result')]
        # Include Year column with result columns
        columns_to_keep = ['Year'] + result_columns
        # Using .loc for explicit column selection is good practice
        filtered_df = failure_analysis_df.loc[:, columns_to_keep].copy()
        
        # Shorten column names by removing '_result' suffix
        new_columns = {}
        for col in filtered_df.columns:
            if col.endswith('_result'):
                new_columns[col] = col.replace('_result', '')
            else:
                new_columns[col] = col  # Keep Year as is
        
        filtered_df.rename(columns=new_columns, inplace=True)
        return filtered_df
    
    @staticmethod
    def get_component_failures_by_year_for_stacked_chart(filtered_failure_analysis_df: pd.DataFrame, original_component_failure_rates: dict) -> pd.DataFrame:
        """
        Transforms the filtered failure analysis DataFrame into a format suitable for a stacked bar chart,
        showing total failures per base component per year.

        Args:
            filtered_failure_analysis_df (pd.DataFrame): DataFrame with 'Year' as index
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
        # Handle both _result columns and shortened column names
        all_result_columns = [col for col in df.columns if '_result' in col]
        if not all_result_columns:
            # Handle shortened column names (from keep_results_columns)
            all_result_columns = [col for col in df.columns if col != 'Year' and '_' in col]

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

                # More robust matching logic for both _result and shortened formats:
                if result_col.startswith(f"{base_name}_"):
                    suffix_after_base = result_col[len(f"{base_name}_"):]
                    # Handle _result format
                    if suffix_after_base.startswith('result') or \
                       (suffix_after_base[0].isdigit() and f"_{suffix_after_base}".endswith('_result')):
                        column_to_base_component_map[result_col] = base_name
                        assigned = True
                        break
                    # Handle shortened format (e.g., "Gearbox_1" for "Gearbox")
                    elif suffix_after_base[0].isdigit():
                        column_to_base_component_map[result_col] = base_name
                        assigned = True
                        break
                # Check exact matches
                elif result_col == f"{base_name}_result" or result_col == base_name:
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
    
    @staticmethod
    def get_base_component_names(original_component_failure_rates: dict) -> list:
        """
        Extract base component names from the original component failure rates dictionary.
        
        Args:
            original_component_failure_rates (dict): Dictionary with component names as keys
            
        Returns:
            list: List of unique base component names
        """
        return list(original_component_failure_rates.keys())
    
    def get_summary_statistics(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Get optimized summary statistics."""
        if df.empty:
            return {}
            
        stats = {}
        
        # Total failures by component
        component_totals = df.groupby('Component')['Expected_Failures'].agg([
            'sum', 'mean', 'std', 'min', 'max'
        ]).round(2)
        
        stats['by_component'] = component_totals.to_dict('index')
        
        # Total failures by year
        year_totals = df.groupby('Year')['Expected_Failures'].agg([
            'sum', 'mean', 'std', 'min', 'max'
        ]).round(2)
        
        stats['by_year'] = year_totals.to_dict('index')
        
        # Overall statistics
        stats['overall'] = {
            'total_expected_failures': float(df['Expected_Failures'].sum()),
            'average_failure_rate': float(df['Failure_Rate_Percent'].mean()),
            'max_failure_rate': float(df['Failure_Rate_Percent'].max()),
            'components_analyzed': int(df['Component'].nunique()),
            'years_analyzed': int(df['Year'].nunique())
        }
        
        return stats
    
    @staticmethod
    def validate_data_format(data: Dict[str, List[float]]) -> Tuple[bool, str]:
        """Validate input data format."""
        if not data:
            return False, "No data provided"
            
        if not isinstance(data, dict):
            return False, "Data must be a dictionary"
            
        for component, rates in data.items():
            if not isinstance(component, str):
                return False, f"Component names must be strings, got {type(component)}"
                
            if not isinstance(rates, (list, tuple)):
                return False, f"Failure rates for {component} must be a list or tuple"
                
            if len(rates) == 0:
                return False, f"No failure rates provided for component {component}"
                
            # Check if all rates are numeric
            try:
                np.array(rates, dtype=np.float64)
            except (ValueError, TypeError):
                return False, f"All failure rates for {component} must be numeric"
        
        return True, "Data format is valid"

# Standalone functions for backward compatibility with existing code
def analyze_component_failure(component_rates: Dict[str, List[float]], num_turbines: int = 100) -> pd.DataFrame:
    """Backward compatible function."""
    analyzer = ComponentFailureAnalyzer(num_turbines)
    return analyzer.analyze_component_failure(component_rates)

def keep_results_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Backward compatible function."""
    return ComponentFailureAnalyzer.keep_results_columns(df)

def get_component_failures_by_year_for_stacked_chart(df: pd.DataFrame, original_component_failure_rates: dict = None) -> pd.DataFrame:
    """Backward compatible function that handles both _result and shortened column names."""
    if original_component_failure_rates is None:
        # For backward compatibility, try to infer from column names
        # First try _result columns, then try shortened names
        result_columns = [col for col in df.columns if col.endswith('_result')]
        
        if not result_columns:
            # Handle shortened column names (like 'Gearbox_1' instead of 'Gearbox_1_result')
            result_columns = [col for col in df.columns if col != 'Year' and '_' in col]
        
        base_components = {}
        for col in result_columns:
            # Extract base component name
            if col.endswith('_result'):
                # Original format: Gearbox_1_result -> Gearbox
                parts = col.replace('_result', '').split('_')
            else:
                # Shortened format: Gearbox_1 -> Gearbox  
                parts = col.split('_')
            
            if len(parts) >= 2 and parts[-1].isdigit():
                base_name = '_'.join(parts[:-1])  # Remove the number part
            else:
                base_name = '_'.join(parts)
            base_components[base_name] = [0.0]  # Dummy rates, just need the keys
        original_component_failure_rates = base_components
    
    return ComponentFailureAnalyzer.get_component_failures_by_year_for_stacked_chart(df, original_component_failure_rates)

# Performance optimization utilities
class AnalysisCache:
    """Cache manager for analysis results."""
    
    def __init__(self, max_size: int = 128):
        self.max_size = max_size
        self._cache = {}
        self._access_order = []
    
    def get_cache_key(self, component_rates: Dict[str, List[float]], num_turbines: int) -> str:
        """Generate cache key for analysis results."""
        # Create a deterministic hash of the input
        import hashlib
        import json
        
        data_str = json.dumps({
            'rates': component_rates,
            'turbines': num_turbines
        }, sort_keys=True)
        
        return hashlib.md5(data_str.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[pd.DataFrame]:
        """Get cached result."""
        if key in self._cache:
            # Move to end (most recently used)
            self._access_order.remove(key)
            self._access_order.append(key)
            return self._cache[key].copy()
        return None
    
    def set(self, key: str, value: pd.DataFrame) -> None:
        """Cache result with LRU eviction."""
        if len(self._cache) >= self.max_size:
            # Remove least recently used
            oldest = self._access_order.pop(0)
            del self._cache[oldest]
        
        self._cache[key] = value.copy()
        self._access_order.append(key)
    
    def clear(self) -> None:
        """Clear cache."""
        self._cache.clear()
        self._access_order.clear()

# Global cache instance
_analysis_cache = AnalysisCache()

def analyze_component_failure_cached(component_rates: Dict[str, List[float]], num_turbines: int = 100) -> pd.DataFrame:
    """Cached version of analysis function."""
    cache_key = _analysis_cache.get_cache_key(component_rates, num_turbines)
    
    # Try to get from cache
    cached_result = _analysis_cache.get(cache_key)
    if cached_result is not None:
        return cached_result
    
    # Compute and cache
    result = analyze_component_failure(component_rates, num_turbines)
    _analysis_cache.set(cache_key, result)
    
    return result

if __name__ == "__main__":
    # Example usage and basic testing
    sample_data = {
        'Gearbox': [0.02, 0.025, 0.03, 0.035, 0.04],
        'Generator': [0.015, 0.02, 0.025, 0.03, 0.035],
        'Main_Bearing': [0.01, 0.015, 0.02, 0.025, 0.03]
    }
    
    print("Testing optimized analysis functions...")
    
    # Test data validation
    analyzer = ComponentFailureAnalyzer(100)
    is_valid, message = analyzer.validate_data_format(sample_data)
    print(f"Data validation: {is_valid} - {message}")
    
    # Test analysis
    result_df = analyzer.analyze_component_failure(sample_data)
    print(f"\nAnalysis completed. Shape: {result_df.shape}")
    print(result_df.head())
    
    # Test summary statistics
    stats = analyzer.get_summary_statistics(result_df)
    print(f"\nOverall statistics: {stats['overall']}")
    
    # Test stacked chart data
    stacked_df = analyzer.get_component_failures_by_year_for_stacked_chart(result_df)
    print(f"\nStacked chart data shape: {stacked_df.shape}")
    
    print("All tests completed successfully!")