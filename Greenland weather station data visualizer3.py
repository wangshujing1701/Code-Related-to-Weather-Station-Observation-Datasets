# -*- coding: utf-8 -*-
"""
Core module: Meteorological data availability analyzer for station data.

This module provides functions to compute, for each variable category,
whether a station has at least one non-missing value per year.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Set, Union


def normalize_name(name: Union[str, float]) -> str:
    """
    Normalize a string by removing brackets (full/half-width) and spaces,
    and converting to lowercase.
    """
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    name = re.sub(r'[（）()\[\]{}]', '', name)
    name = re.sub(r'\s+', '', name)
    return name.lower()


def detect_time_columns(df: pd.DataFrame) -> Optional[str]:
    """
    Detect the time column in a DataFrame.
    Priority:
        1. Column named 'Date' (case-insensitive)
        2. Columns named 'Year' and 'Month' (combined to first day of month)
    Returns the column name to use as time (or None if not found).
    """
    col_lower_map = {col.lower(): col for col in df.columns}

    # Check for 'Date'
    if 'date' in col_lower_map:
        date_col = col_lower_map['date']
        try:
            # Test if can be parsed
            test_series = pd.to_datetime(df[date_col], errors='coerce')
            if not test_series.isna().all():
                return date_col
        except:
            pass

    # Check for Year/Month
    if 'year' in col_lower_map and 'month' in col_lower_map:
        year_col = col_lower_map['year']
        month_col = col_lower_map['month']
        # We'll construct a time column from these
        # Return a special flag indicating that we need to construct it
        return ('_constructed_year_month_', year_col, month_col)

    return None


def prepare_time_column(df: pd.DataFrame, time_col_spec: Optional[str] = None) -> pd.Series:
    """
    Add a time column (datetime) and a year column to the DataFrame.
    Returns a Series of years (int) for each row.
    """
    if time_col_spec is None:
        spec = detect_time_columns(df)
    else:
        spec = time_col_spec

    if spec is None:
        raise ValueError("No time column detected in DataFrame.")

    if isinstance(spec, tuple) and spec[0] == '_constructed_year_month_':
        # Construct from Year/Month columns
        _, year_col, month_col = spec
        # Ensure int
        years = pd.to_numeric(df[year_col], errors='coerce')
        months = pd.to_numeric(df[month_col], errors='coerce')
        # Create datetime (using first day of month)
        dt = pd.to_datetime(
            years.astype(str) + '-' + months.astype(str) + '-01',
            errors='coerce'
        )
        year_series = dt.dt.year
        return year_series
    else:
        # Use a Date column
        date_col = spec
        dt = pd.to_datetime(df[date_col], errors='coerce')
        year_series = dt.dt.year
        return year_series


def compute_category_availability(
    df: pd.DataFrame,
    categories_dict: Dict[str, List[str]],
    time_col_spec: Optional[str] = None
) -> Dict[str, pd.Series]:
    
    # Normalize categories (variable names to lower-case without spaces/brackets)
    norm_categories = {}
    for cat, var_list in categories_dict.items():
        norm_categories[cat] = {normalize_name(v) for v in var_list}

    # Get year series
    year_series = prepare_time_column(df, time_col_spec)
    if year_series.isna().all():
        return {cat: pd.Series(dtype=bool) for cat in categories_dict}

    # Map original column names to their normalized form
    col_norm_map = {}
    for col in df.columns:
        norm = normalize_name(col)
        col_norm_map[norm] = col

    result = {}
    for cat, norm_vars in norm_categories.items():
        # Find actual columns that belong to this category
        available_cols = []
        for norm_var in norm_vars:
            if norm_var in col_norm_map:
                available_cols.append(col_norm_map[norm_var])

        if not available_cols:
            result[cat] = pd.Series(dtype=bool)
            continue

        # Check, for each year, if any of these columns have non-nan anywhere in that year
        # Create a temporary DataFrame with year and the available columns
        temp = df[available_cols].copy()
        temp['_year'] = year_series
        # Drop rows with invalid year
        temp = temp.dropna(subset=['_year'])
        if temp.empty:
            result[cat] = pd.Series(dtype=bool)
            continue

        # Group by year and check if any value in the category columns is non-nan
        avail_by_year = temp.groupby('_year').apply(
            lambda g: g[available_cols].notna().any().any()
        )
        # Ensure boolean type
        avail_by_year = avail_by_year.astype(bool)
        result[cat] = avail_by_year

    return result


def merge_station_availability(
    station_availability_list: List[Dict[str, pd.Series]]
) -> Dict[str, Dict[int, bool]]:
    
    # Initialize dictionary
    merged = {}

    for single_result in station_availability_list:
        for cat, series in single_result.items():
            if cat not in merged:
                merged[cat] = {}
            for year, has_data in series.items():
                if has_data:
                    merged[cat][year] = True

    # Convert to dict of Series for easy plotting
    result = {}
    for cat, year_dict in merged.items():
        if year_dict:
            # Sort years
            years = sorted(year_dict.keys())
            result[cat] = pd.Series([year_dict[y] for y in years], index=years, dtype=bool)
        else:
            result[cat] = pd.Series(dtype=bool)
    return result