# -*- coding: utf-8 -*-
"""
Core module: Greenland meteorological station data days analyzer.
Counts days with valid data per variable category and plots on map.
"""

import re
from typing import Dict, List, Optional, Set, Union

import pandas as pd
import numpy as np


def normalize_name(name: Union[str, float]) -> str:
    """
    Normalize a string by removing brackets (full/half-width) and spaces,
    and converting to lowercase.

    Args:
        name: Input string (station name, variable name, etc.)

    Returns:
        Normalized string
    """
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    name = re.sub(r'[（）()\[\]{}]', '', name)
    name = re.sub(r'\s+', '', name)
    return name.lower()


def normalize_variable_list(var_list: List[str]) -> Set[str]:
    """Return a set of normalized names for a list of variable strings."""
    return {normalize_name(v) for v in var_list}


def detect_time_column(df: pd.DataFrame) -> Optional[str]:
    """
    Detect the time column in a DataFrame.

    Priority:
        1. 'Date' column (case-insensitive)
        2. Combination of 'Year', 'Month', 'Day' columns

    Args:
        df: Input DataFrame

    Returns:
        Column name if detected, otherwise None
    """
    col_lower_map = {col.lower(): col for col in df.columns}

    # 1. Check for 'Date' column
    if 'date' in col_lower_map:
        date_col = col_lower_map['date']
        try:
            test_series = pd.to_datetime(df[date_col], errors='coerce')
            if not test_series.isna().all():
                return date_col
        except:
            pass

    # 2. Check for Year/Month/Day combination
    if 'year' in col_lower_map and 'month' in col_lower_map and 'day' in col_lower_map:
        year_col = col_lower_map['year']
        month_col = col_lower_map['month']
        day_col = col_lower_map['day']
        try:
            combined = pd.to_datetime(
                df[[year_col, month_col, day_col]].rename(
                    columns={year_col: 'year', month_col: 'month', day_col: 'day'}
                )
            )
            if not combined.isna().all():
                df['_auto_combined_date_'] = combined
                return '_auto_combined_date_'
        except:
            pass

    return None


def count_days_with_data(
    df: pd.DataFrame,
    time_col: str,
    category_vars_norm: Set[str]
) -> int:
    """
    Count the number of unique dates for which at least one variable in the
    category has a non-missing value.

    Args:
        df: DataFrame
        time_col: Name of the time column
        category_vars_norm: Set of normalized variable names belonging to a category

    Returns:
        Number of days with any data in that category
    """
    # Find columns that match the category
    available_cols = {}
    for col in df.columns:
        norm_col = normalize_name(col)
        if norm_col in category_vars_norm:
            available_cols[col] = norm_col

    if not available_cols:
        return 0

    # Ensure time column is datetime
    dt_series = pd.to_datetime(df[time_col], errors='coerce')
    if dt_series.isna().all():
        return 0

    # Group by date and check if any variable has non-nan on that day
    df_temp = df.copy()
    df_temp['_date'] = dt_series.dt.date

    days = 0
    for _, group in df_temp.groupby('_date'):
        # Check if any value in the available columns is non-nan
        if group[list(available_cols.keys())].notna().any().any():
            days += 1

    return days


def compute_category_days(
    df: pd.DataFrame,
    categories_mapping: Dict[str, List[str]],
    time_col: Optional[str] = None
) -> Dict[str, int]:
    """
    Compute the number of days with valid data for each category.

    Args:
        df: DataFrame containing station data
        categories_mapping: dict mapping category name to list of variable names
        time_col: Name of time column. If None, auto-detect.

    Returns:
        dict: {category_name: days_count}
    """
    # Build normalized category sets
    norm_categories = {
        cat: normalize_variable_list(var_list)
        for cat, var_list in categories_mapping.items()
    }

    # Detect time column if not provided
    if time_col is None:
        time_col = detect_time_column(df)
        if time_col is None:
            return {cat: 0 for cat in categories_mapping}

    # Compute days for each category
    result = {}
    for cat, norm_vars in norm_categories.items():
        result[cat] = count_days_with_data(df, time_col, norm_vars)

    return result