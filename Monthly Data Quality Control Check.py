# -*- coding: utf-8 -*-
"""
Core quality control module for monthly meteorological data.
Requires input DataFrame to have 'Year' and 'Month' columns (integers).
All comparisons are based on historical same-month statistics across years.
"""

import pandas as pd
import numpy as np
import re


class MonthlyMeteoQCCore:
    """
    Core QC algorithms for monthly meteorological data.
    All methods are stateless and operate on pandas Series/DataFrame.
    """

    # Exact column name mapping
    TARGET_COLUMN_MAP = {
        'tem': 'temperature', 'tem_i': 'temperature', 'tem_l': 'temperature',
        'tem_u': 'temperature', 'tem_2': 'temperature',
        'tem_cs500_l': 'temperature', 'tem_cs500_u': 'temperature',
        'wind speed': 'wind_speed', 'Wind speed_i': 'wind_speed',
        'Wind speed_l': 'wind_speed', 'Wind speed_u': 'wind_speed',
        'Wind speed_10': 'wind_speed', 'Wind (max) speed': 'wind_speed',
        'wind speed(x)_u': 'wind_speed', 'wind speed(y)_u': 'wind_speed',
        'wind speed(x)_l': 'wind_speed', 'wind speed(y)_l': 'wind_speed',
        'wind speed(x)_i': 'wind_speed', 'wind speed(y)_i': 'wind_speed',
        'wind direction': 'wind_direction', 'Wind direction_i': 'wind_direction',
        'Wind direction_l': 'wind_direction', 'Wind direction_u': 'wind_direction',
        'Wind direction_10': 'wind_direction',
        'Wind (max) direction': 'wind_direction',
        'Wind（max) direction': 'wind_direction',
        'wind direction (max)': 'wind_direction',
        'RH': 'humidity', 'RH_u': 'humidity', 'RH_l': 'humidity',
        'RH_i': 'humidity', 'RH_2': 'humidity',
        'RH_ice_u': 'humidity', 'RH_ice_l': 'humidity', 'RH_ice_i': 'humidity',
        'DSR': 'radiation', 'DSR_cor': 'radiation', 'USR': 'radiation',
        'USR_cor': 'radiation', 'DLR': 'radiation', 'ULR': 'radiation',
        'pressure': 'pressure', 'pressure_u': 'pressure',
        'pressure_l': 'pressure', 'pressure_i': 'pressure',
        'Precipitation': 'precipitation', 'Precipitation_u_cor': 'precipitation',
        'Precipitation_l_cor': 'precipitation',
        'sensor_height_l': 'height', 'sensor_height_u': 'height',
    }

    # Backup regex patterns (case-insensitive)
    PATTERNS = {
        'temperature': [r'tem', r'temp', r'temperature', r'气温', r'温度', r'TTT'],
        'pressure': [r'pressure', r'pres', r'气压', r'大气压', r'PRES'],
        'humidity': [r'rh', r'humidity', r'相对湿度', r'湿度', r'HUM'],
        'wind_direction': [
            r'wind\s*direction', r'wd', r'风向', r'wind_dir',
            r'wind\s*[（(]?max[）)]?\s*direction',
        ],
        'wind_speed': [
            r'^wind\s*speed', r'ws', r'风速', r'wind_spd',
            r'wind\s*\(?max\)?\s*speed',
            r'wind\s*speed_[a-z0-9]+',
            r'wind\s*speed\s*\([xy]\)_[a-z0-9]+',
            r'ws_[a-z0-9]+',
        ],
        'radiation': [r'dsr', r'usr', r'dlr', r'ulr', r'辐射'],
        'precipitation': [r'precipitation', r'precip', r'rain', r'降水'],
    }

    @classmethod
    def detect_element_type(cls, column_name: str) -> str:
        """
        Detect element type from column name using exact map or regex patterns.
        Returns one of: temperature, pressure, humidity, wind_direction,
                        wind_speed, radiation, precipitation, or None.
        """
        col = str(column_name)
        if col in cls.TARGET_COLUMN_MAP:
            return cls.TARGET_COLUMN_MAP[col]

        col_lower = col.lower()
        for etype, patterns in cls.PATTERNS.items():
            if any(re.search(p, col_lower, re.IGNORECASE) for p in patterns):
                return etype
        return None

    @classmethod
    def run_quality_control(cls, data: pd.DataFrame, element_type: str, element_col: str) -> pd.Series:
        """
        Run all applicable QC checks for a given element type and column (monthly version).

        Parameters:
            data: DataFrame with at least 'Year' and 'Month' columns (integers).
                  The target column must be numeric.
            element_type: one of temperature, pressure, humidity, wind_direction,
                          wind_speed, radiation, precipitation.
            element_col: actual column name in data.

        Returns:
            A pandas Series of integer flag values (same length as data).
            0 = valid, >0 = cumulative flag code (1,2,4,8 bitwise-coded),
            NaN = missing/not checked.
        """
        # Prepare working copy and flags
        df = data.copy()
        df[element_col] = pd.to_numeric(df[element_col], errors='coerce')
        flags = pd.Series([np.nan] * len(df), index=df.index)
        valid_mask = df[element_col].notna()
        flags[valid_mask] = 0

        # Ensure required columns exist
        if 'Year' not in df.columns or 'Month' not in df.columns:
            raise ValueError("DataFrame must contain 'Year' and 'Month' columns")

        # Dispatch to specific QC pipelines (monthly version)
        if element_type == 'temperature':
            flags = cls._qc_temperature_range(df, flags, element_col)
            flags = cls._qc_monthly_mean_comparison(df, flags, element_col)
            flags = cls._qc_adjacent_year_month_difference(df, flags, element_col, 20)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'pressure':
            flags = cls._qc_value_range(df, flags, element_col, 650, 1100)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
            flags = cls._qc_adjacent_year_month_difference(df, flags, element_col, 25)
        elif element_type == 'humidity':
            flags = cls._qc_humidity_range(df, flags, element_col)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'wind_direction':
            flags = cls._qc_value_range(df, flags, element_col, 0, 360)
            flags = cls._qc_consecutive_same_months(df, flags, element_col, 3)
        elif element_type == 'wind_speed':
            flags = cls._qc_value_range(df, flags, element_col, 0, 100)
            flags = cls._qc_consecutive_same_months(df, flags, element_col, 3)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'radiation':
            flags = cls._qc_radiation_range(df, flags, element_col)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'precipitation':
            flags = cls._qc_value_range(df, flags, element_col, 0, 3000)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
            flags = cls._qc_consecutive_same_months(df, flags, element_col, 3)

        return flags

    # ---------- Individual QC rules (monthly versions) ----------

    @staticmethod
    def _qc_value_range(data, flags, col, lower, upper):
        for idx in data.index:
            if pd.isna(data.loc[idx, col]):
                continue
            val = data.loc[idx, col]
            if val < lower or val > upper:
                flags.loc[idx] += 1
        return flags

    @staticmethod
    def _qc_temperature_range(data, flags, col):
        for idx in data.index:
            if pd.isna(data.loc[idx, col]):
                continue
            temp = data.loc[idx, col]
            month = data.loc[idx, 'Month']
            if temp > 60:
                flags.loc[idx] += 1
            elif month in [6, 7, 8, 9] and temp < -40:
                flags.loc[idx] += 1
            elif month not in [6, 7, 8, 9] and temp < -80:
                flags.loc[idx] += 1
        return flags

    @staticmethod
    def _qc_humidity_range(data, flags, col):
        for idx in data.index:
            if pd.isna(data.loc[idx, col]):
                continue
            val = data.loc[idx, col]
            if val < 0 or val > 100 or val == 100:
                flags.loc[idx] += 1
        return flags

    @staticmethod
    def _qc_radiation_range(data, flags, col):
        for idx in data.index:
            if pd.isna(data.loc[idx, col]):
                continue
            val = data.loc[idx, col]
            if val <= 0:
                flags.loc[idx] += 1
        return flags

    @staticmethod
    def _qc_monthly_mean_comparison(data, flags, col):
        """
        Compare each value with the historical mean of the same month across all years.
        Flag +2 if deviation > 15 (for temperature).
        """
        for month in range(1, 13):
            month_data = data[data['Month'] == month]
            if len(month_data) == 0:
                continue
            valid = month_data[col].dropna()
            if len(valid) == 0:
                continue
            month_mean = valid.mean()
            for idx in month_data.index:
                if pd.isna(data.loc[idx, col]):
                    continue
                if abs(data.loc[idx, col] - month_mean) > 15:
                    flags.loc[idx] += 2
        return flags

    @staticmethod
    def _qc_adjacent_year_month_difference(data, flags, col, threshold):
        """
        Compare the value of the same month in consecutive years.
        Flag +4 if difference > threshold.
        """
        for month in range(1, 13):
            month_data = data[data['Month'] == month].sort_values('Year')
            indices = month_data.index.tolist()
            for i in range(1, len(indices)):
                idx_curr = indices[i]
                idx_prev = indices[i-1]
                if pd.isna(data.loc[idx_curr, col]) or pd.isna(data.loc[idx_prev, col]):
                    continue
                year_curr = data.loc[idx_curr, 'Year']
                year_prev = data.loc[idx_prev, 'Year']
                if year_curr - year_prev == 1:
                    diff = abs(data.loc[idx_curr, col] - data.loc[idx_prev, col])
                    if diff > threshold:
                        flags.loc[idx_curr] += 4
        return flags

    @staticmethod
    def _qc_three_sigma_monthly(data, flags, col):
        """
        Flag +8 if value falls outside the historical same-month mean ± 3σ.
        """
        for month in range(1, 13):
            month_data = data[data['Month'] == month]
            valid = month_data[col].dropna()
            if len(valid) < 3:
                continue
            mean = valid.mean()
            std = valid.std()
            if std == 0:
                continue
            lower, upper = mean - 3*std, mean + 3*std
            for idx in month_data.index:
                if pd.isna(data.loc[idx, col]):
                    continue
                val = data.loc[idx, col]
                if val < lower or val > upper:
                    flags.loc[idx] += 8
        return flags

    @staticmethod
    def _qc_consecutive_same_months(data, flags, col, consecutive_months=3):
        """
        Flag +2 if the same value appears in consecutive months (within the same year).
        """
        for year, year_data in data.groupby('Year'):
            year_data_sorted = year_data.sort_values('Month')
            indices = year_data_sorted.index.tolist()
            i = 0
            while i < len(indices):
                idx_i = indices[i]
                if pd.isna(data.loc[idx_i, col]):
                    i += 1
                    continue
                j = i + 1
                while j < len(indices):
                    idx_j = indices[j]
                    if data.loc[idx_j, 'Month'] - data.loc[indices[j-1], 'Month'] != 1:
                        break
                    if pd.isna(data.loc[idx_j, col]) or data.loc[idx_j, col] != data.loc[idx_i, col]:
                        break
                    j += 1
                if j - i > consecutive_months:
                    for k in range(i, j):
                        flags.loc[indices[k]] += 2
                i = j
        return flags

    # ---------- Utility: decode flag value ----------

    @staticmethod
    def decode_flag(flag_value: int, element_type: str = None) -> str:
        """
        Decode the integer flag into human-readable reasons.
        """
        if flag_value == 0:
            return "Normal"

        reasons = []
        if flag_value & 1:
            reasons.append("Range violation (physical limit)")
        if flag_value & 2:
            reasons.append("Historical mean deviation or consecutive equal months")
        if flag_value & 4:
            reasons.append("Adjacent-year same-month difference too large")
        if flag_value & 8:
            reasons.append("3-sigma outlier (historical same-month)")
        return "; ".join(reasons) if reasons else "Unknown flag"