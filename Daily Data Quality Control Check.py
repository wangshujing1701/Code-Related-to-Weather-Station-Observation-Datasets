# -*- coding: utf-8 -*-
"""
Core quality control module for daily meteorological data.
Requires input DataFrame to have a 'Date' column (datetime64) and a 'Month' column (optional, falls back to 1).
"""

import pandas as pd
import numpy as np
import re


class MeteoQCCore:
    """
    Core QC algorithms for daily meteorological variables.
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
        Run all applicable QC checks for a given element type and column.

        Parameters:
            data: DataFrame with at least a 'Date' column (datetime64) and the target column.
                  'Month' is recommended but not required (falls back to 1).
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

        # Ensure Month exists for seasonal checks
        if 'Month' not in df.columns and 'Date' in df.columns:
            df['Month'] = df['Date'].dt.month

        # Dispatch to specific QC pipelines
        if element_type == 'temperature':
            flags = cls._qc_temperature_range(df, flags, element_col)
            flags = cls._qc_monthly_mean_comparison(df, flags, element_col)
            flags = cls._qc_daily_difference(df, flags, element_col, 25)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'pressure':
            flags = cls._qc_value_range(df, flags, element_col, 650, 1100)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
            flags = cls._qc_daily_difference(df, flags, element_col, 30)
        elif element_type == 'humidity':
            flags = cls._qc_humidity_range(df, flags, element_col)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'wind_direction':
            flags = cls._qc_value_range(df, flags, element_col, 0, 360)
            flags = cls._qc_consecutive_same_values(df, flags, element_col, 3)
        elif element_type == 'wind_speed':
            flags = cls._qc_value_range(df, flags, element_col, 0, 100)
            flags = cls._qc_consecutive_same_values(df, flags, element_col, 3)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'radiation':
            flags = cls._qc_radiation_range(df, flags, element_col)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)
        elif element_type == 'precipitation':
            flags = cls._qc_value_range(df, flags, element_col, 0, 3000)
            flags = cls._qc_three_sigma_monthly(df, flags, element_col)

        return flags

    # ---------- Individual QC rules (all static, flag codes additive) ----------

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
            month = data.loc[idx, 'Month'] if 'Month' in data.columns else 1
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
        # Flag +2 if deviation from monthly mean > 20
        data['_ym'] = data['Date'].dt.to_period('M')
        for period, group in data.groupby('_ym'):
            valid = group[col].dropna()
            if len(valid) == 0:
                continue
            mean_val = valid.mean()
            for idx in group.index:
                if pd.isna(data.loc[idx, col]):
                    continue
                if abs(data.loc[idx, col] - mean_val) > 20:
                    flags.loc[idx] += 2
        data.drop('_ym', axis=1, inplace=True, errors='ignore')
        return flags

    @staticmethod
    def _qc_daily_difference(data, flags, col, threshold):
        # Flag +4 if day-to-day difference exceeds threshold
        df_sorted = data.sort_values('Date')
        indices = df_sorted.index.tolist()
        for i in range(1, len(indices)):
            curr = indices[i]
            prev = indices[i-1]
            if (df_sorted.loc[curr, 'Date'] - df_sorted.loc[prev, 'Date']).days != 1:
                continue
            if pd.isna(df_sorted.loc[curr, col]) or pd.isna(df_sorted.loc[prev, col]):
                continue
            diff = abs(df_sorted.loc[curr, col] - df_sorted.loc[prev, col])
            if diff > threshold:
                flags.loc[curr] += 4
        return flags

    @staticmethod
    def _qc_three_sigma_monthly(data, flags, col):
        # Flag +8 if value outside monthly mean ± 3σ
        data['_ym'] = data['Date'].dt.to_period('M')
        for period, group in data.groupby('_ym'):
            valid = group[col].dropna()
            if len(valid) < 2:
                continue
            mean = valid.mean()
            std = valid.std()
            if std == 0:
                continue
            lower, upper = mean - 3*std, mean + 3*std
            for idx in group.index:
                if pd.isna(data.loc[idx, col]):
                    continue
                val = data.loc[idx, col]
                if val < lower or val > upper:
                    flags.loc[idx] += 8
        data.drop('_ym', axis=1, inplace=True, errors='ignore')
        return flags

    @staticmethod
    def _qc_consecutive_same_values(data, flags, col, consecutive_days):
        # Flag +2 if same value appears for more than consecutive_days
        df_sorted = data.sort_values('Date')
        indices = df_sorted.index.tolist()
        i = 0
        while i < len(indices):
            idx_i = indices[i]
            if pd.isna(df_sorted.loc[idx_i, col]):
                i += 1
                continue
            j = i + 1
            while j < len(indices):
                idx_j = indices[j]
                if (df_sorted.loc[idx_j, 'Date'] - df_sorted.loc[indices[j-1], 'Date']).days != 1:
                    break
                if pd.isna(df_sorted.loc[idx_j, col]) or df_sorted.loc[idx_j, col] != df_sorted.loc[idx_i, col]:
                    break
                j += 1
            if j - i > consecutive_days:
                for k in range(i, j):
                    flags.loc[indices[k]] += 2
            i = j
        return flags