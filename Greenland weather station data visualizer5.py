# -*- coding: utf-8 -*-
"""
Core module: Greenland weather station data visualizer.
Plots spatial distribution of variable means (1990-2025) on a Greenland map.
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader



def normalize_name(name):
    """
    Remove all brackets (full/half-width) and spaces, convert to lowercase.
    Used for both station names and variable names.
    """
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    name = re.sub(r'[（）()\[\]{}]', '', name)
    name = re.sub(r'\s+', '', name)
    return name.lower()



def detect_time_column(df):
    """
    Auto-detect time column in DataFrame.
    Priority: 'Date' column > 'Year/Month/Day' combination.

    Returns:
        str: column name if detected, otherwise None
    """
    col_lower_map = {c.lower(): c for c in df.columns}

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



def get_variable_mean(df, target_var_norm, variable_mapping):
    """
    Calculate mean of a variable by matching column name (case-insensitive, normalized).

    Args:
        df: DataFrame
        target_var_norm: Normalized variable name
        variable_mapping: Dict mapping normalized names to original names

    Returns:
        (mean_value, found_flag)
    """
    matched_col = None
    for col in df.columns:
        if normalize_name(col) == target_var_norm:
            matched_col = col
            break
    if matched_col is None:
        return np.nan, False
    series = df[matched_col]
    if series.isna().all():
        return np.nan, True
    return series.mean(skipna=True), True


def compute_station_variable_means(
    df,
    variable_names,
    time_col=None,
    year_start=1990,
    year_end=2025
):
    """
    Compute mean of each variable for a single station, filtered by time range.

    Args:
        df: DataFrame containing station data
        variable_names: List of variable names (original, for output keys)
        time_col: Column name for time (if None, no time filtering)
        year_start: Start year for filtering
        year_end: End year for filtering

    Returns:
        dict: {variable_name: mean_value}
    """
    # Build normalized mapping
    variable_mapping = {normalize_name(v): v for v in variable_names}

    # Filter by time range if time column exists
    if time_col is not None:
        df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        mask = (df[time_col] >= f'{year_start}-01-01') & (df[time_col] <= f'{year_end}-12-31')
        df_filtered = df.loc[mask].copy()
        if df_filtered.empty:
            return {var: np.nan for var in variable_names}
        df = df_filtered

    # Compute means for each variable
    result = {}
    for norm_name, original_name in variable_mapping.items():
        mean_val, found = get_variable_mean(df, norm_name, variable_mapping)
        result[original_name] = mean_val if found else np.nan
    return result



def add_greenland_boundary(ax, shapefile_path=None):
    """
    Add Greenland boundary to cartopy axes.

    Args:
        ax: Cartopy axes
        shapefile_path: Optional path to custom shapefile
    """
    if shapefile_path:
        try:
            import pathlib
            if pathlib.Path(shapefile_path).exists():
                reader = shpreader.Reader(shapefile_path)
                geometries = list(reader.geometries())
                for geom in geometries:
                    ax.add_geometries(
                        [geom],
                        crs=ccrs.PlateCarree(),
                        facecolor='none',
                        edgecolor='black',
                        lw=1.0
                    )
                return
        except Exception:
            pass

    # Fallback: Natural Earth data
    land = cfeature.NaturalEarthFeature('physical', 'land', '50m',
                                        edgecolor='black', facecolor='none')
    ax.add_feature(land, linewidth=0.8)


def plot_station_means_on_map(
    station_data,
    variable_names,
    station_info,
    shapefile_path=None,
    figsize=(26, 20),
    output_path=None,
    title="Mean values of weather variables at each station (1990-2025)"
):
    """
    Plot spatial distribution of variable means on Greenland map.

    Args:
        station_data: Dict {station_name: {var_name: mean_value}}
        variable_names: List of variables to plot
        station_info: Dict {station_name: {'lat': float, 'lon': float}}
        shapefile_path: Optional shapefile path for Greenland boundary
        figsize: Figure size
        output_path: Path to save figure (None to display only)
        title: Figure title

    Returns:
        fig, axes
    """
    # Prepare station coordinates and values
    station_names = list(station_data.keys())
    lons = [station_info[s]['lon'] for s in station_names]
    lats = [station_info[s]['lat'] for s in station_names]

    # Setup projection
    proj = ccrs.LambertConformal(
        central_longitude=-42.5,
        central_latitude=70,
        standard_parallels=(60, 70)
    )

    # Create subplots (3 rows x 4 cols)
    n_vars = len(variable_names)
    n_rows = 3
    n_cols = 4
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize,
        subplot_kw={'projection': proj}
    )
    axes = axes.flatten()

    # Setup fonts
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 12
    plt.subplots_adjust(left=0.05, right=0.92, bottom=0.05, top=0.95,
                        wspace=0.15, hspace=0.15)

    # Subplot labels
    subplot_labels = [f'({chr(97+i)})' for i in range(n_vars)]

    for idx, var in enumerate(variable_names):
        ax = axes[idx]
        ax.set_extent([-65, -20, 58, 85], crs=ccrs.PlateCarree())

        # Add map features
        add_greenland_boundary(ax, shapefile_path)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='gray')
        ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5, edgecolor='gray')

        # Extract valid data
        var_means = [station_data[s].get(var, np.nan) for s in station_names]
        valid_mask = [not np.isnan(v) for v in var_means]
        valid_lons = [lons[i] for i, m in enumerate(valid_mask) if m]
        valid_lats = [lats[i] for i, m in enumerate(valid_mask) if m]
        valid_values = [var_means[i] for i, m in enumerate(valid_mask) if m]

        if valid_values:
            # Create color mapping
            vmin, vmax = min(valid_values), max(valid_values)
            if vmin == vmax:
                norm = mcolors.Normalize(vmin=vmin, vmax=vmax + 1e-6)
            else:
                norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            cmap = cm.plasma

            # Scatter plot
            sc = ax.scatter(
                valid_lons, valid_lats,
                c=valid_values,
                cmap=cmap, norm=norm,
                s=30, edgecolor='black', linewidth=0.5,
                transform=ccrs.PlateCarree(), zorder=5
            )

            # Colorbar
            cbar = fig.colorbar(sc, ax=ax, orientation='vertical',
                                pad=0.05, aspect=20, shrink=0.7)
            cbar.set_label(var, fontsize=10)
            cbar.ax.tick_params(labelsize=8)
        else:
            ax.text(0.5, 0.5, f'No valid data for\n{var}',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=12, color='red')

        # Subplot label
        ax.text(0.02, 0.98, subplot_labels[idx], transform=ax.transAxes,
                ha='left', va='top', fontsize=14, fontweight='bold', color='black')

    # Add title
    plt.suptitle(title, fontsize=16, y=0.98)

    # Save or show
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {output_path}")

    return fig, axes