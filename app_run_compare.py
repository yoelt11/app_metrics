"""
Gradio app for comparing and visualizing curve data.
Step 1: Upload files
Step 2: Organize files into groups by assigning each file to a group
Step 3: Visualize grouped curves with mean/std or single curves
Step 4: Table visualization with mean ± std
"""
import warnings
import sys
import os

# Suppress warnings from dependencies - must be done before any imports
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=ResourceWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Suppress specific Gradio/websockets warnings
if not sys.warnoptions:
    warnings.simplefilter("ignore")
    os.environ['PYTHONWARNINGS'] = 'ignore'

# Suppress asyncio ResourceWarnings more aggressively
import logging
logging.getLogger('asyncio').setLevel(logging.ERROR)

# Override showwarning to filter specific messages
_original_showwarning = warnings.showwarning
def filtered_showwarning(message, category, filename, lineno, file=None, line=None):
    """Filter out specific warning messages before displaying."""
    msg_str = str(message)
    # Skip asyncio event loop warnings
    if 'unclosed event loop' in msg_str:
        return
    # Skip websockets deprecation warnings
    if 'websockets' in msg_str.lower() and 'deprecated' in msg_str.lower():
        return
    # Skip Gradio HTTP_422 deprecation warnings
    if 'HTTP_422_UNPROCESSABLE_ENTITY' in msg_str and 'deprecated' in msg_str.lower():
        return
    # Skip Gradio routes deprecation warnings
    if 'gradio/routes' in str(filename).lower() and 'deprecated' in msg_str.lower():
        return
    # Show other warnings normally
    _original_showwarning(message, category, filename, lineno, file, line)

warnings.showwarning = filtered_showwarning

import gradio as gr
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from pypalettes import load_cmap
from metrics_structures import RunData

# Suppress matplotlib warnings about too many open figures
matplotlib.rcParams['figure.max_open_warning'] = 0

def load_curve(file_path, x_axis="epochs", y_axis="loss"):
    """
    Load curve data from RunData pickle file.
    x_axis: "epochs" or "time" - selects the x-axis data
    y_axis: "loss", "l2error", or "rl2error" - selects the y-axis data
    """
    try:
        # Load RunData object from pickle file
        run_data = RunData.load(file_path)
        
        # Extract x-axis data
        if x_axis == "epochs":
            x = np.array(run_data.epochs) if hasattr(run_data, 'epochs') and run_data.epochs is not None else None
        elif x_axis == "time":
            # RunData doesn't have a 'time' attribute, so use epochs as fallback
            # If you need time-based plotting, you could use wall_time or compute from metadata
            if hasattr(run_data, 'epochs') and run_data.epochs is not None:
                x = np.array(run_data.epochs)  # Fallback to epochs
            else:
                x = None
        else:
            x = None
        
        # Extract y-axis data
        if y_axis == "loss":
            # Prefer train_loss, fallback to val_loss if train_loss not available
            if hasattr(run_data, 'train_loss') and run_data.train_loss is not None:
                y = np.array(run_data.train_loss)
            elif hasattr(run_data, 'val_loss') and run_data.val_loss is not None:
                y = np.array(run_data.val_loss)
            else:
                y = None
        elif y_axis == "l2error":
            # Prefer l2_error, fallback to rl2_error if l2_error not available
            if hasattr(run_data, 'l2_error') and run_data.l2_error is not None:
                y = np.array(run_data.l2_error)
            elif hasattr(run_data, 'rl2_error') and run_data.rl2_error is not None:
                y = np.array(run_data.rl2_error)
            else:
                y = None
        elif y_axis == "rl2error":
            # Use rl2_error directly
            if hasattr(run_data, 'rl2_error') and run_data.rl2_error is not None:
                y = np.array(run_data.rl2_error)
            else:
                y = None
        else:
            y = None
        
        if x is None or y is None:
            raise ValueError(f"Could not extract {x_axis}/{y_axis} from RunData object")
        
        # Convert to 1D arrays if needed
        x = np.atleast_1d(x).flatten()
        y = np.atleast_1d(y).flatten()
        
        # Ensure x and y have the same length
        min_len = min(len(x), len(y))
        if min_len == 0:
            raise ValueError(f"Empty arrays for {x_axis}/{y_axis}")
        
        x = x[:min_len]
        y = y[:min_len]
        
        return x, y
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        import traceback
        traceback.print_exc()
        return None, None

# Removed get_column_mapping - no longer needed with RunData objects
# RunData objects have direct attributes for epochs, train_loss, l2_error, etc.

def extract_model_name_from_filename(filename):
    """
    Extract model name from filename following pattern: {model_name}_id.pkl
    Returns the model_name if pattern matches, otherwise returns empty string.
    """
    if not filename:
        return ""
    
    # Remove .pkl extension
    name_without_ext = filename.replace('.pkl', '')
    
    # Check if there's an underscore (pattern: model_name_id)
    if '_' in name_without_ext:
        # Split by underscore and take everything except the last part (which is the id)
        parts = name_without_ext.split('_')
        if len(parts) >= 2:
            # Join all parts except the last one as the model name
            # This handles cases like "model_name_v2_123" -> "model_name_v2"
            model_name = '_'.join(parts[:-1])
            return model_name
    
    # If pattern doesn't match, return empty string
    return ""

def create_file_group_table(files):
    """Create a table for assigning files to groups (list of lists format for Gradio)."""
    if not files:
        return []
    
    data = []
    for i, file in enumerate(files):
        if file is not None:
            filename = Path(file.name).name
            # Infer group name from filename pattern: {model_name}_id.pkl
            group_name = extract_model_name_from_filename(filename)
            data.append([filename, group_name])
    
    return data

def get_colors_from_scheme(scheme_name, num_colors, color_offset=0):
    """
    Get colors based on the selected color scheme with an optional offset.
    color_offset: shifts the starting position in the colormap (0-100, cycles through colormap)
    """
    # Number of steps to cycle through the colormap
    max_offset_steps = 20  # Number of different color combinations to cycle through
    
    # Normalize offset to 0-1 range for colormap sampling
    # Each offset step moves us through the colormap
    offset_normalized = (color_offset % max_offset_steps) / max_offset_steps
    
    # Generate colors by sampling different parts of the colormap
    if scheme_name == "Acanthurus_sohal":
        try:
            cmap = load_cmap("Acanthurus_sohal")
            # Sample colors from different parts of the colormap based on offset
            start = offset_normalized
            end = start + (num_colors * 0.1)  # Use a portion of the colormap
            if end > 1.0:
                end = 1.0
                start = 1.0 - (num_colors * 0.1)
            color_positions = np.linspace(start, end, num_colors)
            return [cmap(pos) for pos in color_positions]
        except Exception as e:
            print(f"Warning: Could not load Acanthurus_sohal colormap: {e}")
            start = offset_normalized
            end = min(start + 0.5, 1.0)
            color_positions = np.linspace(start, end, num_colors)
            return [plt.cm.Oranges(pos) for pos in color_positions]
    elif scheme_name == "Badlands":
        try:
            cmap = load_cmap("Badlands")
            start = offset_normalized
            end = start + (num_colors * 0.1)
            if end > 1.0:
                end = 1.0
                start = 1.0 - (num_colors * 0.1)
            color_positions = np.linspace(start, end, num_colors)
            return [cmap(pos) for pos in color_positions]
        except Exception as e:
            print(f"Warning: Could not load Badlands colormap: {e}")
            start = offset_normalized
            end = min(start + 0.5, 1.0)
            color_positions = np.linspace(start, end, num_colors)
            return [plt.cm.Oranges(pos) for pos in color_positions]
    elif scheme_name == "Tab10":
        # Tab10 is discrete, so we cycle through the available colors
        num_available = 10
        start_idx = int(offset_normalized * num_available) % num_available
        colors = []
        for i in range(num_colors):
            idx = (start_idx + i) % num_available
            colors.append(plt.cm.tab10(idx / (num_available - 1)))
        return colors
    elif scheme_name == "Set2":
        num_available = 8
        start_idx = int(offset_normalized * num_available) % num_available
        colors = []
        for i in range(num_colors):
            idx = (start_idx + i) % num_available
            colors.append(plt.cm.Set2(idx / (num_available - 1)))
        return colors
    elif scheme_name == "Dark2":
        num_available = 8
        start_idx = int(offset_normalized * num_available) % num_available
        colors = []
        for i in range(num_colors):
            idx = (start_idx + i) % num_available
            colors.append(plt.cm.Dark2(idx / (num_available - 1)))
        return colors
    elif scheme_name == "Viridis":
        start = offset_normalized
        end = min(start + 0.6, 1.0)
        color_positions = np.linspace(start, end, num_colors)
        return [plt.cm.viridis(pos) for pos in color_positions]
    elif scheme_name == "Plasma":
        start = offset_normalized
        end = min(start + 0.6, 1.0)
        color_positions = np.linspace(start, end, num_colors)
        return [plt.cm.plasma(pos) for pos in color_positions]
    else:
        # Default fallback
        num_available = 10
        start_idx = int(offset_normalized * num_available) % num_available
        colors = []
        for i in range(num_colors):
            idx = (start_idx + i) % num_available
            colors.append(plt.cm.tab10(idx / (num_available - 1)))
        return colors

def plot_grouped_curves(files, group_table, x_axis="epochs", y_axis="loss", title="Curve Comparison", color_scheme="Acanthurus_sohal", color_offset=0, save_path=None, format="png"):
    """
    Plot curves based on group assignments from the table.
    group_table can be a list of lists or a pandas DataFrame.
    Creates publication-quality plots suitable for NeurIPS.
    """
    if not files:
        return None
    
    # Handle pandas DataFrame or list of lists
    try:
        import pandas as pd
        if isinstance(group_table, pd.DataFrame):
            if group_table.empty:
                return None
            table_data = group_table.values.tolist()
        else:
            if not group_table or len(group_table) == 0:
                return None
            table_data = group_table
    except (ImportError, AttributeError):
        # If pandas not available or not a DataFrame
        if not group_table or len(group_table) == 0:
            return None
        table_data = group_table
    
    # Build groups dictionary from table
    groups = {}
    for idx, row in enumerate(table_data):
        if idx >= len(files) or files[idx] is None:
            continue
        
        if len(row) < 2:
            continue
        
        group_name = str(row[1]).strip() if row[1] else ""
        if not group_name:
            continue
        
        if group_name not in groups:
            groups[group_name] = []
        groups[group_name].append(files[idx].name)
    
    if not groups:
        return None
    
    # Create publication-quality figure
    # NeurIPS style: clean, professional, high-quality
    plt.rcParams.update({
        'font.size': 11,
        'font.family': 'serif',
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'axes.linewidth': 1.0,
        'grid.linewidth': 0.5,
        'lines.linewidth': 2.0,
        'patch.linewidth': 0.5,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.5,
        'ytick.minor.width': 0.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    
    fig, ax = plt.subplots(figsize=(6, 4.5))  # Publication-friendly aspect ratio
    
    # Get colors based on the selected color scheme with offset
    colors = get_colors_from_scheme(color_scheme, len(groups), color_offset)
    for idx, (group_name, file_paths) in enumerate(groups.items()):
        curves_x = []
        curves_y = []
        
        # Load all curves in this group
        for file_path in file_paths:
            try:
                x, y = load_curve(file_path, x_axis, y_axis)
                if x is not None and y is not None and len(x) > 0 and len(y) > 0:
                    curves_x.append(x)
                    curves_y.append(y)
            except Exception as e:
                print(f"Warning: Failed to load curve from {file_path}: {e}")
                continue
        
        if not curves_x:
            print(f"Warning: No valid curves loaded for group {group_name}")
            continue
        
        # Check if all curves have the same x values
        x_ref = curves_x[0]
        same_x = all(np.allclose(x, x_ref, rtol=1e-5) for x in curves_x)
        
        if len(curves_y) == 1:
            # Single curve - just plot it
            # For single points, use markers; for multiple points, use line
            if len(curves_x[0]) == 1:
                ax.plot(curves_x[0], curves_y[0], 'o', 
                       label=group_name, color=colors[idx], markersize=8, linewidth=2)
            else:
                ax.plot(curves_x[0], curves_y[0], 
                       label=group_name, color=colors[idx], linewidth=2)
        else:
            # Multiple curves - plot mean and std
            if same_x:
                # All curves have same x values
                y_array = np.array(curves_y)
                y_mean = np.mean(y_array, axis=0)
                y_std = np.std(y_array, axis=0)
                
                ax.plot(x_ref, y_mean, 
                       label=group_name, 
                       color=colors[idx], linewidth=2)
                ax.fill_between(x_ref, 
                              y_mean - y_std, 
                              y_mean + y_std,
                              alpha=0.2, 
                              color=colors[idx],
                              label='_nolegend_')
            else:
                # Different x values - interpolate to common grid
                # Find common x range
                x_min = min(x.min() for x in curves_x)
                x_max = max(x.max() for x in curves_x)
                x_common = np.linspace(x_min, x_max, 200)
                
                # Interpolate all curves to common grid
                y_interp = []
                for x, y in zip(curves_x, curves_y):
                    y_interp.append(np.interp(x_common, x, y))
                
                y_array = np.array(y_interp)
                y_mean = np.mean(y_array, axis=0)
                y_std = np.std(y_array, axis=0)
                
                ax.plot(x_common, y_mean, 
                       label=group_name, 
                       color=colors[idx], linewidth=2)
                ax.fill_between(x_common, 
                              y_mean - y_std, 
                              y_mean + y_std,
                              alpha=0.2, 
                              color=colors[idx],
                              label='_nolegend_')
    
    # Check if we actually plotted anything
    if len(ax.lines) == 0 and len(ax.collections) == 0:
        # No data was plotted - return None to show error
        plt.close(fig)
        return None
    
    # Publication-quality styling
    ax.set_xlabel(x_axis.capitalize(), fontweight='medium')
    ax.set_ylabel(y_axis.capitalize(), fontweight='medium')
    if title:
        ax.set_title(title, fontweight='medium', fontsize=13)
    ax.legend(loc="best", frameon=True, fancybox=False, shadow=False, 
              edgecolor='0.8', framealpha=0.9)
    # Gray grid with alpha
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    
    # Ensure axes are visible even for single points
    # Auto-scale to show the data
    ax.relim()
    ax.autoscale()
    
    # Tight layout for publication
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        if format == "png":
            fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
        elif format == "pdf":
            fig.savefig(save_path, format='pdf', bbox_inches='tight',
                       facecolor='white', edgecolor='none')
        elif format == "svg":
            fig.savefig(save_path, format='svg', bbox_inches='tight',
                       facecolor='white', edgecolor='none')
        plt.close(fig)
        return save_path
    
    # For Gradio, we return the figure but don't close it (Gradio handles it)
    # However, we should set matplotlib to not warn about open figures
    return fig

def create_statistics_table(files, group_table, x_axis="epochs", y_axis="loss"):
    """
    Create a table showing mean ± std for each group.
    Data is divided into 5 fixed segments, each shown as a column.
    """
    if not files:
        return []
    
    # Handle pandas DataFrame or list of lists
    try:
        import pandas as pd
        if isinstance(group_table, pd.DataFrame):
            if group_table.empty:
                return []
            table_data = group_table.values.tolist()
        else:
            if not group_table or len(group_table) == 0:
                return []
            table_data = group_table
    except (ImportError, AttributeError):
        if not group_table or len(group_table) == 0:
            return []
        table_data = group_table
    
    # Build groups dictionary from table
    groups = {}
    for idx, row in enumerate(table_data):
        if idx >= len(files) or files[idx] is None:
            continue
        
        if len(row) < 2:
            continue
        
        group_name = str(row[1]).strip() if row[1] else ""
        if not group_name:
            continue
        
        if group_name not in groups:
            groups[group_name] = []
        groups[group_name].append(files[idx].name)
    
    if not groups:
        return []
    
    # Load all curves and compute statistics
    group_stats = {}
    group_epoch_ranges = {}  # Store epoch ranges for each group
    
    for group_name, file_paths in groups.items():
        curves_x = []
        curves_y = []
        
        # Load all curves in this group (we need x for epoch ranges)
        for file_path in file_paths:
            try:
                x, y = load_curve(file_path, x_axis, y_axis)
                if x is not None and y is not None and len(y) > 0:
                    curves_x.append(x)
                    curves_y.append(y)
            except Exception as e:
                print(f"Warning: Failed to load curve from {file_path}: {e}")
                continue
        
        if not curves_y:
            continue
        
        # Align curves to same length (use minimum length)
        min_len = min(len(y) for y in curves_y)
        curves_x_aligned = [x[:min_len] for x in curves_x]
        curves_y_aligned = [y[:min_len] for y in curves_y]
        
        # Get epoch ranges from the first curve (they should all have the same epochs after alignment)
        x_ref = curves_x_aligned[0] if curves_x_aligned else None
        
        # Compute mean and std
        y_array = np.array(curves_y_aligned)
        y_mean = np.mean(y_array, axis=0)
        y_std = np.std(y_array, axis=0)
        
        # Fixed 5 segments
        n = len(y_mean)
        n_cols = 5
        
        # Handle case where we have fewer data points than segments
        if n == 0:
            continue
        
        segments = []
        epoch_ranges = []
        
        if n < n_cols:
            # If we have fewer points than segments, show actual data in available segments
            # and N/A for segments without data
            
            # Show the actual data in the first segment(s)
            for i in range(n):
                if x_ref is not None and len(x_ref) > i:
                    epoch_val = int(x_ref[i]) if x_axis == "epochs" else x_ref[i]
                    epoch_ranges.append(f"Epoch {epoch_val}")
                else:
                    epoch_ranges.append(f"Point {i+1}")
                # For single point, std might be 0, show the actual value
                segments.append(f"{y_mean[i]:.4f} ± {y_std[i]:.4f}")
            
            # Fill remaining segments with N/A
            for i in range(n, n_cols):
                epoch_ranges.append("N/A")
                segments.append("N/A")
        else:
            # Split data into 5 segments
            segment_size = n // n_cols
            for i in range(n_cols):
                start_idx = i * segment_size
                end_idx = (i + 1) * segment_size if i < n_cols - 1 else n
                
                # Get epoch range for this segment
                if x_ref is not None and len(x_ref) > 0:
                    start_epoch = int(x_ref[start_idx]) if x_axis == "epochs" else x_ref[start_idx]
                    end_epoch = int(x_ref[end_idx - 1]) if x_axis == "epochs" else x_ref[end_idx - 1]
                    if start_epoch == end_epoch:
                        epoch_ranges.append(f"Epoch {start_epoch}")
                    else:
                        epoch_ranges.append(f"Epochs {start_epoch}-{end_epoch}")
                else:
                    epoch_ranges.append(f"Segment {i+1}")
                
                if start_idx < end_idx:
                    segment_mean = np.mean(y_mean[start_idx:end_idx])
                    segment_std = np.mean(y_std[start_idx:end_idx])
                    segments.append(f"{segment_mean:.4f} ± {segment_std:.4f}")
                else:
                    # Empty segment
                    segments.append("N/A")
        
        group_stats[group_name] = segments
        group_epoch_ranges[group_name] = epoch_ranges
    
    if not group_stats:
        return []
    
    # Create table data
    # Fixed 5 columns
    max_cols = 5
    
    # Create headers with epoch range information
    # Use the first group's epoch ranges for headers (they should be similar)
    first_group = sorted(group_stats.keys())[0] if group_stats else None
    if first_group and first_group in group_epoch_ranges:
        epoch_ranges = group_epoch_ranges[first_group]
        headers = ["Group"] + [f"Segment {i+1}\n({epoch_ranges[i]})" if epoch_ranges[i] != "N/A" else f"Segment {i+1}\n(N/A)" for i in range(max_cols)]
    else:
        headers = ["Group"] + [f"Segment {i+1}" for i in range(max_cols)]
    
    # Create rows
    table_data = []
    for group_name in sorted(group_stats.keys()):
        segments = group_stats[group_name]
        row = [group_name] + segments
        # Pad with empty strings if needed (should be exactly 5 segments)
        while len(row) < len(headers):
            row.append("")
        table_data.append(row)
    
    return table_data

def plot_candle_chart(files, group_table, time_metric="wall_time", title="Candle Plot", color_scheme="Acanthurus_sohal", color_offset=0):
    """
    Create a candle plot comparing groups by wall_time or it_per_sec.
    X-axis: Group names (categorical)
    Y-axis: wall_time or it_per_sec (continuous)
    Each group is represented as a candle showing min, max, mean, and std of time values.
    """
    if not files:
        return None
    
    # Handle pandas DataFrame or list of lists
    try:
        import pandas as pd
        if isinstance(group_table, pd.DataFrame):
            if group_table.empty:
                return None
            table_data = group_table.values.tolist()
        else:
            if not group_table or len(group_table) == 0:
                return None
            table_data = group_table
    except (ImportError, AttributeError):
        if not group_table or len(group_table) == 0:
            return None
        table_data = group_table
    
    # Build groups dictionary from table
    groups = {}
    for idx, row in enumerate(table_data):
        if idx >= len(files) or files[idx] is None:
            continue
        
        if len(row) < 2:
            continue
        
        group_name = str(row[1]).strip() if row[1] else ""
        if not group_name:
            continue
        
        if group_name not in groups:
            groups[group_name] = []
        groups[group_name].append(files[idx].name)
    
    if not groups:
        return None
    
    # Load data for each group
    group_data = {}
    for group_name, file_paths in groups.items():
        time_values = []  # wall_time or it_per_sec values for this group
        
        for file_path in file_paths:
            try:
                run_data = RunData.load(file_path)
                
                # Get time metric value (wall_time or it_per_sec)
                if time_metric == "wall_time":
                    time_val = run_data.wall_time if hasattr(run_data, 'wall_time') and run_data.wall_time is not None else None
                elif time_metric == "it_per_sec":
                    time_val = run_data.it_per_sec if hasattr(run_data, 'it_per_sec') and run_data.it_per_sec is not None else None
                else:
                    time_val = None
                
                if time_val is not None and time_val > 0:
                    time_values.append(time_val)
                    
            except Exception as e:
                print(f"Warning: Failed to load {file_path}: {e}")
                continue
        
        if len(time_values) > 0:
            group_data[group_name] = np.array(time_values)
    
    if not group_data:
        # No valid data found - return None to show error message
        return None
    
    # Verify we have at least one group with data
    valid_groups = {k: v for k, v in group_data.items() if len(v) > 0}
    if not valid_groups:
        return None
    
    group_data = valid_groups
    
    # Create publication-quality figure
    plt.rcParams.update({
        'font.size': 11,
        'font.family': 'serif',
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'axes.linewidth': 1.0,
        'grid.linewidth': 0.5,
        'lines.linewidth': 2.0,
        'patch.linewidth': 0.5,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.5,
        'ytick.minor.width': 0.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot candles for each group
    group_names = sorted(group_data.keys())
    
    if len(group_names) == 0:
        return None
    
    # Get colors after we know how many groups we have
    colors = get_colors_from_scheme(color_scheme, len(group_names), color_offset)
    
    # Use categorical x-axis (group names)
    x_positions = np.arange(len(group_names))
    width = 0.6
    
    # Collect all time values for y-axis scaling
    all_time_values = []
    for name in group_names:
        all_time_values.extend(group_data[name].tolist())
    
    for idx, group_name in enumerate(group_names):
        time_vals = group_data[group_name]  # time values for this group
        
        # Compute statistics for time values
        time_mean = np.mean(time_vals)
        time_std = np.std(time_vals)
        time_min = np.min(time_vals)
        time_max = np.max(time_vals)
        
        # X position for this group
        x_pos = x_positions[idx]
        
        # Draw candle: box for mean ± std, whiskers for min-max
        # Box (mean ± std)
        box_bottom = time_mean - time_std
        box_top = time_mean + time_std
        box_height = 2 * time_std if time_std > 0 else abs(time_mean * 0.01) if time_mean != 0 else 0.01
        
        # Draw the box
        rect = plt.Rectangle((x_pos - width/2, box_bottom), width, box_height,
                           facecolor=colors[idx], edgecolor='black', linewidth=1.5, alpha=0.7)
        ax.add_patch(rect)
        
        # Draw mean line
        ax.plot([x_pos - width/2, x_pos + width/2], [time_mean, time_mean], 
               'k-', linewidth=2, label=group_name if idx < 15 else "")
        
        # Draw whiskers (min-max)
        ax.plot([x_pos, x_pos], [time_min, box_bottom], 'k-', linewidth=1.5)
        ax.plot([x_pos, x_pos], [box_top, time_max], 'k-', linewidth=1.5)
        ax.plot([x_pos - width/4, x_pos + width/4], [time_min, time_min], 'k-', linewidth=1.5)
        ax.plot([x_pos - width/4, x_pos + width/4], [time_max, time_max], 'k-', linewidth=1.5)
    
    # Styling
    ax.set_xlabel("Group", fontweight='medium')
    ax.set_ylabel(time_metric.replace('_', ' ').title(), fontweight='medium')
    if title:
        ax.set_title(title, fontweight='medium', fontsize=13)
    
    # Set x-axis to show group names
    ax.set_xticks(x_positions)
    ax.set_xticklabels(group_names, rotation=45, ha='right')
    
    # Set y-axis limits based on all time values
    if len(all_time_values) > 0:
        y_min, y_max = min(all_time_values), max(all_time_values)
        y_range = y_max - y_min if y_max > y_min else y_max * 0.1 if y_max > 0 else 1.0
        ax.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
    
    # Add legend with group names (optional, since x-axis already shows them)
    # ax.legend(loc="best", frameon=True, fancybox=False, shadow=False, 
    #           edgecolor='0.8', framealpha=0.9, fontsize=9)
    
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    # Ensure the figure is valid before returning
    if fig is None or ax is None:
        return None
    
    # For Gradio, we return the figure but don't close it (Gradio handles it)
    return fig

# Create Gradio interface
with gr.Blocks(title="Curve Comparison App") as app:
    gr.Markdown("# Curve Comparison App")
    gr.Markdown("**Step 1:** Upload curve files (RunData pickle files)")
    gr.Markdown("**Step 2:** Organize files into groups by editing the table below")
    gr.Markdown("**Step 3:** View the visualization")
    
    # Store uploaded files in state
    uploaded_files = gr.State(value=[])
    
    with gr.Tab("Options"):
        gr.Markdown("### Plot Configuration")
        gr.Markdown("Configure plot settings including axes and title.")
        gr.Markdown("**Note:** X-axis selects epochs or time from RunData. Y-axis selects loss (train_loss) or l2error (l2_error) from RunData.")
        
        plot_title = gr.Textbox(
            label="Plot Title",
            value="Curve Comparison",
            placeholder="Enter plot title...",
            info="Title to display on the plot"
        )
        
        x_axis_dropdown = gr.Radio(
            choices=["epochs", "time"],
            value="epochs",
            label="X-Axis",
            info="Select the column to use for the x-axis"
        )
        
        y_axis_dropdown = gr.Radio(
            choices=["loss", "l2error", "rl2error"],
            value="loss",
            label="Y-Axis",
            info="Select the column to use for the y-axis"
        )
        
        gr.Markdown("### Candle Plot Configuration")
        candle_x_axis = gr.Radio(
            choices=["wall_time", "it_per_sec"],
            value="wall_time",
            label="Candle Plot Y-Axis",
            info="Select wall_time or it_per_sec to compare groups. X-axis shows group names."
        )
    
    with gr.Tab("Step 1: Upload Files"):
        gr.Markdown("### Upload your curve files")
        file_input = gr.File(
            file_count="multiple",
            label="Upload Curve Files",
            file_types=[".pkl"]
        )
        file_list_display = gr.Textbox(
            label="Uploaded Files",
            lines=10,
            interactive=False
        )
    
    with gr.Tab("Step 2: Organize Groups"):
        gr.Markdown("### Organize files into groups")
        gr.Markdown("Edit the 'Group' column to assign files to groups. Files with the same group name will be grouped together.")
        gr.Markdown("**Tip:** Use descriptive group names like 'PINN', 'VID', 'Baseline', etc.")
        
        group_table = gr.Dataframe(
            headers=["File", "Group"],
            datatype=["str", "str"],
            label="File to Group Assignment",
            interactive=True,
            wrap=True
        )
    
    with gr.Tab("Step 3: Visualize"):
        gr.Markdown("### View your grouped curves")
        gr.Markdown("The visualization updates automatically when you change group assignments.")
        gr.Markdown("**Publication Quality:** Plots are optimized for NeurIPS-style publications.")
        
        plot_output = gr.Plot(label="Curve Visualization")
        
        with gr.Row():
            color_scheme_dropdown = gr.Dropdown(
                choices=["Acanthurus_sohal", "Badlands", "Tab10", "Set2", "Dark2", "Viridis", "Plasma"],
                value="Acanthurus_sohal",
                label="Color Scheme",
                info="Select the color scheme to use"
            )
            color_offset_state = gr.State(value=0)
            cycle_colors_btn = gr.Button("Cycle Colors", variant="primary")
        
        with gr.Row():
            btn_png = gr.Button("Download as PNG (300 DPI)", variant="secondary")
            btn_pdf = gr.Button("Download as PDF", variant="secondary")
            btn_svg = gr.Button("Download as SVG", variant="secondary")
        
        # File outputs for downloads (hidden but functional)
        with gr.Column(visible=False):
            download_png = gr.File()
            download_pdf = gr.File()
            download_svg = gr.File()
    
    with gr.Tab("Step 4: Table View"):
        gr.Markdown("### Statistics Table")
        gr.Markdown("View mean ± std for each group. Data is divided into 5 fixed segments.")
        
        stats_table = gr.Dataframe(
            headers=["Group", "Segment 1"],
            label="Group Statistics (Mean ± Std)",
            interactive=False,
            wrap=True
        )
    
    with gr.Tab("Step 5: Candle Plot"):
        gr.Markdown("### Candle Plot Visualization")
        gr.Markdown("Compare groups by wall_time or it_per_sec.")
        gr.Markdown("X-axis: Group names | Y-axis: wall_time or it_per_sec")
        gr.Markdown("Each candle shows: box = mean ± std, whiskers = min-max, dots = individual runs.")
        
        candle_plot_output = gr.Plot(label="Candle Plot Visualization")
    
    # Define handlers after all components are created
    def handle_file_upload(new_files, existing_files):
        """Handle file uploads - append new files to existing ones."""
        if not new_files:
            # If no new files, return existing state
            if existing_files:
                file_list = "\n".join([f"{i}: {Path(f.name).name}" for i, f in enumerate(existing_files) if f])
                table = create_file_group_table(existing_files)
                return existing_files, file_list, table
            return [], "No files uploaded yet.", []
        
        # Combine existing and new files, avoiding duplicates
        all_files = list(existing_files) if existing_files else []
        existing_paths = {Path(f.name).name for f in all_files}
        
        for new_file in new_files:
            if new_file is not None:
                new_path = Path(new_file.name).name
                if new_path not in existing_paths:
                    all_files.append(new_file)
                    existing_paths.add(new_path)
        
        if all_files:
            table = create_file_group_table(all_files)
            file_list = "\n".join([f"{i}: {Path(f.name).name}" for i, f in enumerate(all_files) if f])
            return all_files, file_list, table
        return [], "No files uploaded yet.", []
    
    file_input.change(
        fn=handle_file_upload,
        inputs=[file_input, uploaded_files],
        outputs=[uploaded_files, file_list_display, group_table]
    )
    
    # Update table when files are uploaded (preserve existing group assignments)
    def update_table_preserving_groups(files, current_table):
        """Update table with new files while preserving existing group assignments."""
        if not files:
            return []
        
        # Get existing group assignments
        existing_groups = {}
        try:
            import pandas as pd
            if isinstance(current_table, pd.DataFrame) and not current_table.empty:
                for idx, row in current_table.iterrows():
                    if idx < len(files) and len(row) >= 2:
                        filename = str(row.iloc[0])
                        group = str(row.iloc[1]).strip() if row.iloc[1] else ""
                        if group:
                            existing_groups[filename] = group
        except (ImportError, AttributeError):
            if current_table and isinstance(current_table, list):
                for idx, row in enumerate(current_table):
                    if idx < len(files) and len(row) >= 2:
                        filename = str(row[0])
                        group = str(row[1]).strip() if row[1] else ""
                        if group:
                            existing_groups[filename] = group
        
        # Create new table with preserved groups
        data = []
        for i, file in enumerate(files):
            if file is not None:
                filename = Path(file.name).name
                # If group already exists, use it; otherwise infer from filename
                group = existing_groups.get(filename, "")
                if not group:
                    # Try to infer group name from filename pattern
                    group = extract_model_name_from_filename(filename)
                data.append([filename, group])
        
        return data
    
    uploaded_files.change(
        fn=update_table_preserving_groups,
        inputs=[uploaded_files, group_table],
        outputs=[group_table]
    )
    
    def cycle_colors(current_offset):
        """Cycle colors within the current scheme by incrementing offset."""
        return (current_offset + 1) % 10  # Cycle through 10 different offsets
    
    def update_plot(files, table, x_axis, y_axis, title, color_scheme, color_offset):
        return plot_grouped_curves(files, table, x_axis, y_axis, title, color_scheme, color_offset)
    
    def download_plot(files, table, x_axis, y_axis, title, color_scheme, color_offset, format_type):
        """Generate and save plot in specified format."""
        import tempfile
        import os
        
        # Check if files is empty
        if not files or len(files) == 0:
            gr.Warning("No files uploaded. Please upload files first.")
            return None
        
        # Check if table is empty (handle both DataFrame and list)
        try:
            import pandas as pd
            if isinstance(table, pd.DataFrame):
                if table.empty:
                    gr.Warning("No groups assigned. Please assign files to groups first.")
                    return None
            else:
                if not table or len(table) == 0:
                    gr.Warning("No groups assigned. Please assign files to groups first.")
                    return None
        except (ImportError, AttributeError):
            if not table or len(table) == 0:
                gr.Warning("No groups assigned. Please assign files to groups first.")
                return None
        
        # Create temporary file with a meaningful name
        suffix = f".{format_type}"
        # Use a more descriptive filename
        filename = f"plot_{format_type}_{int(__import__('time').time())}{suffix}"
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, filename)
        
        # Generate and save plot (this creates a new figure for saving)
        try:
            saved_path = plot_grouped_curves(files, table, x_axis, y_axis, title, color_scheme, color_offset,
                                           save_path=temp_path, format=format_type)
            if saved_path and os.path.exists(saved_path):
                return saved_path
            else:
                gr.Warning(f"Failed to generate plot file.")
                return None
        except Exception as e:
            print(f"Error saving plot: {e}")
            import traceback
            traceback.print_exc()
            gr.Warning(f"Error generating plot: {str(e)}")
            return None
    
    def update_stats_table(files, table, x_axis, y_axis):
        table_data = create_statistics_table(files, table, x_axis, y_axis)
        if not table_data:
            return gr.update(value=[], headers=["Group"])
        
        # Count max columns to create proper headers
        max_cols = max(len(row) for row in table_data) if table_data else 1
        headers = ["Group"] + [f"Segment {i+1}" for i in range(max_cols - 1)]
        
        return gr.update(value=table_data, headers=headers)
    
    def update_candle_plot(files, table, candle_x_axis, color_scheme, color_offset):
        # Candle plot: x-axis = groups, y-axis = wall_time or it_per_sec
        try:
            result = plot_candle_chart(files, table, candle_x_axis, "Candle Plot", color_scheme, color_offset)
            if result is None:
                # Return a blank figure if no data
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.text(0.5, 0.5, 'No data available for candle plot', 
                       ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_xlabel("Group", fontweight='medium')
                ax.set_ylabel(candle_x_axis.replace('_', ' ').title(), fontweight='medium')
                plt.tight_layout()
                return fig
            return result
        except Exception as e:
            print(f"Error updating candle plot: {e}")
            import traceback
            traceback.print_exc()
            # Return a blank figure with error message
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.text(0.5, 0.5, f'Error generating plot: {str(e)}', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            plt.tight_layout()
            return fig
    
    # Cycle colors button (rotates colors within the same scheme)
    cycle_colors_btn.click(
        fn=cycle_colors,
        inputs=[color_offset_state],
        outputs=[color_offset_state]
    )
    
    # Update plot when color offset changes
    color_offset_state.change(
        fn=update_plot,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[plot_output]
    )
    
    # Update plot when color scheme changes
    color_scheme_dropdown.change(
        fn=update_plot,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[plot_output]
    )
    
    # Update plot when table changes
    group_table.change(
        fn=update_plot,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[plot_output]
    )
    
    # Update plot when axis selection changes
    x_axis_dropdown.change(
        fn=update_plot,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[plot_output]
    )
    
    y_axis_dropdown.change(
        fn=update_plot,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[plot_output]
    )
    
    # Update plot when title changes
    plot_title.change(
        fn=update_plot,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[plot_output]
    )
    
    # Update stats table when table changes
    group_table.change(
        fn=update_stats_table,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown],
        outputs=[stats_table]
    )
    
    # Update stats table when axis selection changes
    x_axis_dropdown.change(
        fn=update_stats_table,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown],
        outputs=[stats_table]
    )
    
    y_axis_dropdown.change(
        fn=update_stats_table,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown],
        outputs=[stats_table]
    )
    
    # Also update when files are uploaded
    uploaded_files.change(
        fn=update_plot,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[plot_output]
    )
    
    uploaded_files.change(
        fn=update_stats_table,
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown],
        outputs=[stats_table]
    )
    
    # Candle plot update handlers
    candle_x_axis.change(
        fn=update_candle_plot,
        inputs=[uploaded_files, group_table, candle_x_axis, color_scheme_dropdown, color_offset_state],
        outputs=[candle_plot_output]
    )
    
    group_table.change(
        fn=update_candle_plot,
        inputs=[uploaded_files, group_table, candle_x_axis, color_scheme_dropdown, color_offset_state],
        outputs=[candle_plot_output]
    )
    
    uploaded_files.change(
        fn=update_candle_plot,
        inputs=[uploaded_files, group_table, candle_x_axis, color_scheme_dropdown, color_offset_state],
        outputs=[candle_plot_output]
    )
    
    color_scheme_dropdown.change(
        fn=update_candle_plot,
        inputs=[uploaded_files, group_table, candle_x_axis, color_scheme_dropdown, color_offset_state],
        outputs=[candle_plot_output]
    )
    
    color_offset_state.change(
        fn=update_candle_plot,
        inputs=[uploaded_files, group_table, candle_x_axis, color_scheme_dropdown, color_offset_state],
        outputs=[candle_plot_output]
    )
    
    # Download button handlers
    btn_png.click(
        fn=lambda files, table, x, y, title, scheme, offset: download_plot(files, table, x, y, title, scheme, offset, "png"),
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[download_png]
    )
    
    btn_pdf.click(
        fn=lambda files, table, x, y, title, scheme, offset: download_plot(files, table, x, y, title, scheme, offset, "pdf"),
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[download_pdf]
    )
    
    btn_svg.click(
        fn=lambda files, table, x, y, title, scheme, offset: download_plot(files, table, x, y, title, scheme, offset, "svg"),
        inputs=[uploaded_files, group_table, x_axis_dropdown, y_axis_dropdown, plot_title, color_scheme_dropdown, color_offset_state],
        outputs=[download_svg]
    )

if __name__ == "__main__":
    # Suppress warnings during launch
    import logging
    logging.getLogger().setLevel(logging.ERROR)
    
    # Additional warning suppression for Gradio/websockets
    warnings.filterwarnings('ignore', message='.*websockets.*')
    warnings.filterwarnings('ignore', message='.*asyncio.*')
    warnings.filterwarnings('ignore', message='.*unclosed event loop.*')
    warnings.filterwarnings('ignore', message='.*HTTP_422_UNPROCESSABLE_ENTITY.*')
    warnings.filterwarnings('ignore', message='.*HTTP_422.*deprecated.*')
    warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*More than.*figures.*')
    
    # Suppress specific module warnings
    logging.getLogger('websockets').setLevel(logging.ERROR)
    logging.getLogger('uvicorn').setLevel(logging.ERROR)
    logging.getLogger('gradio').setLevel(logging.ERROR)
    logging.getLogger('gradio.routes').setLevel(logging.ERROR)
    
    # Suppress Gradio share message
    import os
    os.environ['GRADIO_QUIET'] = '1'
    
    app.launch(share=False, show_error=False, quiet=False)
