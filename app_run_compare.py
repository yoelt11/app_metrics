"""
Gradio app for comparing and visualizing curve data.
Step 1: Upload files
Step 2: Organize files into groups by assigning each file to a group
Step 3: Visualize grouped curves with mean/std or single curves
Step 4: Table visualization with mean ± std
"""
import warnings
import sys

# Suppress warnings from dependencies
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=ResourceWarning)

# Suppress specific Gradio/websockets warnings
if not sys.warnoptions:
    warnings.simplefilter("ignore")

import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from pypalettes import load_cmap

def load_curve(file_path, x_col=0, y_col=1):
    """
    Load curve data from numpy file.
    x_col: column index for x-axis (0=first column, etc.)
    y_col: column index for y-axis (1=second column, etc.)
    """
    try:
        data = np.load(file_path, allow_pickle=True)
        # Handle different data formats
        if data.ndim == 1:
            # If 1D, assume it's y values only, create x values
            y = data
            x = np.arange(len(y))
        elif data.ndim == 2:
            # If 2D, select columns based on x_col and y_col
            n_cols = data.shape[1]
            if x_col < n_cols:
                x = data[:, x_col]
            else:
                x = np.arange(data.shape[0])
            
            if y_col < n_cols:
                y = data[:, y_col]
            else:
                # Fallback to first column if y_col doesn't exist
                y = data[:, 0] if n_cols > 0 else np.array([])
        else:
            raise ValueError(f"Unsupported data shape: {data.shape}")
        return x, y
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

def get_column_mapping(x_axis, y_axis, file_path=None):
    """
    Map axis names to column indices.
    For 2-column data: [x, y] - use column 0 for x, column 1 for y
    For 4+ column data: [epochs, time, loss, l2error, ...]
    """
    # Try to detect data structure from first file if provided
    if file_path:
        try:
            data = np.load(file_path, allow_pickle=True)
            if data.ndim == 2 and data.shape[1] >= 4:
                # 4+ columns: assume [epochs, time, loss, l2error, ...]
                x_map = {"epochs": 0, "time": 1}
                y_map = {"loss": 2, "l2error": 3}
                x_col = x_map.get(x_axis, 0)
                y_col = y_map.get(y_axis, 2)
                return x_col, y_col
        except:
            pass
    
    # Default for 2-column data: [x, y]
    # Both x_axis and y_axis selections are for display purposes
    # In 2-column format, we always use column 0 for x and column 1 for y
    return 0, 1

def create_file_group_table(files):
    """Create a table for assigning files to groups (list of lists format for Gradio)."""
    if not files:
        return []
    
    data = []
    for i, file in enumerate(files):
        if file is not None:
            filename = Path(file.name).name
            data.append([filename, ""])
    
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
    
    # Get column mapping (use first file to detect structure)
    sample_file = files[0].name if files and files[0] else None
    x_col, y_col = get_column_mapping(x_axis, y_axis, sample_file)
    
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
            x, y = load_curve(file_path, x_col, y_col)
            if x is not None and y is not None:
                curves_x.append(x)
                curves_y.append(y)
        
        if not curves_x:
            continue
        
        # Check if all curves have the same x values
        x_ref = curves_x[0]
        same_x = all(np.allclose(x, x_ref, rtol=1e-5) for x in curves_x)
        
        if len(curves_y) == 1:
            # Single curve - just plot it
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
                       label=f"{group_name} (mean)", 
                       color=colors[idx], linewidth=2)
                ax.fill_between(x_ref, 
                              y_mean - y_std, 
                              y_mean + y_std,
                              alpha=0.2, 
                              color=colors[idx],
                              label=f"{group_name} (±std)")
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
                       label=f"{group_name} (mean)", 
                       color=colors[idx], linewidth=2)
                ax.fill_between(x_common, 
                              y_mean - y_std, 
                              y_mean + y_std,
                              alpha=0.2, 
                              color=colors[idx],
                              label=f"{group_name} (±std)")
    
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
    
    # Get column mapping (use first file to detect structure)
    sample_file = files[0].name if files and files[0] else None
    x_col, y_col = get_column_mapping(x_axis, y_axis, sample_file)
    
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
    for group_name, file_paths in groups.items():
        curves_y = []
        
        # Load all curves in this group
        for file_path in file_paths:
            x, y = load_curve(file_path, x_col, y_col)
            if x is not None and y is not None:
                curves_y.append(y)
        
        if not curves_y:
            continue
        
        # Align curves to same length (use minimum length)
        min_len = min(len(y) for y in curves_y)
        curves_y_aligned = [y[:min_len] for y in curves_y]
        
        # Compute mean and std
        y_array = np.array(curves_y_aligned)
        y_mean = np.mean(y_array, axis=0)
        y_std = np.std(y_array, axis=0)
        
        # Fixed 5 segments
        n = len(y_mean)
        n_cols = 5
        
        # Split data into 5 segments
        segment_size = n // n_cols
        segments = []
        
        for i in range(n_cols):
            start_idx = i * segment_size
            end_idx = (i + 1) * segment_size if i < n_cols - 1 else n
            segment_mean = np.mean(y_mean[start_idx:end_idx])
            segment_std = np.mean(y_std[start_idx:end_idx])
            segments.append(f"{segment_mean:.4f} ± {segment_std:.4f}")
        
        group_stats[group_name] = segments
    
    if not group_stats:
        return []
    
    # Create table data
    # Fixed 5 columns
    max_cols = 5
    
    # Create headers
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

# Create Gradio interface
with gr.Blocks(title="Curve Comparison App") as app:
    gr.Markdown("# Curve Comparison App")
    gr.Markdown("**Step 1:** Upload curve files (numpy arrays)")
    gr.Markdown("**Step 2:** Organize files into groups by editing the table below")
    gr.Markdown("**Step 3:** View the visualization")
    
    # Store uploaded files in state
    uploaded_files = gr.State(value=[])
    
    with gr.Tab("Options"):
        gr.Markdown("### Plot Configuration")
        gr.Markdown("Configure plot settings including axes and title.")
        gr.Markdown("**Note:** For 2-column data files, the axis selections are for display labels only.")
        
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
            choices=["loss", "l2error"],
            value="loss",
            label="Y-Axis",
            info="Select the column to use for the y-axis"
        )
    
    with gr.Tab("Step 1: Upload Files"):
        gr.Markdown("### Upload your curve files")
        file_input = gr.File(
            file_count="multiple",
            label="Upload Curve Files",
            file_types=[".npy"]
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
                group = existing_groups.get(filename, "")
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
    
    app.launch(share=False, show_error=False)
