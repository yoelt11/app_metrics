"""
Test the full pipeline: load data, extract curves, and simulate plotting/table generation.
"""
import sys
import numpy as np
from pathlib import Path

# Mock the imports we need
sys.path.insert(0, str(Path(__file__).parent))

# Import after setting up path
from metrics_structures import RunData

def test_load_curve_logic(file_path, x_axis="epochs", y_axis="loss"):
    """Test the load_curve logic without importing the full app."""
    try:
        run_data = RunData.load(file_path)
        
        # Extract x-axis data
        if x_axis == "epochs":
            x = np.array(run_data.epochs) if hasattr(run_data, 'epochs') and run_data.epochs is not None else None
        elif x_axis == "time":
            if hasattr(run_data, 'epochs') and run_data.epochs is not None:
                x = np.array(run_data.epochs)
            else:
                x = None
        else:
            x = None
        
        # Extract y-axis data
        if y_axis == "loss":
            if hasattr(run_data, 'train_loss') and run_data.train_loss is not None:
                y = np.array(run_data.train_loss)
            elif hasattr(run_data, 'val_loss') and run_data.val_loss is not None:
                y = np.array(run_data.val_loss)
            else:
                y = None
        elif y_axis == "l2error":
            if hasattr(run_data, 'l2_error') and run_data.l2_error is not None:
                y = np.array(run_data.l2_error)
            elif hasattr(run_data, 'rl2_error') and run_data.rl2_error is not None:
                y = np.array(run_data.rl2_error)
            else:
                y = None
        else:
            y = None
        
        if x is None or y is None:
            return None, None
        
        # Convert to 1D arrays if needed
        x = np.atleast_1d(x).flatten()
        y = np.atleast_1d(y).flatten()
        
        # Ensure x and y have the same length
        min_len = min(len(x), len(y))
        if min_len == 0:
            return None, None
        
        x = x[:min_len]
        y = y[:min_len]
        
        return x, y
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def test_table_logic(file_paths, x_axis="epochs", y_axis="loss"):
    """Test the table generation logic."""
    curves_y = []
    
    for file_path in file_paths:
        x, y = test_load_curve_logic(file_path, x_axis, y_axis)
        if x is not None and y is not None and len(y) > 0:
            curves_y.append(y)
    
    if not curves_y:
        return None
    
    # Align curves to same length
    min_len = min(len(y) for y in curves_y)
    curves_y_aligned = [y[:min_len] for y in curves_y]
    
    # Compute mean and std
    y_array = np.array(curves_y_aligned)
    y_mean = np.mean(y_array, axis=0)
    y_std = np.std(y_array, axis=0)
    
    n = len(y_mean)
    n_cols = 5
    
    if n == 0:
        return None
    
    segments = []
    if n < n_cols:
        overall_mean = np.mean(y_mean)
        overall_std = np.mean(y_std)
        for i in range(n_cols):
            segments.append(f"{overall_mean:.4f} ± {overall_std:.4f}")
    else:
        segment_size = n // n_cols
        for i in range(n_cols):
            start_idx = i * segment_size
            end_idx = (i + 1) * segment_size if i < n_cols - 1 else n
            if start_idx < end_idx:
                segment_mean = np.mean(y_mean[start_idx:end_idx])
                segment_std = np.mean(y_std[start_idx:end_idx])
                segments.append(f"{segment_mean:.4f} ± {segment_std:.4f}")
            else:
                segment_mean = np.mean(y_mean)
                segment_std = np.mean(y_std)
                segments.append(f"{segment_mean:.4f} ± {segment_std:.4f}")
    
    return segments

def main():
    """Test the full pipeline."""
    dummy_dir = Path("dummy_data")
    pkl_files = sorted(list(dummy_dir.glob("*.pkl")))
    
    print("Testing full pipeline with dummy data...")
    print(f"Found {len(pkl_files)} files\n")
    
    # Test 1: Load individual curves
    print("=" * 60)
    print("Test 1: Loading individual curves")
    print("=" * 60)
    
    for pkl_file in pkl_files:
        print(f"\nFile: {pkl_file.name}")
        
        # Test epochs + loss
        x, y = test_load_curve_logic(str(pkl_file), "epochs", "loss")
        if x is not None and y is not None:
            print(f"  ✓ epochs + loss: x={x}, y={y}")
        else:
            print(f"  ✗ epochs + loss: Failed")
        
        # Test epochs + l2error
        x, y = test_load_curve_logic(str(pkl_file), "epochs", "l2error")
        if x is not None and y is not None:
            print(f"  ✓ epochs + l2error: x={x}, y={y}")
        else:
            print(f"  ✗ epochs + l2error: Failed")
    
    # Test 2: Table generation with all files in one group
    print("\n" + "=" * 60)
    print("Test 2: Table generation (all files in one group)")
    print("=" * 60)
    
    file_paths = [str(f) for f in pkl_files]
    
    # Test with loss
    segments = test_table_logic(file_paths, "epochs", "loss")
    if segments:
        print(f"\n  Loss segments ({len(segments)}):")
        for i, seg in enumerate(segments, 1):
            print(f"    Segment {i}: {seg}")
    else:
        print("  ✗ Failed to generate segments")
    
    # Test with l2error
    segments = test_table_logic(file_paths, "epochs", "l2error")
    if segments:
        print(f"\n  L2 Error segments ({len(segments)}):")
        for i, seg in enumerate(segments, 1):
            print(f"    Segment {i}: {seg}")
    else:
        print("  ✗ Failed to generate segments")
    
    print("\n" + "=" * 60)
    print("✓ Pipeline test complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

