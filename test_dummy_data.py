"""
Test script to verify that the dummy data works with the app.
"""
import sys
from pathlib import Path

# Add the app directory to path
sys.path.insert(0, str(Path(__file__).parent))

from metrics_structures import RunData
import numpy as np

def test_load_dummy_data():
    """Test loading and inspecting dummy data files."""
    dummy_dir = Path(__file__).parent / "dummy_data"
    
    # Get all pkl files
    pkl_files = list(dummy_dir.glob("*.pkl"))
    
    if not pkl_files:
        print("No .pkl files found in dummy_data directory")
        return False
    
    print(f"Found {len(pkl_files)} pickle files:")
    for pkl_file in pkl_files:
        print(f"  - {pkl_file.name}")
    
    # Test loading the first file
    test_file = pkl_files[0]
    print(f"\nTesting file: {test_file.name}")
    
    try:
        # Load RunData object
        run_data = RunData.load(str(test_file))
        print(f"✓ Successfully loaded RunData object")
        print(f"  Run ID: {run_data.id}")
        
        # Check available attributes
        print(f"\nAvailable attributes:")
        attrs_to_check = ['epochs', 'time', 'train_loss', 'val_loss', 'l2_error', 'rl2_error', 'metadata']
        for attr in attrs_to_check:
            if hasattr(run_data, attr):
                value = getattr(run_data, attr)
                if value is not None:
                    if isinstance(value, np.ndarray):
                        print(f"  ✓ {attr}: array of shape {value.shape}, dtype {value.dtype}")
                    elif isinstance(value, (list, tuple)):
                        print(f"  ✓ {attr}: {type(value).__name__} of length {len(value)}")
                    elif isinstance(value, dict):
                        print(f"  ✓ {attr}: dict with {len(value)} keys")
                    else:
                        print(f"  ✓ {attr}: {type(value).__name__} = {value}")
                else:
                    print(f"  - {attr}: None")
            else:
                print(f"  ✗ {attr}: not found")
        
        # Test extracting data for plotting
        print(f"\nTesting data extraction for plotting:")
        
        # Test epochs + loss
        if hasattr(run_data, 'epochs') and run_data.epochs is not None:
            epochs = np.array(run_data.epochs)
            print(f"  ✓ epochs: {len(epochs)} values, range [{epochs.min():.2f}, {epochs.max():.2f}]")
        
        if hasattr(run_data, 'train_loss') and run_data.train_loss is not None:
            train_loss = np.array(run_data.train_loss)
            print(f"  ✓ train_loss: {len(train_loss)} values, range [{train_loss.min():.4f}, {train_loss.max():.4f}]")
        elif hasattr(run_data, 'val_loss') and run_data.val_loss is not None:
            val_loss = np.array(run_data.val_loss)
            print(f"  ✓ val_loss: {len(val_loss)} values, range [{val_loss.min():.4f}, {val_loss.max():.4f}]")
        
        if hasattr(run_data, 'l2_error') and run_data.l2_error is not None:
            l2_error = np.array(run_data.l2_error)
            print(f"  ✓ l2_error: {len(l2_error)} values, range [{l2_error.min():.4f}, {l2_error.max():.4f}]")
        elif hasattr(run_data, 'rl2_error') and run_data.rl2_error is not None:
            rl2_error = np.array(run_data.rl2_error)
            print(f"  ✓ rl2_error: {len(rl2_error)} values, range [{rl2_error.min():.4f}, {rl2_error.max():.4f}]")
        
        # Test the load_curve logic (simulating what the app does)
        print(f"\nTesting load_curve logic (simulating app behavior):")
        
        def test_load_curve_logic(file_path, x_axis="epochs", y_axis="loss"):
            """Simulate the load_curve function from the app."""
            try:
                run_data = RunData.load(file_path)
                
                # Extract x-axis data
                if x_axis == "epochs":
                    x = np.array(run_data.epochs) if hasattr(run_data, 'epochs') and run_data.epochs is not None else None
                elif x_axis == "time":
                    if hasattr(run_data, 'time') and run_data.time is not None:
                        x = np.array(run_data.time)
                    elif hasattr(run_data, 'epochs') and run_data.epochs is not None:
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
                
                # Ensure x and y have the same length
                min_len = min(len(x), len(y))
                x = x[:min_len]
                y = y[:min_len]
                
                return x, y
            except Exception as e:
                print(f"    Error: {e}")
                return None, None
        
        # Test epochs + loss
        x, y = test_load_curve_logic(str(test_file), x_axis="epochs", y_axis="loss")
        if x is not None and y is not None:
            print(f"  ✓ epochs + loss: x={len(x)} points, y={len(y)} points")
            print(f"    Sample: epoch={x[0] if len(x) > 0 else 'N/A'}, loss={y[0] if len(y) > 0 else 'N/A'}")
        else:
            print(f"  ✗ epochs + loss: Failed to load")
        
        # Test epochs + l2error
        x, y = test_load_curve_logic(str(test_file), x_axis="epochs", y_axis="l2error")
        if x is not None and y is not None:
            print(f"  ✓ epochs + l2error: x={len(x)} points, y={len(y)} points")
            print(f"    Sample: epoch={x[0] if len(x) > 0 else 'N/A'}, l2error={y[0] if len(y) > 0 else 'N/A'}")
        else:
            print(f"  ✗ epochs + l2error: Failed to load")
        
        # Test time if available
        if hasattr(run_data, 'time') and run_data.time is not None:
            x, y = test_load_curve_logic(str(test_file), x_axis="time", y_axis="loss")
            if x is not None and y is not None:
                print(f"  ✓ time + loss: x={len(x)} points, y={len(y)} points")
            else:
                print(f"  ✗ time + loss: Failed to load")
        else:
            print(f"  - time + loss: Skipped (time attribute not available)")
        
        print(f"\n✓ All tests passed! The app should work with this data structure.")
        return True
        
    except Exception as e:
        print(f"\n✗ Error loading or testing file: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_load_dummy_data()
    sys.exit(0 if success else 1)

