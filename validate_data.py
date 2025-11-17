"""
Validate that the dummy data matches the RunData structure.
"""
from metrics_structures import RunData
import numpy as np
from pathlib import Path

def validate_run_data(run_data: RunData, filename: str):
    """Validate a RunData object against the expected structure."""
    print(f"\n=== Validating {filename} ===")
    
    errors = []
    warnings = []
    
    # Check required attributes
    required_attrs = ['id', 'epochs', 'train_loss', 'val_loss', 'rl2_error', 'l2_error', 
                      'wall_time', 'it_per_sec', 'metadata']
    
    for attr in required_attrs:
        if not hasattr(run_data, attr):
            errors.append(f"Missing attribute: {attr}")
        else:
            value = getattr(run_data, attr)
            print(f"  ✓ {attr}: {type(value).__name__}", end="")
            
            if isinstance(value, np.ndarray):
                print(f" - shape: {value.shape}, dtype: {value.dtype}, len: {len(value)}")
                if len(value) > 0:
                    print(f"    Values: {value}")
                else:
                    warnings.append(f"{attr} is empty array")
            elif isinstance(value, dict):
                print(f" - keys: {list(value.keys())}")
            elif isinstance(value, (int, float)):
                print(f" - value: {value}")
            else:
                print(f" - value: {value}")
    
    # Check that arrays are numpy arrays
    array_attrs = ['epochs', 'train_loss', 'val_loss', 'rl2_error', 'l2_error']
    for attr in array_attrs:
        value = getattr(run_data, attr)
        if not isinstance(value, np.ndarray):
            errors.append(f"{attr} is not a numpy array, got {type(value)}")
    
    # Check data types
    if isinstance(run_data.epochs, np.ndarray) and len(run_data.epochs) > 0:
        if run_data.epochs.dtype != np.int64 and run_data.epochs.dtype != int:
            warnings.append(f"epochs dtype is {run_data.epochs.dtype}, expected int")
    
    for attr in ['train_loss', 'val_loss', 'rl2_error', 'l2_error']:
        value = getattr(run_data, attr)
        if isinstance(value, np.ndarray) and len(value) > 0:
            if not np.issubdtype(value.dtype, np.floating):
                warnings.append(f"{attr} dtype is {value.dtype}, expected float")
    
    # Check for 'time' attribute (should NOT exist based on the class definition)
    if hasattr(run_data, 'time'):
        warnings.append("Found 'time' attribute (not in RunData class definition)")
    
    # Validate data consistency
    try:
        is_consistent = run_data.validate_data_consistency()
        if not is_consistent:
            warnings.append("Data consistency check failed - arrays have different lengths")
        else:
            print(f"  ✓ Data consistency: PASSED")
    except Exception as e:
        errors.append(f"Data consistency check failed: {e}")
    
    # Check array lengths
    if len(run_data.epochs) > 0:
        print(f"\n  Array lengths:")
        print(f"    epochs: {len(run_data.epochs)}")
        for attr in ['train_loss', 'val_loss', 'rl2_error', 'l2_error']:
            arr = getattr(run_data, attr)
            print(f"    {attr}: {len(arr)}")
            if len(arr) != len(run_data.epochs):
                warnings.append(f"{attr} length ({len(arr)}) != epochs length ({len(run_data.epochs)})")
    
    # Summary
    print(f"\n  Summary:")
    if errors:
        print(f"    ✗ ERRORS: {len(errors)}")
        for error in errors:
            print(f"      - {error}")
    else:
        print(f"    ✓ No errors")
    
    if warnings:
        print(f"    ⚠ WARNINGS: {len(warnings)}")
        for warning in warnings:
            print(f"      - {warning}")
    else:
        print(f"    ✓ No warnings")
    
    return len(errors) == 0

def main():
    """Validate all dummy data files."""
    dummy_dir = Path("dummy_data")
    pkl_files = list(dummy_dir.glob("*.pkl"))
    
    if not pkl_files:
        print("No .pkl files found in dummy_data directory")
        return False
    
    print(f"Found {len(pkl_files)} pickle files to validate")
    
    all_valid = True
    for pkl_file in sorted(pkl_files):
        try:
            run_data = RunData.load(str(pkl_file))
            is_valid = validate_run_data(run_data, pkl_file.name)
            if not is_valid:
                all_valid = False
        except Exception as e:
            print(f"\n✗ ERROR loading {pkl_file.name}: {e}")
            import traceback
            traceback.print_exc()
            all_valid = False
    
    print(f"\n{'='*60}")
    if all_valid:
        print("✓ All files validated successfully!")
    else:
        print("✗ Some files have validation errors")
    
    return all_valid

if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)

