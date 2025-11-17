"""
Debug script to check the actual data structure and see what's happening.
"""
from metrics_structures import RunData
import numpy as np
from pathlib import Path

# Load one of the dummy files
dummy_file = Path("dummy_data/convection_beta_5_epoch_200.pkl")
run_data = RunData.load(str(dummy_file))

print("=== RunData Structure ===")
print(f"epochs type: {type(run_data.epochs)}")
print(f"epochs shape: {run_data.epochs.shape if hasattr(run_data.epochs, 'shape') else 'N/A'}")
print(f"epochs value: {run_data.epochs}")
print(f"epochs dtype: {run_data.epochs.dtype if hasattr(run_data.epochs, 'dtype') else 'N/A'}")

print(f"\ntrain_loss type: {type(run_data.train_loss)}")
print(f"train_loss shape: {run_data.train_loss.shape if hasattr(run_data.train_loss, 'shape') else 'N/A'}")
print(f"train_loss value: {run_data.train_loss}")
print(f"train_loss dtype: {run_data.train_loss.dtype if hasattr(run_data.train_loss, 'dtype') else 'N/A'}")

print(f"\nl2_error type: {type(run_data.l2_error)}")
print(f"l2_error shape: {run_data.l2_error.shape if hasattr(run_data.l2_error, 'shape') else 'N/A'}")
print(f"l2_error value: {run_data.l2_error}")

# Test the load_curve function
print("\n=== Testing load_curve ===")
from app_run_compare import load_curve

x, y = load_curve(str(dummy_file), x_axis="epochs", y_axis="loss")
print(f"x: {x}, type: {type(x)}, shape: {x.shape if hasattr(x, 'shape') else 'N/A'}")
print(f"y: {y}, type: {type(y)}, shape: {y.shape if hasattr(y, 'shape') else 'N/A'}")

x2, y2 = load_curve(str(dummy_file), x_axis="epochs", y_axis="l2error")
print(f"\nx2: {x2}, type: {type(x2)}, shape: {x2.shape if hasattr(x2, 'shape') else 'N/A'}")
print(f"y2: {y2}, type: {type(y2)}, shape: {y2.shape if hasattr(y2, 'shape') else 'N/A'}")

# Check if arrays are valid for plotting
print(f"\n=== Array Validity ===")
print(f"x is None: {x is None}")
print(f"y is None: {y is None}")
print(f"len(x): {len(x) if x is not None else 'N/A'}")
print(f"len(y): {len(y) if y is not None else 'N/A'}")
print(f"x contains NaN: {np.isnan(x).any() if x is not None else 'N/A'}")
print(f"y contains NaN: {np.isnan(y).any() if y is not None else 'N/A'}")
print(f"x contains inf: {np.isinf(x).any() if x is not None else 'N/A'}")
print(f"y contains inf: {np.isinf(y).any() if y is not None else 'N/A'}")

