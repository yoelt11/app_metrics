"""
Script to create dummy curve data for testing the Gradio app.
Creates numpy arrays containing curve data (x, y values).
"""
import numpy as np
import os

def create_dummy_curves():
    """Create dummy curve data files."""
    # Create output directory if it doesn't exist
    output_dir = "dummy_data"
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate x values (common for all curves)
    x = np.linspace(0, 10, 100)
    
    # Create multiple curves for PINN Burgers
    for i in range(2):
        # Add some variation to the curves
        y = np.sin(x) + 0.1 * np.random.randn(len(x)) + i * 0.2
        curve_data = np.column_stack([x, y])
        np.save(f"{output_dir}/run_pinn_burgers_{i}.npy", curve_data)
        print(f"Created {output_dir}/run_pinn_burgers_{i}.npy")
    
    # Create multiple curves for VID Burgers
    for i in range(2):
        # Different pattern for VID curves
        y = np.cos(x) + 0.1 * np.random.randn(len(x)) + i * 0.15
        curve_data = np.column_stack([x, y])
        np.save(f"{output_dir}/run_vid_burgers_{i}.npy", curve_data)
        print(f"Created {output_dir}/run_vid_burgers_{i}.npy")
    
    print(f"\nAll dummy curves created in {output_dir}/")

if __name__ == "__main__":
    create_dummy_curves()

