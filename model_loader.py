"""
ONNX Model Loader for the simple neural network verifier.

This module handles loading ONNX neural network models and converting them
to PyTorch for use with auto_LiRPA and PGD attacks.

The conversion uses onnx2pytorch, which supports common neural network
operations like Linear, Conv2d, ReLU, BatchNorm, etc.
"""

import warnings
import numpy as np
import torch
import torch.nn as nn

import onnx
import onnxruntime as ort
import onnx2pytorch

from typing import Tuple, Optional


def load_onnx_model(onnx_path: str, 
                    verify_conversion: bool = True) -> Tuple[nn.Module, Tuple[int, ...]]:
    """
    Load an ONNX model and convert it to a PyTorch module.
    
    Args:
        onnx_path: Path to the ONNX model file
        verify_conversion: If True, verify that PyTorch produces same output as ONNX
        
    Returns:
        Tuple of (pytorch_model, input_shape) where:
        - pytorch_model: torch.nn.Module that can be used for inference and verification
        - input_shape: Expected input shape (excluding batch dimension)
    """
    print(f"Loading ONNX model: {onnx_path}")
    
    # Load the ONNX model
    onnx_model = onnx.load(onnx_path)
    
    # Get input shape from the model
    input_shape = get_input_shape(onnx_model)
    print(f"  Input shape: {input_shape}")
    
    # Convert to PyTorch
    try:
        pytorch_model = onnx2pytorch.ConvertModel(
            onnx_model, 
            experimental=True,  # Enable experimental features for better compatibility
            quirks={}  # Can add model-specific quirks if needed
        )
    except Exception as e:
        print(f"Error converting ONNX model: {e}")
        print("Tip: Some ONNX models may require custom conversion handling.")
        raise
    
    pytorch_model.eval()
    
    pytorch_model.to(dtype=torch.get_default_dtype())
    
    print(f"  Converted to PyTorch successfully")
    
    # Verify conversion produces same outputs
    if verify_conversion:
        verify_model_conversion(onnx_path, pytorch_model, input_shape)
    
    # Print model summary
    print_model_summary(pytorch_model)
    
    return pytorch_model, input_shape


def get_input_shape(onnx_model: onnx.ModelProto) -> Tuple[int, ...]:
    """
    Extract the input shape from an ONNX model.
    
    Returns shape without batch dimension (assumes first dimension is batch).
    """
    # Get input node (excluding initializers which are model weights)
    input_names = set(node.name for node in onnx_model.graph.input)
    initializer_names = set(node.name for node in onnx_model.graph.initializer)
    actual_inputs = input_names - initializer_names
    
    if len(actual_inputs) != 1:
        # Try using first input as fallback
        input_node = onnx_model.graph.input[0]
    else:
        input_name = list(actual_inputs)[0]
        input_node = next(n for n in onnx_model.graph.input if n.name == input_name)
    
    # Extract dimensions
    dims = input_node.type.tensor_type.shape.dim
    shape = tuple(d.dim_value for d in dims)
    
    # Remove batch dimension if present (first dimension is 0, 1, or -1)
    if len(shape) > 0 and shape[0] in (0, 1, -1):
        shape = shape[1:]
    
    return shape


def verify_model_conversion(onnx_path: str, pytorch_model: nn.Module, 
                           input_shape: Tuple[int, ...], tolerance: float = 1e-4):
    """
    Verify that PyTorch model produces the same output as ONNX model.
    
    Args:
        onnx_path: Path to original ONNX file
        pytorch_model: Converted PyTorch model
        input_shape: Input shape (without batch dimension)
        tolerance: Maximum allowed difference between outputs
    """
    print("  Verifying conversion correctness...")
    
    # Create random test input
    test_input = torch.randn(1, *input_shape)
    
    # Run PyTorch model
    with torch.no_grad():
        pytorch_output = pytorch_model(test_input).numpy()
    
    # Run ONNX model
    try:
        onnx_output = run_onnx_inference(onnx_path, test_input.numpy())
    except Exception as e:
        warnings.warn(f"Could not verify ONNX conversion: {e}")
        return
    
    # Compare outputs
    max_diff = np.abs(pytorch_output - onnx_output).max()
    
    if max_diff < tolerance:
        print(f"  ✓ Conversion verified (max diff: {max_diff:.2e})")
    else:
        warnings.warn(
            f"Model conversion may be incorrect!\n"
            f"  Max difference: {max_diff}\n"
            f"  PyTorch output: {pytorch_output.flatten()[:5]}\n"
            f"  ONNX output: {onnx_output.flatten()[:5]}"
        )


def run_onnx_inference(onnx_path: str, input_array: np.ndarray) -> np.ndarray:
    """
    Run inference using ONNX Runtime.
    
    Args:
        onnx_path: Path to ONNX model
        input_array: Input numpy array
        
    Returns:
        Output numpy array
    """
    # Create ONNX Runtime session
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    
    session = ort.InferenceSession(onnx_path, sess_options=options)
    
    # Get input info and ensure correct dtype
    input_info = session.get_inputs()[0]
    if "float" in input_info.type.lower():
        input_array = input_array.astype(np.float32)
    elif "double" in input_info.type.lower():
        input_array = input_array.astype(np.float64)
    
    # Run inference
    output = session.run(None, {input_info.name: input_array})[0]
    
    return output


def print_model_summary(model: nn.Module):
    """
    Print a summary of the model architecture.
    """
    print("\n  Model architecture:")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # List layers
    layer_count = 0
    for name, module in model.named_modules():
        if name == '':
            continue
        # Only print top-level layers to avoid clutter
        if '.' not in name or name.count('.') <= 1:
            layer_type = type(module).__name__
            if hasattr(module, 'weight') and module.weight is not None:
                shape = tuple(module.weight.shape)
                print(f"    {name}: {layer_type} {shape}")
            else:
                print(f"    {name}: {layer_type}")
            layer_count += 1
            if layer_count > 15:
                print("    ...")
                break
    
    print(f"  Total parameters: {total_params:,}")


# Test function
if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        model, shape = load_onnx_model(sys.argv[1])
        print(f"\nLoaded model with input shape: {shape}")
        
        # Test forward pass
        test_input = torch.randn(1, *shape)
        with torch.no_grad():
            output = model(test_input)
        print(f"Output shape: {output.shape}")
        print(f"Sample output: {output.flatten()[:10]}")
