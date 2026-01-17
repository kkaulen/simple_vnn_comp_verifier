"""
Incomplete Verification using auto_LiRPA for the simple neural network verifier.

This module uses auto_LiRPA to compute sound lower bounds on the output of a
neural network. If the lower bound proves that all outputs satisfy the
specification, then the property is verified.

Bound Propagation Methods:
-------------------------
1. IBP (Interval Bound Propagation): Fast but loose bounds
2. CROWN: Linear relaxation, tighter than IBP
3. α-CROWN: Optimized CROWN with learnable parameters, tightest but slowest

"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, List

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from vnnlib_parser import VNNLibSpec


class ModelWithSpec(nn.Module):
    def __init__(self, model, C, rhs):
        super().__init__()
        self.model = model
        self.C = nn.Parameter(C, requires_grad=False)
        self.rhs = nn.Parameter(rhs, requires_grad=False)
        
    def forward(self, x):
        y = self.model(x)
        # Flatten output to [batch, num_outputs]
        y_flat = y.reshape(y.shape[0], -1)
        # Compute margins: [batch, num_constraints]
        margins = y_flat @ self.C.t() - self.rhs
        
        num_constraints = margins.shape[1]
        if num_constraints == 1:
            return margins
            
        obj = margins[:, 0]
        for i in range(1, num_constraints):
            obj = self.binary_max(obj, margins[:, i])
            
        return obj.unsqueeze(1)  # [batch, 1]

    def binary_max(self, a, b):
        diff = a - b
        abs_diff = torch.nn.functional.relu(diff) + torch.nn.functional.relu(-diff)
        return 0.5 * (a + b + abs_diff)


def incomplete_verification(model: nn.Module,
                           spec: VNNLibSpec,
                           device: torch.device,
                           input_shape: Tuple[int, ...] = None,
                           method: str = 'CROWN',
                           optimize_alpha: bool = True,
                           verbose: bool = True) -> Tuple[str, Optional[torch.Tensor]]:
    """
    Perform incomplete verification using auto_LiRPA.
    
    "Incomplete" means we may return "unknown" even if the property holds,
    but we will never return "verified" if it doesn't (sound but incomplete).
    
    Args:
        model: PyTorch neural network model
        spec: Parsed VNNLIB specification  
        device: Torch device (CPU or CUDA)
        method: Bound propagation method ('IBP', 'CROWN', 'CROWN-Optimized')
        optimize_alpha: If True and method is CROWN, optimize alpha parameters
        verbose: Print progress
        
    Returns:
        Tuple of:
        - result: 'verified' if property proven, 'unknown' otherwise
        - lower_bounds: Lower bounds on the output constraints
    """
    if verbose:
        print(f"\nRunning incomplete verification:")
        print(f"  Method: {method}")
        print(f"  Optimize alpha: {optimize_alpha}")
    
    model = model.to(device)
    model.eval()
    
    x_lower = torch.tensor(spec.input_lower, dtype=torch.float32, device=device)
    x_upper = torch.tensor(spec.input_upper, dtype=torch.float32, device=device)
    
    x_center = (x_lower + x_upper) / 2
    
    if input_shape:
        x_center = x_center.view(*input_shape)
        x_lower = x_lower.view(*input_shape)
        x_upper = x_upper.view(*input_shape)
    
    x_center = x_center.unsqueeze(0)
    x_lower = x_lower.unsqueeze(0)
    x_upper = x_upper.unsqueeze(0)
    
    if verbose:
        print("  Creating bounded model...")
        if input_shape:
            print(f"  Input shape: {input_shape}")
    
    bounded_model = BoundedModule(
        model, 
        x_center,  # Dummy input for shape inference
        bound_opts={
            'conv_mode': 'matrix',  # More accurate for small networks
            'verbosity': 1 if verbose else 0,
        },
        device=device
    )
    
    ptb = PerturbationLpNorm(
        norm=np.inf,
        x_L=x_lower,
        x_U=x_upper
    )
    
    bounded_input = BoundedTensor(x_center, ptb)
    
    all_verified = True
    any_unknown = False
    all_lower_bounds = []
    
    for clause_idx, (C, rhs) in enumerate(spec.constraints):
        if verbose:
            print(f"\n  Checking clause {clause_idx + 1}/{len(spec.constraints)}")
            print(f"    C shape: {C.shape}, rhs shape: {rhs.shape}")
        
        C_torch = torch.tensor(C, dtype=torch.float32, device=device)
        rhs_torch = torch.tensor(rhs, dtype=torch.float32, device=device)
        
        if verbose:
            print(f"    Wrapping model with spec (captured {len(C)} constraints)...")
            
        spec_model = ModelWithSpec(model, C_torch, rhs_torch)
        spec_model.eval()
        
        bounded_model = BoundedModule(
            spec_model, 
            x_center, 
            bound_opts={
                'conv_mode': 'matrix',
                'verbosity': 0,
            },
            device=device
        )
        
        if method == 'IBP':
            lb, ub = bounded_model.compute_bounds(
                x=(bounded_input,),
                method='IBP',
                C=None
            )
        elif method == 'CROWN':
            lb, ub = bounded_model.compute_bounds(
                x=(bounded_input,),
                method='backward',
                C=None
            )
        elif method == 'CROWN-Optimized' or optimize_alpha:
            lb, ub = bounded_model.compute_bounds(
                x=(bounded_input,),
                method='CROWN-Optimized',
                C=None
            )
        else:
            lb, ub = bounded_model.compute_bounds(
                x=(bounded_input,),
                method='backward',
                C=None
            )
        
        lb_val = lb.squeeze().item()
        
        if verbose:
            print(f"    Global Lower Bound of max_margin: {lb_val:.6f}")
        
        clause_refuted = lb_val > 0
        
        if clause_refuted:
            if verbose:
                print(f"    ✓ Clause {clause_idx + 1} refuted (impossible)!")
        else:
            if verbose:
                print(f"    ? Clause {clause_idx + 1} NOT refuted (possible)")
            all_verified = False
            
        all_lower_bounds.append(lb)
    
    if all_verified:
        if verbose:
            print(f"\n  ✓ All unsafe clauses refuted. Property Verified SAFE (UNSAT).")
        return 'verified', torch.cat([lb.unsqueeze(0) for lb in all_lower_bounds], dim=0)
    
    if verbose:
        print(f"\n  ✗ Could not refute all clauses")
        print(f"    This is an UNKNOWN result (incomplete verification)")
    
    combined_lb = torch.cat([lb.unsqueeze(0) for lb in all_lower_bounds], dim=0)
    
    return 'unknown', combined_lb


def verify_with_multiple_methods(model: nn.Module,
                                 spec: VNNLibSpec,
                                 device: torch.device,
                                 input_shape: Tuple[int, ...] = None,
                                 verbose: bool = True) -> Tuple[str, Optional[torch.Tensor]]:
    """
    Try multiple verification methods in order of increasing cost.
    
    Order:
    1. CROWN (fast, moderately tight)
    2. α-CROWN (slower, tighter bounds)
    
    Stops as soon as verification succeeds.
    """
    methods = [
        ('CROWN', False),        # Basic CROWN
        ('CROWN-Optimized', True)  # α-CROWN with optimization
    ]
    
    for method, optimize in methods:
        if verbose:
            print(f"\n{'='*50}")
            print(f"Trying {method} (optimize={optimize})...")
            print('='*50)
        
        result, lb = incomplete_verification(
            model, spec, device,
            input_shape=input_shape,
            method=method,
            optimize_alpha=optimize,
            verbose=verbose
        )
        
        if result == 'verified':
            return result, lb
    
    # None of the methods could verify
    return 'unknown', lb