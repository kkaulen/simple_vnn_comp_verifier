"""
PGD Attack for the simple neural network verifier.

This module implements Projected Gradient Descent (PGD) attack to search for
adversarial examples (counterexamples) that violate the verification property.

PGD Attack Overview:
-------------------
1. Start with an initial point within the input bounds
2. Iteratively perturb the input to maximize violation of the property
3. Project back to the valid input region after each step
4. If we find a point that violates the property, we have a counterexample

The property is specified as: C @ y <= rhs (must hold for all valid inputs)
A counterexample exists if we find x such that: max(C @ model(x) - rhs) > 0
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, List
from tqdm import tqdm

from vnnlib_parser import VNNLibSpec


def pgd_attack(model: nn.Module,
               spec: VNNLibSpec,
               device: torch.device,
               input_shape: Tuple[int, ...] = None,
               num_restarts: int = 20,
               num_steps: int = 100,
               step_size: Optional[float] = None,
               verbose: bool = True) -> Tuple[bool, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Run PGD attack to find counterexamples.
    
    The attack tries to find an input x within the bounds [x_L, x_U] such that
    the output y = model(x) violates at least one output constraint.
    
    Args:
        model: PyTorch neural network model
        spec: Parsed VNNLIB specification
        device: Torch device (CPU or CUDA)
        num_restarts: Number of random restarts
        num_steps: Number of PGD iterations per restart
        step_size: Step size for gradient updates (auto if None)
        verbose: Print progress
        
    Returns:
        Tuple of:
        - found: True if counterexample found
        - adv_input: Adversarial input if found, else None
        - adv_output: Model output on adversarial input if found, else None
    """
    # Move model to device and set to eval mode
    model = model.to(device)
    model.eval()
    
    # Freeze all parameters (we're not training the model)
    for param in model.parameters():
        param.requires_grad_(False)
    
    # Get input bounds
    x_lower = torch.tensor(spec.input_lower, dtype=torch.float32, device=device)
    x_upper = torch.tensor(spec.input_upper, dtype=torch.float32, device=device)
    
    # Compute step size if not provided (typical: 2/255 or 2% of range)
    if step_size is None:
        step_size = (x_upper - x_lower).max().item() * 0.02
    
    if verbose:
        print(f"\nRunning PGD attack:")
        print(f"  Restarts: {num_restarts}")
        print(f"  Steps per restart: {num_steps}")
        print(f"  Step size: {step_size:.4f}")
        if input_shape:
            print(f"  Input shape: {input_shape}")
    
    constraints = spec.constraints
    
    # We want to find a point satisfying constraints (margin <= 0)
    # Best margin is the minimum of max_margin over restarts
    best_margin = float('inf') 
    best_input = None
    
    iterator = tqdm(range(num_restarts), desc="PGD Restarts", disable=not verbose)
    
    for restart in iterator:
        # Initialize with random point in the input bounds
        x = (x_lower + torch.rand_like(x_lower) * (x_upper - x_lower)).unsqueeze(0)
        x.requires_grad_(True)
        
        for step in range(num_steps):
            # Forward pass - reshape input if needed
            if input_shape:
                x_shaped = x.view(1, *input_shape)
            else:
                x_shaped = x
            y = model(x_shaped)
            
            found_clause_idx = -1
            
            for i, (C, rhs) in enumerate(constraints):
                C_torch = torch.tensor(C, dtype=torch.float32, device=device)
                rhs_torch = torch.tensor(rhs, dtype=torch.float32, device=device)
                
                # Compute C @ y - rhs
                margins = torch.matmul(C_torch, y.squeeze()) - rhs_torch
                max_margin = margins.max().item()
                
                # Track best margin (closest to <= 0)
                if max_margin < best_margin:
                    best_margin = max_margin
                    best_input = x.detach().clone()
                
                if max_margin <= 0:
                    found_clause_idx = i
                    break
            
            if found_clause_idx >= 0:
                found_cex = True
                # Verify it's actually in bounds
                x_clipped = torch.clamp(x, x_lower, x_upper)
                
                with torch.no_grad():
                    if input_shape:
                        x_clipped_shaped = x_clipped.view(1, *input_shape)
                    else:
                        x_clipped_shaped = x_clipped
                    y_verify = model(x_clipped_shaped)
                    
                    # Check the satisfied clause again
                    C, rhs = constraints[found_clause_idx]
                    C_torch = torch.tensor(C, dtype=torch.float32, device=device)
                    rhs_torch = torch.tensor(rhs, dtype=torch.float32, device=device)
                    margins = torch.matmul(C_torch, y_verify.squeeze()) - rhs_torch
                    
                    if margins.max() <= 0:
                        if verbose:
                            print(f"\n  ✓ Counterexample found at restart {restart+1}, step {step+1}!")
                            print(f"    Max margin: {margins.max().item():.6f}")
                        return True, x_clipped.squeeze(0).detach(), y_verify.squeeze(0).detach()
                    else:
                        found_cex = False # False alarm from precision/clipping
            
            total_loss = torch.tensor(0.0, device=device, requires_grad=True)
            
    
            
            clause_losses = []
            for C, rhs in constraints:
                C_torch = torch.tensor(C, dtype=torch.float32, device=device)
                rhs_torch = torch.tensor(rhs, dtype=torch.float32, device=device)
                margins = torch.matmul(C_torch, y.squeeze()) - rhs_torch
                

                loss_clause = torch.nn.functional.relu(margins).sum()
                clause_losses.append(loss_clause)
            
            total_loss = torch.stack(clause_losses).min()
            
            total_loss.backward()
            
            with torch.no_grad():
                grad_sign = x.grad.sign()
                x_new = x - step_size * grad_sign  # Minimize loss = maximize margin
                
                # Project to valid bounds
                x_new = torch.clamp(x_new, x_lower, x_upper)
                
                x = x_new.detach().requires_grad_(True)
        
        iterator.set_postfix({'best_margin': f'{best_margin:.4f}'})
    
    if verbose:
        print(f"\n  ✗ No counterexample found (best margin: {best_margin:.4f})")
    
    return False, None, None


def check_counterexample(model: nn.Module,
                        spec: VNNLibSpec,
                        x: torch.Tensor,
                        device: torch.device,
                        input_shape: Tuple[int, ...] = None) -> bool:
    """
    Verify that a given input x is actually a counterexample.
    
    Returns True if x violates the property (i.e., is a valid counterexample).
    """
    model = model.to(device)
    model.eval()
    
    x_lower = torch.tensor(spec.input_lower, dtype=torch.float32, device=device)
    x_upper = torch.tensor(spec.input_upper, dtype=torch.float32, device=device)
    
    x = x.to(device)
    
    if not (torch.all(x >= x_lower - 1e-6) and torch.all(x <= x_upper + 1e-6)):
        print("Counterexample check: Input out of bounds")
        return False
    
    x = torch.clamp(x, x_lower, x_upper)
    
    # Reshape if needed
    if input_shape:
        x_shaped = x.view(*input_shape).unsqueeze(0)
    else:
        x_shaped = x.unsqueeze(0) if x.dim() == 1 else x
    
    # Run model
    with torch.no_grad():
        y = model(x_shaped)
        y = y.squeeze()
    
    for i, (C, rhs) in enumerate(spec.constraints):
        C_torch = torch.tensor(C, dtype=torch.float32, device=device)
        rhs_torch = torch.tensor(rhs, dtype=torch.float32, device=device)
        
        margins = torch.matmul(C_torch, y) - rhs_torch
        max_margin = margins.max().item()
        
        if max_margin <= 0:
            # All constraints in this clause are satisfied!
            print(f"Counterexample check: Clause {i} satisfied (max margin: {max_margin:.6f})")
            print("Counterexample check: Valid counterexample!")
            return True
    
    # No clause satisfied
    print("Counterexample check: Not a valid counterexample (constraints not satisfied)")
    return False