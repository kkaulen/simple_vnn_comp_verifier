"""
Utility functions for the simple neural network verifier.

This module provides helper functions used across the verifier:
- Result writing
- Timing utilities
- Common tensor operations
"""

import time
from typing import Optional
import torch


def write_result(results_file: str, result: str, 
                 counterexample: Optional[torch.Tensor] = None,
                 adv_output: Optional[torch.Tensor] = None):
    """
    Write verification result to the results file in VNNCOMP format.
    
    Args:
        results_file: Path to the output file
        result: One of 'sat', 'unsat', or 'unknown'
        counterexample: If result is 'sat', the adversarial input [num_inputs]
        adv_output: If result is 'sat', the model output [num_outputs]
    """
    with open(results_file, 'w') as f:
        f.write(result)
        if result == 'sat' and counterexample is not None:
            f.write('\n(')
            # Write inputs
            flat_x = counterexample.flatten().detach().cpu().numpy()
            for i, val in enumerate(flat_x):
                f.write(f"(X_{i}  {val:.10f})\n")
            
            # Write outputs
            if adv_output is not None:
                flat_y = adv_output.flatten().detach().cpu().numpy()
                for i, val in enumerate(flat_y):
                    newline = '\n' if i > 0 else ''
                    f.write(f"{newline}(Y_{i}  {val:.10f})")
            f.write(')')
        f.write('\n')
    print(f"Result written to {results_file}: {result}")


class Timer:
    """
    Simple timer for tracking execution time of different phases.
    
    Usage:
        timer = Timer()
        timer.start('phase1')
        # ... do work ...
        timer.stop('phase1')
        timer.print_summary()
    """
    
    def __init__(self):
        self.times = {}
        self.starts = {}
    
    def start(self, name: str):
        """Start timing a named phase."""
        self.starts[name] = time.time()
    
    def stop(self, name: str):
        """Stop timing a named phase and record elapsed time."""
        if name in self.starts:
            elapsed = time.time() - self.starts[name]
            self.times[name] = self.times.get(name, 0) + elapsed
            del self.starts[name]
    
    def elapsed(self, name: str) -> float:
        """Get elapsed time for a phase."""
        return self.times.get(name, 0)
    
    def print_summary(self):
        """Print a summary of all recorded times."""
        print("\n=== Timing Summary ===")
        total = sum(self.times.values())
        for name, t in sorted(self.times.items(), key=lambda x: -x[1]):
            pct = 100 * t / total if total > 0 else 0
            print(f"  {name}: {t:.2f}s ({pct:.1f}%)")
        print(f"  Total: {total:.2f}s")
        print("=" * 22)


def get_device() -> torch.device:
    """
    Get the best available device (CUDA if available, else CPU).
    
    Returns:
        torch.device: The device to use for computation
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU device")
    return device


def check_timeout(start_time: float, timeout: float) -> bool:
    """
    Check if we've exceeded the timeout.
    
    Args:
        start_time: Time when verification started (from time.time())
        timeout: Maximum allowed time in seconds
        
    Returns:
        True if timeout exceeded, False otherwise
    """
    return time.time() - start_time > timeout
