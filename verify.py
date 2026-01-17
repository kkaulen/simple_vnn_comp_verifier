#!/usr/bin/env python3
"""
Simple Neural Network Verifier - Main Entry Point

This verifier provides:
1. PGD Attack: Robust counterexample search
2. Incomplete Verification: Sound bound propagation using auto_LiRPA

Usage:
    python verify.py <category> <onnx_file> <vnnlib_file> <results_file> <timeout>
OR
    python verify.py <category> <instances.csv> [results.csv]

License: BSD 3-Clause
"""

import argparse
import sys
import time
import signal
import torch
import os
import csv
from typing import Tuple

# Import modules
from vnnlib_parser import parse_vnnlib
from model_loader import load_onnx_model
from pgd_attack import pgd_attack, check_counterexample
from incomplete import verify_with_multiple_methods
from utils import write_result, Timer, get_device, check_timeout

def verify_instance(onnx_file: str, 
                   vnnlib_file: str, 
                   timeout: int, 
                   results_file: str = None) -> Tuple[str, float]:
    """
    Run verification for a single instance.
    
    Returns:
        Tuple of (result_string, elapsed_time)
    """
    global timed_out
    timed_out = False
    
    # Initialize timer
    timer = Timer()
    start_time = time.time()
    
    # Set up timeout handler
    timeout_enabled = False
    try:
        # Reset signal handler to ensure it's clean
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
        timeout_enabled = True
    except (AttributeError, ValueError):
        print("Warning: Timeout signal not supported on this platform")
    
    result_str = 'unknown'
    
    try:
        # Get compute device
        device = get_device()
        
        # ----------------------------
        # Load the ONNX model
        # ----------------------------
        timer.start('load_model')
        print(f"\n[PHASE] Loading ONNX model...")
        
        try:
            model, input_shape = load_onnx_model(onnx_file)
        except Exception as e:
            print(f"Error loading model: {e}")
            if results_file: write_result(results_file, 'unknown')
            return 'unknown', time.time() - start_time
        
        timer.stop('load_model')
        
        # ----------------------------
        # Parse VNNLIB specification
        # ----------------------------
        timer.start('parse_spec')
        print(f"\n[PHASE] Parsing VNNLIB specification...")
        
        try:
            spec = parse_vnnlib(vnnlib_file)
        except Exception as e:
            print(f"Error parsing VNNLIB: {e}")
            if results_file: write_result(results_file, 'unknown')
            return 'unknown', time.time() - start_time
        
        # Validate specification matches model
        expected_inputs = 1
        for dim in input_shape:
            expected_inputs *= dim
        
        if spec.num_inputs != expected_inputs:
            print(f"Warning: VNNLIB expects {spec.num_inputs} inputs, "
                  f"but model has {expected_inputs} (shape {input_shape})")
        
        timer.stop('parse_spec')
        
        # Check timeout
        if check_timeout(start_time, timeout):
            print("Timeout before attack phase")
            if results_file: write_result(results_file, 'unknown')
            return 'unknown', time.time() - start_time
        
        # ----------------------------
        # Run PGD Attack
        # ----------------------------
        timer.start('pgd_attack')
        print("\n[PHASE] Running PGD attack (searching for counter-example)...")
        
        # Compute remaining time for attack
        elapsed = time.time() - start_time
        attack_timeout = max(10, (timeout - elapsed) * 0.3)  # 30% of remaining time
        
        num_restarts = 50
        num_steps = 100
        
        found_cex, adv_input, adv_output = pgd_attack(
            model, spec, device,
            input_shape=input_shape,
            num_restarts=num_restarts,
            num_steps=num_steps,
            verbose=True
        )
        
        timer.stop('pgd_attack')
        
        if found_cex:
            if check_counterexample(model, spec, adv_input, device, input_shape=input_shape):
                print("\n" + "=" * 60)
                print("RESULT: sat (counterexample found)")
                print("=" * 60)
                if results_file: 
                    write_result(results_file, 'sat', adv_input, adv_output)
                timer.print_summary()
                return 'sat', time.time() - start_time
            else:
                print("Warning: PGD found candidate but verification failed")
        
        # Check timeout
        if check_timeout(start_time, timeout):
            print("Timeout after attack phase")
            if results_file: write_result(results_file, 'unknown')
            timer.print_summary()
            return 'unknown', time.time() - start_time
        
        # ----------------------------
        # Run Incomplete Verification
        # ----------------------------
        timer.start('incomplete')
        print("\n[PHASE] Running incomplete verification (computing bounds)...")
        
        result, lower_bounds = verify_with_multiple_methods(
            model, spec, device,
            input_shape=input_shape,
            verbose=True
        )
        
        timer.stop('incomplete')
        
        # ----------------------------
        # Results Output
        # ----------------------------
        if result == 'verified':
            print("\n" + "*" * 60)
            print("  RESULT: unsat (property verified safe)")
            print("*" * 60)
            if results_file: write_result(results_file, 'unsat')
            result_str = 'unsat'
        else:
            print("\n" + "?" * 60)
            print("  RESULT: unknown (could not verify safety)")
            print("?" * 60)
            if results_file: write_result(results_file, 'unknown')
            result_str = 'unknown'
        
        timer.print_summary()
        return result_str, time.time() - start_time
        
    except TimeoutError:
        print("Verification timed out")
        if results_file: write_result(results_file, 'unknown')
        return 'unknown', time.time() - start_time
        
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        if results_file: write_result(results_file, 'unknown')
        return 'error', time.time() - start_time
        
    finally:
        # Cancel timeout alarm
        if timeout_enabled:
            signal.alarm(0)



timed_out = False


def timeout_handler(signum, frame):
    """Handle timeout signal."""
    global timed_out
    timed_out = True
    print("\n⏰ TIMEOUT REACHED!")
    raise TimeoutError("Verification timeout")


def parse_args():
    """
    Parse command-line arguments.
    
    This follows the VNN Competition interface:
    - category: Benchmark category (for logging)
    - onnx_file: Path to ONNX neural network model
    - vnnlib_file: Path to VNNLIB specification
    - results_file: Where to write the result
    - timeout: Maximum time in seconds
    """
    parser = argparse.ArgumentParser(
        description="Simple Neural Network Verifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Results:
  sat     - Counterexample found (property violated)
  unsat   - Property verified (holds for all inputs)
  unknown - Could not determine (timeout or inconclusive)

Example:
  python verify.py acasxu model.onnx prop.vnnlib result.txt 60
        """
    )
    parser.add_argument("category", help="Benchmark category (for logging)")
    parser.add_argument("onnx_file", help="Path to ONNX model file OR instances.csv")
    parser.add_argument("vnnlib_file", nargs='?', help="Path to VNNLIB specification file (or results file if csv used)")
    parser.add_argument("results_file", nargs='?', help="Path to output results file")
    parser.add_argument("timeout", nargs='?', type=int, help="Timeout in seconds")
    
    args = parser.parse_args()
    
    # Print configuration
    print("\n" + "=" * 60)
    print("       Simple Neural Network Verifier (Bulk Mode)" if args.onnx_file.endswith('.csv') else "       Simple Neural Network Verifier")
    print("=" * 60)
    print(f"Category:     {args.category}")
    print(f"ONNX File:    {args.onnx_file}")
    if not args.onnx_file.endswith('.csv'):
        print(f"VNNLIB File:  {args.vnnlib_file}")
        print(f"Results File: {args.results_file}")
        print(f"Timeout:      {args.timeout}s")
    else:
        results = args.vnnlib_file if args.vnnlib_file else 'results.csv'
        print(f"Results File: {results}")
    print("=" * 60)
    
    return args


def main():
    """
    Main verification pipeline.
    """
    # Parse arguments
    args = parse_args()
    
    # Check if we are in bulk mode (CSV file provided)
    if args.onnx_file.endswith('.csv'):
        csv_file = args.onnx_file
        results_file = args.vnnlib_file if args.vnnlib_file else 'results.csv'
        
        base_dir = os.path.dirname(csv_file)
        
        # Read instances
        instances = []
        try:
            with open(csv_file, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row or row[0].startswith('#'): continue
                    instances.append(row)
        except Exception as e:
            print(f"Error reading CSV file: {e}")
            return 1
            
        print(f"Found {len(instances)} instances.")
        
        # Prepare results output
        with open(results_file, 'w') as f:
            f.write(f"onnx,vnnlib,result,time\n")
            
        # Run loop
        total_start = time.time()
        
        for idx, row in enumerate(instances):
            if len(row) < 3:
                print(f"Skipping invalid row: {row}")
                continue
                
            onnx_rel, vnnlib_rel, timeout_str = row[0], row[1], row[2]
            
            # Resolve paths
            onnx_path = os.path.join(base_dir, onnx_rel)
            vnnlib_path = os.path.join(base_dir, vnnlib_rel)
            try:
                instance_timeout = int(float(timeout_str)) # Handle string conversion
            except:
                instance_timeout = 100
            
            print(f"\n{'#'*60}")
            print(f"Instance {idx+1}/{len(instances)}: {onnx_rel}")
            print(f"{'#'*60}")
            
            # Run verification
            # we pass None for results_file to avoid overwriting single files, 
            # unless we want individual result files? Defaulting to None for bulk.
            res, elapsed = verify_instance(onnx_path, vnnlib_path, instance_timeout, None)
            
            # Write to summary CSV
            with open(results_file, 'a') as f:
                f.write(f"{onnx_rel},{vnnlib_rel},{res},{elapsed:.4f}\n")
                
            print(f"Instance Result: {res} ({elapsed:.2f}s)")
            
        total_elapsed = time.time() - total_start
        print("\n" + "=" * 60)
        print(f"Bulk Verification Completed in {total_elapsed:.2f}s")
        print(f"Results saved to {results_file}")
        print("=" * 60)
        return 0
        
    else:
        # Single instance mode
        if not args.vnnlib_file or not args.results_file or args.timeout is None:
            print("Error: For single instance mode, please provide all arguments:")
            print("  <category> <onnx_file> <vnnlib_file> <results_file> <timeout>")
            return 1
            
        res, elapsed = verify_instance(args.onnx_file, 
                                     args.vnnlib_file, 
                                     args.timeout, 
                                     results_file=args.results_file)
        return 0 if res in ['sat', 'unsat'] else 1


if __name__ == '__main__':
    sys.exit(main())

