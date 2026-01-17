"""
VNNLIB Parser for the simple neural network verifier.

VNNLIB is a standard format for specifying neural network verification problems.
This module parses VNNLIB files and extracts:
- Input variable bounds (box constraints)
- Output constraints (linear inequalities in DNF form)

VNNLIB Format Overview:
-----------------------
1. Variable declarations:
   (declare-const X_0 Real)  ; Input variable 0
   (declare-const Y_0 Real)  ; Output variable 0

2. Input constraints (bounds):
   (assert (>= X_0 0.0))     ; X_0 >= 0.0
   (assert (<= X_0 1.0))     ; X_0 <= 1.0

3. Output constraints:
   (assert (<= Y_0 Y_1))     ; Y_0 <= Y_1 (equivalently: Y_0 - Y_1 <= 0)
   
   Or in DNF (disjunctive normal form):
   (assert (or (and (<= Y_0 Y_1) (<= Y_0 Y_2))
               (and (<= Y_3 Y_0))))

The output constraints are converted to matrix form: C @ y <= rhs
where y is the output vector of the neural network.
"""

import re
import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class VNNLibSpec:
    """
    Parsed VNNLIB specification.
    
    Attributes:
        num_inputs: Number of input variables
        num_outputs: Number of output variables
        input_lower: Lower bounds for each input [num_inputs]
        input_upper: Upper bounds for each input [num_inputs]
        constraints: List of (C_matrix, rhs_vector) tuples representing output constraints
                    Each tuple is an AND clause; the list represents OR of these clauses
    """
    num_inputs: int
    num_outputs: int
    input_lower: np.ndarray
    input_upper: np.ndarray
    constraints: List[Tuple[np.ndarray, np.ndarray]]  # List of (C, rhs) for each OR clause


def read_statements(vnnlib_filename: str) -> List[str]:
    """
    Read a VNNLIB file and return a list of complete statements.
    
    This function:
    - Removes comments (starting with ;)
    - Combines multi-line statements
    - Normalizes whitespace
    
    Args:
        vnnlib_filename: Path to the VNNLIB file
        
    Returns:
        List of complete VNNLIB statements
    """
    with open(vnnlib_filename, 'r') as f:
        lines = f.readlines()
    
    # Strip whitespace and filter empty lines
    lines = [line.strip() for line in lines]
    
    # Combine lines and handle multi-line statements
    open_parens = 0
    statements = []
    current_stmt = ''
    
    for line in lines:
        # Remove comments (everything after ;)
        comment_idx = line.find(';')
        if comment_idx != -1:
            line = line[:comment_idx].rstrip()
        
        if not line:
            continue
        
        # Count parentheses to handle multi-line statements
        open_parens += line.count('(') - line.count(')')
        
        # Add space between lines
        current_stmt += (' ' if current_stmt else '') + line
        
        # If parentheses are balanced, we have a complete statement
        if open_parens == 0 and current_stmt:
            statements.append(current_stmt)
            current_stmt = ''
    
    # Handle any remaining statement
    if current_stmt:
        statements.append(current_stmt)
    
    # Normalize whitespace
    statements = [' '.join(s.split()) for s in statements]
    # Remove space after ( and before )
    statements = [s.replace('( ', '(').replace(' )', ')') for s in statements]
    
    return statements


def parse_vnnlib(vnnlib_filename: str) -> VNNLibSpec:
    """
    Parse a VNNLIB file and extract the specification.
    
    This is a simplified parser that handles:
    - Variable declarations (X_i for inputs, Y_i for outputs)
    - Input box constraints
    - Output linear constraints in simple or DNF form
    
    Args:
        vnnlib_filename: Path to the VNNLIB file
        
    Returns:
        VNNLibSpec containing the parsed specification
    """
    statements = read_statements(vnnlib_filename)
    
    # Regular expressions for parsing
    # Match: (declare-const X_0 Real) or (declare-const Y_0 Real)
    re_declare = re.compile(r'^\(declare-const (X|Y)_(\d+) Real\)$')
    
    # Match: (assert (<= X_0 1.0)) or (assert (>= X_0 0.0))
    re_simple_assert = re.compile(r'^\(assert \((<=|>=) (\S+) (\S+)\)\)$')
    
    # First pass: count inputs and outputs
    num_inputs = 0
    num_outputs = 0
    
    for stmt in statements:
        match = re_declare.match(stmt)
        if match:
            var_type, var_idx = match.groups()
            idx = int(var_idx)
            if var_type == 'X':
                num_inputs = max(num_inputs, idx + 1)
            else:  # Y
                num_outputs = max(num_outputs, idx + 1)
    
    print(f"VNNLIB: {num_inputs} inputs, {num_outputs} outputs")
    
    # Initialize input bounds with infinity
    input_lower = np.full(num_inputs, -np.inf)
    input_upper = np.full(num_inputs, np.inf)
    
    # Collect output constraints
    # We distinguish between "simple" top-level assertions (implicitly ANDed)
    # and complex assertions (OR blocks).
    simple_output_constraints = []  # List of (C, rhs) single-row tuples
    complex_output_constraints = [] # List of (C, rhs) tuples (OR clauses)
    
    # Second pass: parse constraints
    for stmt in statements:
        # Skip declarations
        if re_declare.match(stmt):
            continue
        
        # Try to match simple assertion (input constraint or simple output constraint)
        match = re_simple_assert.match(stmt)
        if match:
            op, first, second = match.groups()
            
            # Check if it's an input constraint
            if first.startswith('X_'):
                idx = int(first[2:])
                value = float(second)
                if op == '<=':
                    input_upper[idx] = min(input_upper[idx], value)
                else:  # >=
                    input_lower[idx] = max(input_lower[idx], value)
            elif second.startswith('X_'):
                idx = int(second[2:])
                value = float(first)
                if op == '<=':  # value <= X_i means X_i >= value
                    input_lower[idx] = max(input_lower[idx], value)
                else:  # value >= X_i means X_i <= value
                    input_upper[idx] = min(input_upper[idx], value)
            else:
                # Output constraint: parse and add to simple list
                C, rhs = parse_output_comparison(op, first, second, num_outputs)
                simple_output_constraints.append((C, rhs))
            continue
        
        # Try to parse complex assertions (DNF format)
        if stmt.startswith('(assert '):
            inner = stmt[8:-1]  # Remove "(assert " and ")"
            parsed = parse_complex_constraint(inner, num_outputs)
            complex_output_constraints.extend(parsed)
    
    # Validate input bounds
    for i in range(num_inputs):
        if input_lower[i] == -np.inf or input_upper[i] == np.inf:
            print(f"Warning: Input X_{i} has unbounded range: [{input_lower[i]}, {input_upper[i]}]")
        if input_lower[i] > input_upper[i]:
            raise ValueError(f"Invalid input bounds for X_{i}: [{input_lower[i]}, {input_upper[i]}]")
    
    # Combine all simple output constraints into one AND clause
    final_constraints = []
    
    if len(simple_output_constraints) > 0:
        combined_C = []
        combined_rhs = []
        for C, rhs in simple_output_constraints:
            combined_C.append(C[0])
            combined_rhs.append(rhs[0])
        
        final_constraints.append((np.array(combined_C), np.array(combined_rhs)))
        
    # Add complex constraints (each is an OR clause)
    final_constraints.extend(complex_output_constraints)
    
    print(f"VNNLIB: {len(final_constraints)} OR clause(s) in output constraint")
    
    return VNNLibSpec(
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        input_lower=input_lower,
        input_upper=input_upper,
        constraints=final_constraints
    )


def parse_output_comparison(op: str, first: str, second: str, 
                           num_outputs: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse a single output comparison and convert to matrix form.
    
    Forms handled:
    - Y_i <= Y_j  =>  [0...1...-1...0] @ y <= 0  (1 at pos i, -1 at pos j)
    - Y_i <= c    =>  [0...1...0] @ y <= c
    - c <= Y_i    =>  [0...-1...0] @ y <= -c
    - Y_i >= Y_j  =>  same as Y_j <= Y_i
    - Y_i >= c    =>  same as c <= Y_i
    
    Returns:
        (C, rhs) where C @ y <= rhs represents the constraint
    """
    # Normalize >= to <= by swapping operands
    if op == '>=':
        first, second = second, first
    
    # Now we have first <= second
    C = np.zeros((1, num_outputs))
    rhs = np.zeros(1)
    
    if first.startswith('Y_') and second.startswith('Y_'):
        # Y_i <= Y_j  =>  Y_i - Y_j <= 0
        idx1 = int(first[2:])
        idx2 = int(second[2:])
        C[0, idx1] = 1.0
        C[0, idx2] = -1.0
        rhs[0] = 0.0
    elif first.startswith('Y_'):
        # Y_i <= c
        idx = int(first[2:])
        C[0, idx] = 1.0
        rhs[0] = float(second)
    elif second.startswith('Y_'):
        # c <= Y_j  =>  -Y_j <= -c
        idx = int(second[2:])
        C[0, idx] = -1.0
        rhs[0] = -float(first)
    else:
        raise ValueError(f"Cannot parse constraint: {first} {op} {second}")
    
    return C, rhs


def parse_complex_constraint(expr: str, num_outputs: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Parse a complex constraint expression (potentially DNF).
    
    Handles:
    - Simple comparison: (<= Y_0 Y_1)
    - AND clause: (and (<= Y_0 Y_1) (<= Y_0 Y_2))
    - OR of ANDs: (or (and ...) (and ...))
    
    Returns:
        List of (C, rhs) tuples, one per OR clause
    """
    expr = expr.strip()
    
    # Check for OR at top level
    if expr.startswith('(or '):
        # Extract AND clauses
        inner = expr[4:-1]  # Remove "(or " and ")"
        and_clauses = extract_and_clauses(inner)
        results = []
        for clause in and_clauses:
            C, rhs = parse_and_clause(clause, num_outputs)
            results.append((C, rhs))
        return results
    
    # Check for AND at top level
    elif expr.startswith('(and '):
        C, rhs = parse_and_clause(expr, num_outputs)
        return [(C, rhs)]
    
    # Simple comparison
    elif expr.startswith('(<=') or expr.startswith('(>='):
        # Parse: (<= first second) or (>= first second)
        parts = expr[1:-1].split()
        op, first, second = parts[0], parts[1], parts[2]
        C, rhs = parse_output_comparison(op, first, second, num_outputs)
        return [(C, rhs)]
    
    else:
        print(f"Warning: Could not parse constraint: {expr}")
        return []


def extract_and_clauses(expr: str) -> List[str]:
    """
    Extract individual AND clauses from an OR expression.
    
    Input: "(and (<= Y_0 Y_1))(and (<= Y_2 Y_3))"
    Output: ["(and (<= Y_0 Y_1))", "(and (<= Y_2 Y_3))"]
    """
    clauses = []
    depth = 0
    current = ''
    
    for char in expr:
        if char == '(':
            if depth == 0 and current.strip():
                clauses.append(current.strip())
                current = ''
            depth += 1
        elif char == ')':
            depth -= 1
        
        current += char
        
        if depth == 0 and current.strip():
            clauses.append(current.strip())
            current = ''
    
    if current.strip():
        clauses.append(current.strip())
    
    return [c for c in clauses if c.startswith('(and ') or c.startswith('(<=') or c.startswith('(>=')]


def parse_and_clause(expr: str, num_outputs: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse an AND clause and return combined (C, rhs) matrix.
    
    Input: "(and (<= Y_0 Y_1) (<= Y_0 Y_2))"
    Output: C matrix with one row per comparison, corresponding rhs vector
    """
    if expr.startswith('(and '):
        inner = expr[5:-1]  # Remove "(and " and ")"
    else:
        inner = expr
    
    # Extract individual comparisons
    comparisons = []
    depth = 0
    current = ''
    
    for char in inner:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        
        current += char
        
        if depth == 0 and current.strip():
            if current.strip().startswith('('):
                comparisons.append(current.strip())
            current = ''
    
    # Parse each comparison
    C_rows = []
    rhs_vals = []
    
    for comp in comparisons:
        if comp.startswith('(<=') or comp.startswith('(>='):
            parts = comp[1:-1].split()
            op, first, second = parts[0], parts[1], parts[2]
            C, rhs = parse_output_comparison(op, first, second, num_outputs)
            C_rows.append(C[0])
            rhs_vals.append(rhs[0])
    
    if C_rows:
        return np.array(C_rows), np.array(rhs_vals)
    else:
        return np.zeros((0, num_outputs)), np.zeros(0)


# Test function
if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        spec = parse_vnnlib(sys.argv[1])
        print(f"\nParsed specification:")
        print(f"  Inputs: {spec.num_inputs}")
        print(f"  Outputs: {spec.num_outputs}")
        print(f"  Input bounds: [{spec.input_lower[:5]}..., {spec.input_upper[:5]}...]")
        print(f"  Number of OR clauses: {len(spec.constraints)}")
        for i, (C, rhs) in enumerate(spec.constraints):
            print(f"  Clause {i}: C shape {C.shape}, rhs shape {rhs.shape}")
