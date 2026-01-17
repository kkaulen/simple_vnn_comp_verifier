# Simple Neural Network Verifier

A minimal, well-documented neural network verifier for tutorial purposes.

## Features

- **PGD Attack**: Attempts to find adversarial examples (counterexamples)
- **Incomplete Verification**: Uses auto_LiRPA to compute CROWN/α-CROWN bounds
- **VNNLIB Support**: Parses standard VNNLIB specification files
- **VNN Competition Interface**: Accepts standard VNN-COMP command-line arguments

## Installation

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

```bash
# Using the virtual environment
./venv/bin/python verify.py <category> <onnx_file> <vnnlib_file> <results_file> <timeout>
```

### Arguments

- `category`: Benchmark category (for logging purposes)
- `onnx_file`: Path to the ONNX neural network model
- `vnnlib_file`: Path to the VNNLIB specification file
- `results_file`: Path where results will be written
- `timeout`: Timeout in seconds

### Example

```bash
python verify.py acasxu model.onnx property.vnnlib result.txt 60
```

## Output

The verifier writes one of the following to the results file:

- `sat`: Specification violated (counterexample found)
- `unsat`: Specification verified (property holds)
- `unknown`: Could not determine (timeout or inconclusive)

## File Structure

```
simple_verifier/
├── verify.py           # Main entry point
├── vnnlib_parser.py    # VNNLIB file parsing
├── model_loader.py     # ONNX model loading
├── pgd_attack.py       # PGD attack implementation
├── incomplete.py       # Incomplete verification with auto_LiRPA
├── utils.py            # Utility functions
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## How It Works

1. **Load Model**: Convert ONNX to PyTorch using onnx2pytorch
2. **Parse Specification**: Extract input bounds and output constraints from VNNLIB
3. **PGD Attack**: Try to find counterexamples using gradient-based search
4. **Incomplete Verification**: If no counterexample, compute bounds using auto_LiRPA
5. **Result**: Report sat/unsat/unknown based on findings

## License

BSD 3-Clause License (same as alpha-beta-CROWN)
