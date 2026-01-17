#!/bin/bash

VERSION_STRING=v1

# check arguments
if [ "$1" != ${VERSION_STRING} ]; then
	echo "Expected first argument (version string) '$VERSION_STRING', got '$1'"
	exit 1
fi

CATEGORY=$2
ONNX_FILE=$3
VNNLIB_FILE=$4
RESULTS_FILE=$5
TIMEOUT=$6

echo
echo "Running benchmark instance in category '$CATEGORY' with onnx file '$ONNX_FILE', vnnlib file '$VNNLIB_FILE', results file $RESULTS_FILE, and timeout $TIMEOUT"

TOOL_DIR=$(dirname $(dirname $(realpath $0)))

# Remove old results file.
rm $RESULTS_FILE

export PYTHONPATH=${TOOL_DIR}

# run the tool
${TOOL_DIR}/venv/bin/python3 ${TOOL_DIR}/verify.py "$CATEGORY" "$ONNX_FILE" "$VNNLIB_FILE" "$RESULTS_FILE" "$TIMEOUT"
EXIT_CODE=$?
echo "exit code: ${EXIT_CODE}"