TOOL_NAME=super-simple-vnncomp
VERSION_STRING=v1

if [ "$1" != ${VERSION_STRING} ]; then
	echo "Expected first argument (version string) '$VERSION_STRING', got '$1'"
	exit 1
fi

echo "Installing $TOOL_NAME"
TOOL_DIR=$(dirname $(dirname $(realpath $0)))

python3 -m venv ${TOOL_DIR}/venv
source ${TOOL_DIR}/venv/bin/activate

pip install --upgrade pip
pip3 install -r ${TOOL_DIR}/requirements.txt


