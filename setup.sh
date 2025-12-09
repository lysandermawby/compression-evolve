#!/bin/sh

: << EOF
Establishes a working environment
Does package installation and takes entries on the .env file
EOF

RED="\033[0;31m"
GREEN="\033[0;32m"
NC="\033[0m"

if ! command -v uv; then
    echo "${RED}Warning: uv is not available${NC}"
    echo "Install this by using the following command:"
    echo "      brew install uv"
    exit 1
else
    echo "${GREEN}Success: uv is available${NC}"
fi

# exporting all variables from the .env file
set -a
source .env
set +a

# Clone Shinka if not already present
# Shinka is not on PyPI, so we need to clone it from GitHub
if ! command -v git; then
    echo "${RED}Warning: git is not available on this system${NC}"
    echo "How did you manage to install this repository? You likely have path configuration issues"
    echo "To install git, go to: https://git-scm.com/install/"
    exit 1
fi

if [ ! -d "shinka" ]; then
    echo "Cloning ShinkaEvolve/shinka subdirectory..."
    git clone --filter=blob:none --sparse https://github.com/SakanaAI/ShinkaEvolve.git ShinkaEvolve_temp
    cd ShinkaEvolve_temp
    git sparse-checkout set shinka
    cd ..
    # Move the shinka directory to project root
    mv ShinkaEvolve_temp/shinka ./shinka
    # Clean up the temporary clone
    rm -rf ShinkaEvolve_temp
    echo "${GREEN}Successfully cloned shinka subdirectory${NC}"
else
    echo "${GREEN}shinka directory already exists, skipping clone${NC}"
fi

# Create virtual environment with Python 3.11
echo "Creating virtual environment..."
uv venv --python 3.11

# Install all dependencies (including shinka) via uv sync
# This reads pyproject.toml and installs everything in one go
echo "Installing dependencies..."
uv sync

echo ""
echo "${GREEN}Setup complete!${NC}"
echo "To activate the environment, run:"
echo "  source .venv/bin/activate"
