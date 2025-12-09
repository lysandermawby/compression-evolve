#!/bin/sh

: << EOF
Downloading data from the wikipedia data dump
Currently downloads around 100MB of the data. To change this, edit the range in the curl command
EOF

# colour variables
RED="\033[0;31m"
NC="\033[0m"

# defining the url from which the data is downloaded
# Note that this data dump contains around 1GB of text
DATA_URL="https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream1.xml-p1p41242.bz2"


# directory where the data should be saved
DATA_DIR="./data/raw_data/"
mkdir -p "$DATA_DIR"
DOWNLOADED_FILE="$DATA_DIR/wiki_data.xml.bz2"

# downloading the data
curl -L -o "$DOWNLOADED_FILE" "$DATA_URL"

# unzipping this file
if ! command -v bunzip2; then
    echo "${RED}Error: bunzip2 not found${NC}"
    echo "Please install bzip2 to allow conversion from the bz2 format to an xml format"
    if command -v brew; then
        echo "This can be installed using homebrew by running the following command"
        echo "      brew install bzip2"
    else
        echo "Homebrew is not found. Please investigate how this can be installed"
    fi
    exit 1
fi

# defining the output file path
OUTPUT_FILE="$DATA_DIR/wiki_data.xml"

bunzip2 "$DOWNLOADED_FILE"

echo ""
echo "Successfully extracted $DOWNLOADED_FILE to $OUTPUT_FILE"

