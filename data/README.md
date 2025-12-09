# Data Preparation

This directory contains scripts and instructions for preparing text data for compression evolution.

## Quick Start

### Generate Sample Data

```bash
cd data

# Create a small 10MB sample for testing
python prepare_data.py --size small

# Create a medium 50MB sample
python prepare_data.py --size medium

# Use your own input file
python prepare_data.py --input /path/to/your/large_text_file.txt --size small
```

### Sample Sizes

- `tiny`: ~1MB (10k lines) - Fast testing
- `small`: ~10MB (100k lines) - Recommended for initial runs
- `medium`: ~50MB (500k lines) - Good balance
- `large`: ~200MB (2M lines) - Full evolution

## Data Sources

### Wikipedia Dumps (Recommended)

1. Download from: https://dumps.wikimedia.org/
2. Choose `enwiki` (English Wikipedia)
3. Download latest `enwiki-YYYYMM01-pages-articles.xml.bz2`
4. Extract and process:

```bash
# Example processing (adjust for your needs)
bunzip2 enwiki-*.xml.bz2
python process_wiki.py enwiki-*.xml > all_articles.txt
```

### Other Sources

Any large text corpus works:
- Project Gutenberg books
- News articles
- Technical documentation
- Code repositories (if treating as text)

## File Format

Text files should be:
- **Plain text** (UTF-8 encoding)
- **One article/document per file** OR **line-delimited**
- **Large enough** that algorithm overhead is negligible (≥10MB recommended)

## Notes

- **Small files** (<1MB): Algorithm overhead dominates, evolution optimizes code size
- **Medium files** (10-50MB): Good for development and testing
- **Large files** (100MB+): Best results, algorithm overhead negligible

The evolution will work with any size, but:
- Smaller files = faster iteration but less meaningful compression metrics
- Larger files = slower but more realistic compression evaluation

