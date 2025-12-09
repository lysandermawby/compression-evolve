"""
Evaluator for text compression task.
Tests compression algorithms on text data and scores based on compression efficiency.
"""

import os
import pickle
import click
from typing import Tuple, Optional, List, Dict, Any

from shinka.core import run_shinka_eval


def calculate_compressed_size(compressed_data, program_path: str) -> int:
    """
    Calculate the actual size of compressed data in bytes.
    
    Uses pickle to serialize the compressed data structure, which works for any
    Python data type (tuples, bytes, lists, custom objects, etc.).
    
    Also includes the size of the compression algorithm itself as overhead,
    since the decompressor code must be included with the compressed data.
    
    Args:
        compressed_data: The compressed data (any Python object)
        program_path: Path to the compression program (for algorithm overhead)
        
    Returns:
        Total size in bytes (compressed data + algorithm overhead)
    """
    # Size of the compressed data itself
    data_size = len(pickle.dumps(compressed_data, protocol=pickle.HIGHEST_PROTOCOL))
    
    # Size of the compression algorithm (as overhead)
    # In a real scenario, you'd need to include the decompressor with the data
    with open(program_path, 'rb') as f:
        algorithm_size = len(f.read())
    
    # Total size = data + algorithm
    # Note: For very large files, algorithm overhead becomes negligible
    # For small files, it's very significant
    total_size = data_size + algorithm_size
    
    return total_size


def calculate_similarity_score(original: str, decompressed: str) -> float:
    """
    Calculate a similarity score between original and decompressed text.
    Returns 1.0 for perfect match, decreasing based on character error rate.
    
    Uses a smooth penalty that allows partial credit for near-matches.
    """
    if original == decompressed:
        return 1.0
    
    # Calculate character error rate
    min_len = min(len(original), len(decompressed))
    max_len = max(len(original), len(decompressed))
    
    if max_len == 0:
        return 0.0
    
    # Count matching characters at corresponding positions
    matches = sum(1 for i in range(min_len) if original[i] == decompressed[i])
    
    # Calculate error rate (accounts for length difference too)
    error_rate = 1.0 - (matches / max_len)
    
    # Smooth penalty: small errors get high partial credit
    # error_rate=0.0 -> 1.0 (perfect)
    # error_rate=0.01 -> 0.9 (99% correct = 90% credit)
    # error_rate=0.1 -> 0.5 (90% correct = 50% credit)
    # error_rate=1.0 -> 0.0 (totally wrong)
    similarity = max(0.0, 1.0 - error_rate * 10.0)  # 10x penalty for errors
    
    return similarity


def validate_compression(
    run_output: Tuple,
    original_text: str,
    program_path: str,
) -> Tuple[bool, Optional[str]]:
    """
    Validates compression results with smooth scoring for near-lossless compression.
    
    Args:
        run_output: Tuple (compressed_data, decompressed_text) from run_experiment
        original_text: The original text that was compressed
        program_path: Path to the compression program
        
    Returns:
        (is_valid: bool, message: str)
    """
    try:
        compressed_data, decompressed_text = run_output
        
        # Calculate similarity (gives partial credit)
        similarity = calculate_similarity_score(original_text, decompressed_text)
        
        # Calculate size (prevents reward hacking since it's outside evolved code)
        size_bytes = calculate_compressed_size(compressed_data, program_path)
        
        # Check if size is reasonable
        if size_bytes <= 0:
            return False, f"Invalid compressed size: {size_bytes} bytes"
        
        # Accept any reasonable attempt (even if not perfect)
        # This allows evolution to explore intermediate solutions
        is_lossless = (decompressed_text == original_text)
        
        if is_lossless:
            msg = f"✓ Lossless! Compressed {len(original_text.encode('utf-8'))} bytes to {size_bytes} bytes. Similarity: 1.0"
        else:
            error_count = sum(1 for i in range(min(len(original_text), len(decompressed_text))) 
                            if i >= len(original_text) or i >= len(decompressed_text) or original_text[i] != decompressed_text[i])
            msg = f"⚠ Near-lossless. Similarity: {similarity:.4f} ({error_count} char errors). Size: {size_bytes} bytes."
        
        # Accept if similarity is above threshold (allows exploration)
        if similarity > 0.01:  # Accept if >1% similar (very lenient)
            return True, msg
        else:
            return False, f"Too many errors. Similarity: {similarity:.4f}"
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"


def get_compression_kwargs(run_index: int, text_file_path: str) -> Dict[str, Any]:
    """
    Provides keyword arguments for compression runs.
    Loads text from file and passes it to the compression algorithm.
    
    Args:
        run_index: Index of the current run
        text_file_path: Path to the text file to compress
        
    Returns:
        Dictionary with 'text' key containing the text to compress
    """
    # Load text from file
    with open(text_file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # For multiple runs, you could use different portions of the text
    # For now, we'll use the same text for all runs
    return {"text": text}


def aggregate_compression_metrics(
    results: List[Tuple],
    results_dir: str,
    original_text: str,
    program_path: str,
) -> Dict[str, Any]:
    """
    Aggregates metrics for compression evaluation with smooth similarity scoring.
    
    Args:
        results: List of (compressed_data, decompressed_text) tuples
        results_dir: Directory to save extra results
        original_text: The original text for comparison
        program_path: Path to the compression program
        
    Returns:
        Dictionary with metrics including combined_score
    """
    if not results:
        return {"combined_score": 0.0, "error": "No results to aggregate"}
    
    # Use the first result (or average if multiple runs)
    compressed_data, decompressed_text = results[0]
    
    original_size = len(original_text.encode('utf-8'))
    
    # Calculate size using sophisticated method (outside evolved code to prevent hacking)
    size_bytes = calculate_compressed_size(compressed_data, program_path)
    
    # Calculate actual data size (without algorithm overhead)
    data_only_size = len(pickle.dumps(compressed_data, protocol=pickle.HIGHEST_PROTOCOL))
    algorithm_overhead = size_bytes - data_only_size
    
    # Calculate compression ratio (higher is better)
    compression_ratio = original_size / size_bytes if size_bytes > 0 else 0.0
    
    # Calculate similarity score (1.0 = lossless, <1.0 = partial credit)
    similarity = calculate_similarity_score(original_text, decompressed_text)
    
    # Calculate percentage saved
    percentage_saved = (1 - size_bytes / original_size) * 100 if original_size > 0 else 0.0
    
    # Count errors for reporting
    is_lossless = (decompressed_text == original_text)
    if not is_lossless:
        min_len = min(len(original_text), len(decompressed_text))
        char_errors = sum(1 for i in range(min_len) if original_text[i] != decompressed_text[i])
        length_error = abs(len(original_text) - len(decompressed_text))
    else:
        char_errors = 0
        length_error = 0
    
    public_metrics = {
        "original_size_bytes": original_size,
        "compressed_size_bytes": int(size_bytes),
        "data_only_size_bytes": int(data_only_size),
        "algorithm_overhead_bytes": int(algorithm_overhead),
        "compression_ratio": round(compression_ratio, 4),
        "similarity_score": round(similarity, 4),
        "percentage_saved": round(percentage_saved, 2),
        "is_lossless": is_lossless,
        "char_errors": char_errors,
        "length_error": length_error,
    }
    
    private_metrics = {
        "original_text_length": len(original_text),
        "decompressed_text_length": len(decompressed_text),
    }
    
    # Combined score: compression_ratio * similarity
    # This creates a smooth fitness landscape:
    # - Perfect lossless: full compression_ratio score
    # - 99% correct: 90% of compression_ratio score
    # - 90% correct: 50% of compression_ratio score
    # - Total garbage: near 0 score
    combined_score = float(compression_ratio * similarity)
    
    metrics = {
        "combined_score": combined_score,
        "public": public_metrics,
        "private": private_metrics,
    }
    
    # Save sample of compressed data for inspection
    try:
        extra_file = os.path.join(results_dir, "extra.pkl")
        with open(extra_file, 'wb') as f:
            pickle.dump({
                "compressed_data_sample": str(compressed_data)[:200] if len(str(compressed_data)) > 200 else str(compressed_data),
                "compression_ratio": compression_ratio,
                "original_size": original_size,
                "compressed_size": size_bytes,
                "data_only_size": data_only_size,
                "algorithm_overhead": algorithm_overhead,
            }, f)
        print(f"Extra compression data saved to {extra_file}")
    except Exception as e:
        print(f"Warning: Could not save extra.pkl: {e}")
    
    return metrics


def main(program_path: str, results_dir: str, text_file_path: str):
    """
    Runs the compression evaluation using run_shinka_eval.
    
    Args:
        program_path: Path to the program to evaluate (must contain 'run_experiment')
        results_dir: Directory to save results
        text_file_path: Path to the text file to compress
    """
    print(f"Evaluating program: {program_path}")
    print(f"Text file: {text_file_path}")
    print(f"Saving results to: {results_dir}")
    os.makedirs(results_dir, exist_ok=True)
    
    # Load text once for validation
    with open(text_file_path, 'r', encoding='utf-8') as f:
        original_text = f.read()
    
    print(f"Text size: {len(original_text)} characters, {len(original_text.encode('utf-8'))} bytes")
    
    num_experiment_runs = 1  # Typically one run is sufficient for compression
    
    # Create nested functions to capture context
    def _get_kwargs(run_index: int) -> Dict[str, Any]:
        return get_compression_kwargs(run_index, text_file_path)
    
    def _validate(run_output: Tuple) -> Tuple[bool, Optional[str]]:
        return validate_compression(run_output, original_text, program_path)
    
    def _aggregator(results: List[Tuple]) -> Dict[str, Any]:
        return aggregate_compression_metrics(results, results_dir, original_text, program_path)
    
    metrics, correct, error_msg = run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_experiment",
        num_runs=num_experiment_runs,
        get_experiment_kwargs=_get_kwargs,
        validate_fn=_validate,
        aggregate_metrics_fn=_aggregator,
    )
    
    if correct:
        print("\n✓ Evaluation and validation completed successfully!")
        print(f"Compression ratio: {metrics.get('public', {}).get('compression_ratio', 0):.4f}x")
        print(f"Space saved: {metrics.get('public', {}).get('percentage_saved', 0):.2f}%")
    else:
        print(f"\n✗ Evaluation or validation failed: {error_msg}")
    
    print("\nMetrics:")
    for key, value in metrics.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")


@click.command()
@click.option(
    "--program_path",
    type=click.Path(exists=True),
    default="initial.py",
    help="Path to program to evaluate (must contain 'run_experiment')",
)
@click.option(
    "--results_dir",
    type=click.Path(),
    default="results",
    help="Directory to save results (metrics.json, correct.json, etc.)",
)
@click.option(
    "--text_file_path",
    type=click.Path(exists=True),
    default="../data/wiki_clean_text.txt",
    help="Path to text file to compress",
)
def cli(program_path: str, results_dir: str, text_file_path: str):
    """Compression evaluator using shinka.eval."""
    main(program_path, results_dir, text_file_path)


if __name__ == "__main__":
    cli()
