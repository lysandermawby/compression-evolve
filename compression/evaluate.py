"""
Evaluator for text compression task.
Tests compression algorithms on text data and scores based on compression efficiency.
"""

import gc
import importlib.util
import os
import pickle
import tempfile
import click
import Levenshtein
from typing import Tuple, Optional, List, Dict, Any

from shinka.core import run_shinka_eval

# Subdirectory under results_dir where evolved code may save model files (e.g. PyTorch).
# Total compressed size includes the size of files under this path when present.
MODEL_SUBDIR = "model"

# Cap input text size to avoid OOM. RLE/compress on huge text can produce GB-sized structures;
# pickle and multiple copies can then exhaust RAM. Evaluation uses at most this many *bytes*
# from the file (then decoded to string; trailing incomplete UTF-8 is dropped).
# Override with env COMPRESSION_MAX_TEXT_BYTES (e.g. 52428800 for 50MB).
_MAX_TEXT_BYTES_ENV = os.environ.get("COMPRESSION_MAX_TEXT_BYTES")
MAX_TEXT_BYTES = int(_MAX_TEXT_BYTES_ENV) if _MAX_TEXT_BYTES_ENV else (30 * 1024 * 1024)  # 30 MB default

# Levenshtein is O(n*m). For long texts we sample up to this many chars for similarity/error metrics.
MAX_LEVENSHTEIN_CHARS = 100_000


def _pickle_size_streaming(obj: Any) -> int:
    """Return size of pickled obj by streaming to a temp file (avoids duplicating in RAM)."""
    with tempfile.NamedTemporaryFile(delete=True) as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        return f.tell()


def calculate_compressed_size(
    compressed_data: Any,
    program_path: str,
    results_dir: Optional[str] = None,
) -> Tuple[int, int]:
    """
    Calculate the actual size of compressed data in bytes.
    
    Uses pickle to serialize the compressed data structure, which works for any
    Python data type (tuples, bytes, lists, custom objects, etc.).
    
    Also includes the size of the compression algorithm itself as overhead,
    and, if results_dir is set, the size of any files under results_dir/MODEL_SUBDIR
    (so that trained models, e.g. PyTorch, count toward total compressed size).
    
    Args:
        compressed_data: The compressed data (any Python object)
        program_path: Path to the compression program (for algorithm overhead)
        results_dir: Optional; if set, add size of files under results_dir/MODEL_SUBDIR
        
    Returns:
        Tuple of (total_size, data_only_size) in bytes.
    """
    # Size of the compressed data itself (stream to temp file to avoid 2x RAM)
    data_size = _pickle_size_streaming(compressed_data)
    
    # Size of the compression algorithm (as overhead)
    with open(program_path, 'rb') as f:
        algorithm_size = len(f.read())
    
    total_size = data_size + algorithm_size
    
    # Include size of model files written by evolved code (e.g. PyTorch autoencoder)
    if results_dir:
        model_dir = os.path.join(results_dir, MODEL_SUBDIR)
        if os.path.isdir(model_dir):
            for _root, _dirs, files in os.walk(model_dir):
                for f in files:
                    p = os.path.join(_root, f)
                    try:
                        total_size += os.path.getsize(p)
                    except OSError:
                        pass
    
    return (total_size, data_size)


def _sample_for_levenshtein(s: str, max_chars: int) -> str:
    """Return a string of up to max_chars chars, evenly sampled from s."""
    n = len(s)
    if n <= max_chars:
        return s
    step = n / max_chars
    indices = [int(i * step) for i in range(max_chars)]
    return "".join(s[i] for i in indices)


def calculate_similarity_score(original: str, decompressed: str) -> float:
    """
    Calculate a similarity score between original and decompressed text using Levenshtein distance.
    Returns 1.0 for perfect match, decreasing as edit distance increases.
    For very long texts (over MAX_LEVENSHTEIN_CHARS), uses a sampled comparison to avoid O(n*m) cost.
    """
    if original == decompressed:
        return 1.0
    max_len = max(len(original), len(decompressed), 1)
    if max_len > MAX_LEVENSHTEIN_CHARS:
        orig_sample = _sample_for_levenshtein(original, MAX_LEVENSHTEIN_CHARS)
        decomp_sample = _sample_for_levenshtein(decompressed, MAX_LEVENSHTEIN_CHARS)
        distance = Levenshtein.distance(orig_sample, decomp_sample)
        sample_len = max(len(orig_sample), len(decomp_sample), 1)
        normalized_distance = distance / sample_len
    else:
        distance = Levenshtein.distance(original, decompressed)
        normalized_distance = distance / max_len
    return max(0.0, min(1.0, 1.0 - normalized_distance))


def validate_compression(
    run_output: Tuple,
    original_text: str,
    program_path: str,
    results_dir: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Validates compression results with smooth scoring for near-lossless compression.
    
    Args:
        run_output: Tuple (compressed_data, decompressed_text) from run_experiment
        original_text: The original text that was compressed
        program_path: Path to the compression program
        results_dir: Optional; passed to size calculation for model file accounting
        
    Returns:
        (is_valid: bool, message: str)
    """
    try:
        compressed_data, decompressed_text = run_output
        
        # Calculate similarity (Levenshtein-based, gives partial credit)
        similarity = calculate_similarity_score(original_text, decompressed_text)
        
        # Calculate size (prevents reward hacking since it's outside evolved code)
        size_bytes, _ = calculate_compressed_size(compressed_data, program_path, results_dir)
        
        # Check if size is reasonable
        if size_bytes <= 0:
            return False, f"Invalid compressed size: {size_bytes} bytes"
        
        # Accept any reasonable attempt (even if not perfect)
        # This allows evolution to explore intermediate solutions
        is_lossless = (decompressed_text == original_text)
        
        if is_lossless:
            msg = f"Lossless! Compressed {len(original_text.encode('utf-8'))} bytes to {size_bytes} bytes. Similarity: 1.0"
        else:
            max_len_msg = max(len(original_text), len(decompressed_text))
            if max_len_msg > MAX_LEVENSHTEIN_CHARS:
                edit_distance_str = "(sampled)"
            else:
                edit_distance_str = str(Levenshtein.distance(original_text, decompressed_text))
            msg = f"Near-lossless. Similarity: {similarity:.4f} (Levenshtein distance: {edit_distance_str}). Size: {size_bytes} bytes."
        
        # Accept if similarity is above threshold (allows exploration)
        if similarity > 0.01:  # Accept if >1% similar (very lenient)
            return True, msg
        else:
            return False, f"Too many errors. Similarity: {similarity:.4f}"
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"


def _read_text_capped(path: str, max_bytes: int = MAX_TEXT_BYTES) -> str:
    """Read at most max_bytes from path, decode as UTF-8 (drop incomplete trailing char if needed)."""
    with open(path, "rb") as f:
        raw = f.read(max_bytes)
    # Decode; if we cut in the middle of a multi-byte char, replace or drop the tail
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="ignore")


def get_compression_kwargs(
    run_index: int,
    text_file_path: str,
    results_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Provides keyword arguments for compression runs.
    Loads text from file (capped at MAX_TEXT_BYTES to avoid OOM) and passes it to the algorithm.
    Includes results_dir so evolved code can load/save models (e.g. PyTorch).
    
    Args:
        run_index: Index of the current run
        text_file_path: Path to the text file to compress
        results_dir: Optional; directory for results (and optional model cache)
        
    Returns:
        Dictionary with 'text' and optionally 'results_dir'
    """
    text = _read_text_capped(text_file_path)
    kwargs: Dict[str, Any] = {"text": text}
    if results_dir is not None:
        kwargs["results_dir"] = results_dir
    return kwargs


def aggregate_compression_metrics(
    results: List[Tuple],
    results_dir: str,
    original_text: str,
    program_path: str,
    lossless_boost: float = 0.0,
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
    
    # Calculate size (streams pickle once; no second pickle.dumps in RAM)
    size_bytes, data_only_size = calculate_compressed_size(compressed_data, program_path, results_dir)
    with open(program_path, 'rb') as f:
        algorithm_overhead = len(f.read())
    model_overhead = max(0, size_bytes - data_only_size - algorithm_overhead)
    
    # Calculate compression ratio (higher is better)
    compression_ratio = original_size / size_bytes if size_bytes > 0 else 0.0
    
    # Calculate similarity score (1.0 = lossless, <1.0 = partial credit)
    similarity = calculate_similarity_score(original_text, decompressed_text)
    
    # Calculate percentage saved
    percentage_saved = (1 - size_bytes / original_size) * 100 if original_size > 0 else 0.0
    
    # Count errors for reporting (sampled for long texts to avoid O(n) and O(n*m))
    is_lossless = (decompressed_text == original_text)
    max_len_lev = max(len(original_text), len(decompressed_text))
    if is_lossless:
        levenshtein_distance = 0
        char_errors = 0
    elif max_len_lev > MAX_LEVENSHTEIN_CHARS:
        o = _sample_for_levenshtein(original_text, MAX_LEVENSHTEIN_CHARS)
        d = _sample_for_levenshtein(decompressed_text, MAX_LEVENSHTEIN_CHARS)
        levenshtein_distance = Levenshtein.distance(o, d)
        step = min(len(original_text), len(decompressed_text)) / MAX_LEVENSHTEIN_CHARS
        indices = [int(i * step) for i in range(MAX_LEVENSHTEIN_CHARS)]
        min_len = min(len(original_text), len(decompressed_text))
        char_errors = sum(1 for i in indices if i < min_len and original_text[i] != decompressed_text[i])
    else:
        levenshtein_distance = Levenshtein.distance(original_text, decompressed_text)
        min_len = min(len(original_text), len(decompressed_text))
        char_errors = sum(1 for i in range(min_len) if original_text[i] != decompressed_text[i])
    length_error = abs(len(original_text) - len(decompressed_text))
    
    public_metrics = {
        "original_size_bytes": original_size,
        "compressed_size_bytes": int(size_bytes),
        "data_only_size_bytes": int(data_only_size),
        "algorithm_overhead_bytes": int(algorithm_overhead),
        "model_overhead_bytes": int(model_overhead),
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
        "levenshtein_distance": levenshtein_distance,
    }
    
    # Combined score: compression_ratio * similarity + optional lossless boost
    # With lossless_boost=0 (e.g. early development): same as before
    combined_score = float(compression_ratio * similarity) + (lossless_boost if is_lossless else 0.0)
    
    # Release references to large data so GC can reclaim before returning to Shinka
    del compressed_data
    del decompressed_text
    gc.collect()
    
    metrics = {
        "combined_score": combined_score,
        "public": public_metrics,
        "private": private_metrics,
    }
    
    # Save sample of compressed data for inspection (avoid str() on huge data)
    try:
        if hasattr(compressed_data, "__len__") and len(compressed_data) > 100:
            sample_repr = repr(compressed_data[:5]) + f" ... (len={len(compressed_data)})"
        else:
            sample_repr = str(compressed_data)[:500]
        extra_file = os.path.join(results_dir, "extra.pkl")
        with open(extra_file, 'wb') as f:
            pickle.dump({
                "compressed_data_sample": sample_repr,
                "compression_ratio": compression_ratio,
                "original_size": original_size,
                "compressed_size": size_bytes,
                "data_only_size": data_only_size,
                "algorithm_overhead": algorithm_overhead,
                "model_overhead": model_overhead,
            }, f)
        print(f"Extra compression data saved to {extra_file}")
    except Exception as e:
        print(f"Warning: Could not save extra.pkl: {e}")
    
    return metrics


def main(program_path: str, results_dir: str, text_file_path: str, lossless_boost: float = 0.0):
    """
    Runs the compression evaluation using run_shinka_eval.
    
    Args:
        program_path: Path to the program to evaluate (must contain 'run_experiment')
        results_dir: Directory to save results
        text_file_path: Path to the text file to compress
        lossless_boost: Extra score added when decompression is exactly lossless (default 0)
    """
    print(f"Evaluating program: {program_path}")
    print(f"Text file: {text_file_path}")
    print(f"Saving results to: {results_dir}")
    print(f"Lossless boost: {lossless_boost}")
    os.makedirs(results_dir, exist_ok=True)
    
    # Load text once for validation (capped to avoid OOM on huge files)
    original_text = _read_text_capped(text_file_path)
    print(f"Text size: {len(original_text)} characters, {len(original_text.encode('utf-8'))} bytes (capped at {MAX_TEXT_BYTES} bytes)")
    
    num_experiment_runs = 1  # Typically one run is sufficient for compression
    
    # Optional train() hook: if the program defines train(text, results_dir), call it once
    # so evolved code can train a model (e.g. PyTorch autoencoder) before run_experiment.
    try:
        spec = importlib.util.spec_from_file_location("eval_program", program_path)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, "train") and callable(module.train):
                module.train(text=original_text, results_dir=results_dir)
                print("Called optional train(text, results_dir) before run_experiment.")
    except Exception as e:
        print(f"Note: Could not run optional train() hook: {e}")
    
    # Create nested functions to capture context
    def _get_kwargs(run_index: int) -> Dict[str, Any]:
        return get_compression_kwargs(run_index, text_file_path, results_dir)
    
    def _validate(run_output: Tuple) -> Tuple[bool, Optional[str]]:
        return validate_compression(run_output, original_text, program_path, results_dir)
    
    def _aggregator(results: List[Tuple]) -> Dict[str, Any]:
        return aggregate_compression_metrics(
            results, results_dir, original_text, program_path, lossless_boost=lossless_boost
        )
    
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
@click.option(
    "--lossless_boost",
    type=float,
    default=None,
    help="Extra score when decompression is exactly lossless (default: 0, or COMPRESSION_LOSSLESS_BOOST env)",
)
def cli(program_path: str, results_dir: str, text_file_path: str, lossless_boost: Optional[float] = None):
    """Compression evaluator using shinka.eval."""
    if lossless_boost is None:
        lossless_boost = float(os.environ.get("COMPRESSION_LOSSLESS_BOOST", "0"))
    main(program_path, results_dir, text_file_path, lossless_boost=lossless_boost)


if __name__ == "__main__":
    cli()
