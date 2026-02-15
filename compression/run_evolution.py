#!/usr/bin/env python3
"""
Launch script for text compression evolution using Shinka-Evolve.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import click

from shinka.core import EvolutionRunner, EvolutionConfig
from shinka.database import DatabaseConfig
from shinka.launch import LocalJobConfig

# Load environment variables from .env file in project root
project_root = Path(__file__).parent.parent
dotenv_path = project_root / ".env"
load_dotenv(dotenv_path)

# Verify API key is loaded
if not os.getenv("OPENAI_API_KEY"):
    print("WARNING: OPENAI_API_KEY not found in environment!")
    print(f"Looking for .env file at: {dotenv_path}")
    print("Please create a .env file with: OPENAI_API_KEY=sk-...")
    print("You likely want to copy the .env.example file before adding your own key, using `cp .env.example .env`. Consult the README.md for more information")
    exit(1)

# Task description for the LLM
compression_task_sys_msg = """You are an expert in data compression algorithms and information theory.

Your goal is to design highly efficient lossless compression algorithms for English text. The algorithm must:
1. Be completely lossless (decompression must recover the exact original text)
2. Maximize the compression ratio (original_size / compressed_size)
3. Be efficient enough to run on large text files

Key directions to explore:
1. Dictionary-based methods (LZ77, LZ78, LZW variants)
2. Statistical methods (Huffman coding, arithmetic coding)
3. Context modeling and prediction
4. Hybrid approaches combining multiple techniques
5. Specialized optimizations for English text characteristics:
   - Common words and phrases
   - Character frequency distributions
   - Grammar patterns and word boundaries
6. Consider both the compressed data size AND the code/dictionary overhead
7. Think about trade-offs between compression ratio and complexity

The best compression algorithms often use:
- Adaptive dictionaries that learn from the input
- Multiple passes or stages
- Entropy coding on top of dictionary compression
- Special handling of common patterns

Make sure your algorithm:
- Correctly implements both compress() and decompress() functions
- Accurately calculates the compressed size including all overhead
- Handles edge cases (empty strings, very short strings, etc.)
- Is deterministic (same input always produces same output)

Optional: model training (e.g. PyTorch autoencoder)
- Data flow: train(text, results_dir) trains the model on text and saves encoder/decoder weights.
  In run_experiment: compress(text) runs the ENCODER on text and returns compressed_data (codes/latents).
  decompress(compressed_data) runs the DECODER on that compressed_data to reconstruct text.
  So compressed_data is the encoder output and the decoder input; the model files are the weights.
- You may optionally define train(text, results_dir) to train a model and save it under results_dir.
  The evaluator will call train(text, results_dir) once before run_experiment when present.
- run_experiment(text, results_dir=None) may receive results_dir; use it to load the trained model
  and to save any model files. Save model files under results_dir/model/ so they are counted in
  total compressed size (the evaluator includes the size of results_dir/model/ in compressed size).
- Total compressed size therefore includes: pickle size of compressed_data + program size + any
  files under results_dir/model/. Keep models small if you use this option.

Be creative and try novel combinations of techniques!"""


@click.command(context_settings=dict(help_option_names=['-h', '--help']))
# File and job configuration
@click.option('--text-file', default="../data/raw_data/sample_small.txt", show_default=True,
              help="Path to the text file to compress")
@click.option('--eval-program', default="evaluate.py", show_default=True,
              help="Path to the evaluation program")
# Database configuration
@click.option('--db-path', default="compression_evolution.sqlite", show_default=True,
              help="Path to the SQLite database")
@click.option('--num-islands', default=4, show_default=True,
              help="Number of islands for diversity")
@click.option('--archive-size', default=50, show_default=True,
              help="Size of the archive")
@click.option('--elite-selection-ratio', default=0.3, show_default=True,
              help="Elite selection ratio")
@click.option('--num-archive-inspirations', default=5, show_default=True,
              help="Number of archive inspirations")
@click.option('--num-top-k-inspirations', default=2, show_default=True,
              help="Number of top-k inspirations")
@click.option('--migration-interval', default=10, show_default=True,
              help="Island migration interval")
@click.option('--migration-rate', default=0.1, show_default=True,
              help="Island migration rate")
@click.option('--island-elitism/--no-island-elitism', default=True, show_default=True,
              help="Enable island elitism")
@click.option('--parent-selection-strategy', default="power_law", show_default=True,
              help="Parent selection strategy")
@click.option('--exploitation-alpha', default=1.0, show_default=True,
              help="Exploitation alpha parameter")
@click.option('--exploitation-ratio', default=0.2, show_default=True,
              help="Exploitation ratio")
# Evolution configuration
@click.option('--num-generations', default=50, show_default=True,
              help="Number of generations to run")
@click.option('--max-parallel-jobs', default=4, show_default=True,
              help="Maximum number of parallel jobs")
@click.option('--max-patch-resamples', default=3, show_default=True,
              help="Maximum patch resamples")
@click.option('--max-patch-attempts', default=5, show_default=True,
              help="Maximum patch attempts")
@click.option('--init-program', default="initial.py", show_default=True,
              help="Path to the initial program")
@click.option('--results-dir', default="results_compression", show_default=True,
              help="Directory to save results")
@click.option('--meta-rec-interval', default=15, show_default=True,
              help="Meta-recommendations interval")
@click.option('--code-embed-sim-threshold', default=0.99, show_default=True,
              help="Code embedding similarity threshold")
def main(
    text_file, eval_program,
    db_path, num_islands, archive_size, elite_selection_ratio,
    num_archive_inspirations, num_top_k_inspirations,
    migration_interval, migration_rate, island_elitism,
    parent_selection_strategy, exploitation_alpha, exploitation_ratio,
    num_generations, max_parallel_jobs, max_patch_resamples, max_patch_attempts,
    init_program, results_dir, meta_rec_interval, code_embed_sim_threshold
):
    """Run the compression evolution experiment."""

    # Job configuration
    job_config = LocalJobConfig(
        eval_program_path=eval_program,
        extra_cmd_args={"text_file_path": text_file}
    )

    # Database configuration for evolutionary algorithm
    db_config = DatabaseConfig(
        db_path=db_path,
        num_islands=num_islands,
        archive_size=archive_size,
        elite_selection_ratio=elite_selection_ratio,
        num_archive_inspirations=num_archive_inspirations,
        num_top_k_inspirations=num_top_k_inspirations,
        migration_interval=migration_interval,
        migration_rate=migration_rate,
        island_elitism=island_elitism,
        parent_selection_strategy=parent_selection_strategy,
        exploitation_alpha=exploitation_alpha,
        exploitation_ratio=exploitation_ratio,
    )

    # Evolution configuration
    evo_config = EvolutionConfig(
        task_sys_msg=compression_task_sys_msg,
        patch_types=["diff", "full", "cross"],
        patch_type_probs=[0.7, 0.2, 0.1],
        num_generations=num_generations,
        max_parallel_jobs=max_parallel_jobs,
        max_patch_resamples=max_patch_resamples,
        max_patch_attempts=max_patch_attempts,
        job_type="local",
        language="python",
        llm_models=[
            "gpt-4o-mini",
            "gpt-4o",
        ],
        llm_kwargs=dict(
            temperatures=[0.5, 0.7, 1.0],
            max_tokens=16384,
        ),
        meta_rec_interval=meta_rec_interval,
        meta_llm_models=["gpt-4o-mini"],
        meta_llm_kwargs=dict(temperatures=[0.3], max_tokens=8192),
        embedding_model="text-embedding-3-small",
        code_embed_sim_threshold=code_embed_sim_threshold,
        novelty_llm_models=["gpt-4o-mini"],
        novelty_llm_kwargs=dict(temperatures=[0.3], max_tokens=8192),
        llm_dynamic_selection="ucb1",
        llm_dynamic_selection_kwargs=dict(exploration_coef=1.0),
        init_program_path=init_program,
        results_dir=results_dir,
    )

    print("="*60)
    print("Text Compression Evolution with Shinka-Evolve")
    print("="*60)
    print(f"Text file: {text_file}")
    print(f"Generations: {num_generations}")
    print(f"Islands: {num_islands}")
    print(f"Parallel jobs: {max_parallel_jobs}")
    print("="*60)

    evo_runner = EvolutionRunner(
        evo_config=evo_config,
        job_config=job_config,
        db_config=db_config,
        verbose=True,
    )
    evo_runner.run()

    print("\n" + "="*60)
    print("Evolution complete!")
    print(f"Results saved to: {results_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
