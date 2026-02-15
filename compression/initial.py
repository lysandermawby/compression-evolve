"""Python script designed to compress english text losslessly with maximum efficiency"""
# This starts with a PyTorch autoencoder example that uses train() and run_experiment().

# EVOLVE-BLOCK-START
"""Python script to compress english text using a PyTorch autoencoder.

Uses train(text, results_dir) to train the model, then run_experiment(text, results_dir)
to compress (encode) and decompress (decode). Model is saved under results_dir/model/
so the evaluator counts it in total compressed size.
"""

import os
import pickle
from typing import List, Optional, Tuple, Any

import torch
import torch.nn as nn
import numpy as np

# Fixed config (evolved code can change these)
CHUNK_SIZE = 32
VOCAB_SIZE = 256  # bytes 0-255
EMBED_DIM = 8
HIDDEN_DIM = 128
LATENT_DIM = 64
TRAIN_EPOCHS = 5
DEVICE = "cpu"
MODEL_FILENAME = "model.pt"


def _chunk_bytes(data: bytes) -> List[bytes]:
    """Split bytes into chunks of CHUNK_SIZE; pad last chunk with zeros."""
    chunks = []
    for i in range(0, len(data), CHUNK_SIZE):
        chunk = data[i : i + CHUNK_SIZE]
        if len(chunk) < CHUNK_SIZE:
            chunk = chunk + bytes(CHUNK_SIZE - len(chunk))
        chunks.append(chunk)
    return chunks if chunks else [bytes(CHUNK_SIZE)]  # at least one chunk for empty input


class TextAutoencoder(nn.Module):
    """Chunk-based autoencoder: 32 bytes -> latent -> 32 bytes (lossless via argmax)."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
        input_dim = CHUNK_SIZE
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, LATENT_DIM),  # Directly map to latent dimension
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, LATENT_DIM),
        )
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, CHUNK_SIZE * VOCAB_SIZE),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, CHUNK_SIZE) long
        batch = x.size(0)
        emb = self.embed(x)  # (batch, CHUNK_SIZE, EMBED_DIM)
        flat = emb.view(batch, -1)
        latent = self.encoder(flat)
        out = self.decoder(latent)
        logits = out.view(batch, CHUNK_SIZE, VOCAB_SIZE)
        return latent, logits


def train(text: str, results_dir: str) -> None:
    """
    Train the autoencoder on the given text and save the model under results_dir/model/.
    Called once by the evaluator before run_experiment.
    """
    if not text:
        return
    model = TextAutoencoder().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = text.encode("utf-8")
    chunks = _chunk_bytes(data)
    # Build batch tensor (batch, CHUNK_SIZE)
    batch_tensor = torch.tensor(
        [[b for b in chunk] for chunk in chunks],
        dtype=torch.long,
        device=DEVICE,
    )
    model.train()
    for _ in range(TRAIN_EPOCHS):
        opt.zero_grad()
        _, logits = model(batch_tensor)
        target = batch_tensor
        loss = nn.functional.mse_loss(
            logits.view(-1, VOCAB_SIZE), target.view(-1).float(), reduction="mean"
        )
        loss.backward()
        opt.step()
    model.eval()
    model_dir = os.path.join(results_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, MODEL_FILENAME)
    torch.save({"model_state": model.state_dict()}, path)


def _get_model_path(results_dir: Optional[str]) -> Optional[str]:
    if not results_dir:
        return None
    return os.path.join(results_dir, "model", MODEL_FILENAME)


def compress(text: str, results_dir: Optional[str] = None) -> Any:
    """
    Encode text using the trained autoencoder.
    Returns a structure suitable for pickle: list of latent vectors plus original byte length.
    """
    path = _get_model_path(results_dir)
    if not path or not os.path.isfile(path):
        # No model: fallback to storing raw bytes as "compressed" (no compression)
        data = text.encode("utf-8")
        return {"raw": list(data), "original_length": len(data)}
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model = TextAutoencoder().to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    data = text.encode("utf-8")
    original_length = len(data)
    chunks = _chunk_bytes(data)
    batch_tensor = torch.tensor(
        [[b for b in chunk] for chunk in chunks],
        dtype=torch.long,
        device=DEVICE,
    )
    with torch.no_grad():
        latent, _ = model(batch_tensor)
    # Return picklable data: list of numpy arrays (one per chunk) and original length
    latents = [latent[i].cpu().numpy().tolist() for i in range(latent.size(0))]
    return {"latents": latents, "original_length": original_length}


def decompress(compressed: Any, results_dir: Optional[str] = None) -> str:
    """Decode compressed data back to text using the saved model."""
    if "raw" in compressed:
        data = bytes(compressed["raw"])
        return data[: compressed["original_length"]].decode("utf-8")
    path = _get_model_path(results_dir)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("Model not found; run train() first or pass results_dir")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model = TextAutoencoder().to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    latents = compressed["latents"]
    original_length = compressed["original_length"]
    tensor = torch.tensor(latents, dtype=torch.float32, device=DEVICE)
    batch = tensor.size(0)
    with torch.no_grad():
        out = model.decoder(tensor)
        logits = out.view(batch, CHUNK_SIZE, VOCAB_SIZE)
    indices = logits.argmax(dim=-1).cpu().numpy()
    bytes_list = []
    for i in range(batch):
        for j in range(CHUNK_SIZE):
            if len(bytes_list) >= original_length:
                break
            bytes_list.append(indices[i, j])
        if len(bytes_list) >= original_length:
            break
    data = bytes(bytes_list[:original_length])
    return data.decode("utf-8")


# EVOLVE-BLOCK-END


def run_experiment(text: str, results_dir=None):
    """
    Main experiment function called by the evaluator.
    Compresses text and returns (compressed_data, decompressed_text).
    Uses the model saved under results_dir/model/ if train() was called.
    """
    compressed_data = compress(text, results_dir)
    decompressed_text = decompress(compressed_data, results_dir)
    return compressed_data, decompressed_text


# Test the implementation
if __name__ == "__main__":
    import tempfile

    text = "Hello world. This is a PyTorch autoencoder for compression."
    print(f"Original: {text!r}")
    print(f"Original size: {len(text.encode('utf-8'))} bytes")

    with tempfile.TemporaryDirectory() as tmp:
        train(text, tmp)
        compressed, decompressed = run_experiment(text, tmp)
        size_data = len(pickle.dumps(compressed))
        model_path = os.path.join(tmp, "model", MODEL_FILENAME)
        size_model = os.path.getsize(model_path) if os.path.isfile(model_path) else 0
        print(f"\nCompressed (latents + metadata): {size_data} bytes pickle")
        print(f"Model file: {size_model} bytes")
        print(f"Decompressed: {decompressed!r}")
        print(f"\nLossless: {text == decompressed}")