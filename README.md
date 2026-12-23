# Tiny CPU Transformer

A small neural language model built with PyTorch and trained entirely on a CPU.

This project explores how a character-level Transformer learns language patterns using limited computing resources.

## Features

- CPU-only training
- Causal Transformer architecture
- Character-level tokenization
- Text generation
- Model checkpoint saving
- Adjustable training settings

## Model Configuration

| Setting | Value |
|---|---|
| Architecture | Causal Transformer |
| Parameters | Approximately 58,000 |
| Embedding size | 64 |
| Attention heads | 4 |
| Transformer layers | 2 |
| Context length | 64 characters |
| Batch size | 8 |
| Training steps | 2,000 |
| Learning rate | 0.001 |

## Hardware

The project has been trained on a Dell OptiPlex 3040 using CPU inference and training.

A dedicated GPU is unnecessary.

## Requirements

- Python 3
- PyTorch
- Linux or Windows

## Installation

### Linux

```bash
git clone https://github.com/YOUR-USERNAME/tiny-cpu-transformer.git
cd tiny-cpu-transformer

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Windows

```powershell
git clone https://github.com/YOUR-USERNAME/tiny-cpu-transformer.git
cd tiny-cpu-transformer

py -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Training

Run the training script.

```bash
python tiny_transformer.py
```

The script trains the model, saves a checkpoint, and generates sample text.

## Example Results

```text
Device: cpu
Parameters: 57881
Step 50/2000 | Loss 1.8350
Step 500/2000 | Loss 0.1304
Step 1000/2000 | Loss 0.0457
Step 2000/2000 | Loss 0.0430

Model saved.
```

These results used a small, repetitive example dataset.

## Training Data

The initial experiment uses five simple sentences.

To experiment with longer texts, replace the embedded training text with a UTF-8 text file.

```python
from pathlib import Path

text = Path("training.txt").read_text(encoding="utf-8")
```

Use material you have permission to use.

## Project Files

```text
tiny-cpu-transformer/
├── tiny_transformer.py
├── requirements.txt
├── README.md
├── .gitignore
└── training.txt
```

## Roadmap

- [x] CPU-only Transformer
- [x] Text generation
- [x] Checkpoint saving
- [ ] Training from external text files
- [ ] Validation loss
- [ ] Load saved checkpoints for generation
- [ ] Resume training
- [ ] Training progress charts
- [ ] Compare model sizes

## Purpose

This is an educational project for learning how neural networks and Transformer language models work.

The model is intentionally small and has limited language capabilities.

## License

Add a license file before distributing the project.

