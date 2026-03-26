# LLM-from-scratch

A modern LLM pretraining project built from scratch, covering the full pipeline from **data cleaning** and **BPE tokenization** to **decoder-only Transformer pretraining**, **FlashAttention**, and **scaling law analysis**.

This repository focuses on building a **Llama-style dense decoder-only base model** on a single GPU, with an **experimental MoE branch** for sparse expert routing. The goal is not post-training or alignment, but a full **base-model pretraining loop** with modern architecture and training techniques.  

---

## Highlights

* End-to-end LLM pretraining pipeline from scratch
* **Byte-level BPE** tokenizer training
* **Decoder-only causal LM**
* **PreNorm + RMSNorm**
* **RoPE**
* **SwiGLU**
* **GQA**
* **FlashAttention**
* **AdamW**
* **bf16 mixed precision**
* **Warmup + cosine LR**
* **Gradient checkpointing**
* **Sequence packing**
* **mHC**
* Checkpoint save / resume
* Validation loss / perplexity tracking
* **Scaling law** fitting and extrapolation
* Experimental **MoE** branch with router z-loss support   

---

## Project Scope

### Included

* Data download
* HTML / text extraction and cleaning
* Deduplication
* Tokenizer training
* Decoder-only Transformer implementation
* Training loop and checkpointing
* Loss / perplexity evaluation
* Scaling law fitting
* Optional MoE experiments

---

## Project Goal

The target of this project is to build a complete modern LLM base-model pipeline on a single GPU:

1. collect and clean raw text
2. train a tokenizer
3. implement a modern decoder-only Transformer
4. run small-scale smoke pretraining
5. run medium-scale main pretraining
6. fit scaling laws and extrapolate to larger models
7. optionally explore sparse MoE variants 

---

## Technical Stack

### Tokenizer

* **BPE**
* vocab size: **32k**
* special tokens:

  * `<pad>`
  * `<bos>`
  * `<eos>`
  * `<unk>` 

### Model

Mainline model is a **dense decoder-only Transformer** with:

* PreNorm
* RMSNorm
* RoPE
* SwiGLU
* GQA
* no-bias linear layers
* tied embeddings

Attention backend is designed around **FlashAttention**, while keeping the attention interface modular for backend replacement if needed.  

### Training

* AdamW
* cosine decay + warmup
* bf16 mixed precision
* gradient checkpointing
* gradient clipping
* sequence packing
* checkpoint save / resume 

### Experimental Extensions

* scaling law experiments
* MoE branch
* router z-loss for MoE routing stability only  

---

## Data Pipeline

This repository uses a staged data strategy.

### Stage 1: Smoke / debug data

Used to verify the full training loop quickly:

* TinyStories
* OpenWebText sample

This stage is only for validating tokenizer training, data loading, training loop, evaluation, and checkpointing. 

### Stage 2: Main pretraining data

Main pretraining corpus comes from a **small cleaned slice of Common Crawl**. 

### Stage 3: Optional high-quality continuation data

Optional high-quality data for later-stage continuation training:

* FineWeb-Edu samples
* a small amount of higher-quality English text

This is intended for higher-quality continuation training in the later phase. 

---

## Data Cleaning Pipeline

The Common Crawl preprocessing pipeline is:

1. download a small set of WARC files
2. extract main text content from HTML
3. apply heuristic filtering
4. keep English-dominant pages
5. remove basic PII / harmful patterns
6. exact dedup at document and paragraph level
7. near dedup using shingling + MinHash / LSH
8. output corpus statistics

Filtering rules include:

* too short / too long
* broken text / garbled text
* excessive links
* excessive numbers
* too many repeated lines
* low alphabetic ratio
* obvious boilerplate pages 

---

## Tokenizer Strategy

* During the smoke stage, train a tokenizer on **TinyStories + OWT sample**
* During the formal stage, retrain the **final tokenizer** on the cleaned final corpus

The smoke tokenizer is intentionally not reused for final training, because its training distribution is too biased toward debug data and does not represent the cleaned web corpus well enough. 

---

## Architecture

### Model Type

* **decoder-only causal LM** 

### Block Structure

Each transformer block follows a typical **PreNorm** layout:

1. RMSNorm
2. Self-Attention (RoPE + GQA + FlashAttention)
3. residual connection
4. RMSNorm
5. SwiGLU FFN
6. residual connection 

### Attention

* input projections: `Wq`, `Wk`, `Wv`, `Wo`
* `n_heads_q > n_heads_kv`
* multiple query heads share fewer KV heads via **GQA**
* RoPE is applied on **Q** and **K**
* main backend is **FlashAttention**  

### FFN

This project uses **SwiGLU**:

[
FFN(x) = W_o(\text{SiLU}(W_1x) \odot W_2x)
]

### Embeddings

* token embedding
* output LM head
* tied embeddings

### Bias

* all linear layers default to `bias = false` 

---

## Model Sizes

### Smoke model

Used only to validate the training loop:

* `d_model = 768`
* `n_layers = 12`
* `q_heads = 12`
* `kv_heads = 4`
* `head_dim = 64`
* `ffn_hidden = 2048`
* `seq_len = 1024` 

### Main model: 0.45B

Recommended configuration:

* `d_model = 1280`
* `n_layers = 24`
* `q_heads = 20`
* `kv_heads = 5`
* `head_dim = 64`
* `ffn_hidden ≈ 3584`
* `seq_len = 2048` 

### Main model: 0.74B

Recommended configuration:

* `d_model = 1536`
* `n_layers = 28`
* `q_heads = 24`
* `kv_heads = 6`
* `head_dim = 64`
* `ffn_hidden = 4096`
* `seq_len = 2048` 

---

## Repository Structure

```text
.
├── configs/
├── scripts/
├── src/
│   ├── data/
│   │   ├── train_bpe.py
│   │   ├── tokenize_corpus.py
│   │   ├── extract_html.py
│   │   ├── filter_text.py
│   │   ├── pii_filter.py
│   │   ├── dedup_exact.py
│   │   └── dedup_near.py
│   ├── model/
│   │   ├── rmsnorm.py
│   │   ├── rope.py
│   │   ├── mlp.py
│   │   ├── attention.py
│   │   ├── block.py
│   │   └── transformer.py
│   ├── train/
│   │   ├── dataset.py
│   │   ├── optimizer.py
│   │   ├── scheduler.py
│   │   ├── checkpoint.py
│   │   ├── eval.py
│   │   └── train.py
│   └── analysis/
│       ├── fit_scaling_law.py
│       └── plot_curves.py
└── README.md
```



---

## Implementation Roadmap

### Phase A: Environment and backend validation

* verify torch / CUDA / bf16
* verify FlashAttention backend
* create project skeleton

### Phase B: Tokenizer and minimal training loop

* download TinyStories / OWT sample
* train smoke tokenizer
* implement minimal model and trainer
* run 1k–3k step smoke training

### Phase C: Main data pipeline

* download Common Crawl slice
* extract HTML text
* heuristic filtering
* English filtering
* PII filtering
* exact dedup
* near dedup
* train final tokenizer

### Phase D: Main pretraining

* train 0.45B model
* train 0.74B model
* record loss / ppl / throughput

### Phase E: Scaling law

* run multi-scale experiments
* fit scaling laws
* extrapolate toward 1B scale

### Phase F: Experimental branch

* partial MoE
* router z-loss
* ablations  

---

## MoE Branch

MoE is **not** the default mainline. The dense baseline comes first.

The experimental MoE branch is introduced only after the dense baseline is stable. Current design:

* replace only part of FFN layers
* **8 experts**
* **top-1 router**
* load-balancing loss
* router z-loss

Router z-loss is enabled only in the MoE branch, not in the dense baseline. 

---

## Quick Start

### 1. Prepare the environment

Make sure your environment supports:

* CUDA
* bf16
* FlashAttention backend

### 2. Download smoke-stage data

Use TinyStories + OWT sample for the minimal closed loop.

### 3. Train smoke tokenizer

Train a smoke tokenizer on the debug corpus.

### 4. Tokenize the corpus

Convert cleaned text into token IDs and packed binary shards.

### 5. Run smoke training

Train the smoke model for a short run to validate:

* tokenizer
* dataloader
* attention backend
* checkpoint save / resume
* validation loss / perplexity

### 6. Build the full data pipeline

Run the Common Crawl cleaning pipeline and retrain the final tokenizer.

### 7. Launch main pretraining

Train the 0.45B and 0.74B configurations.

### 8. Run scaling law experiments

Fit scaling laws and extrapolate larger configurations.

---

## Why This Repo Exists

This repo is built to answer a practical question:

> How far can we push a modern LLM base-model pretraining pipeline on a **single GPU**, while still keeping the system faithful to modern transformer practice?

That is why the project prioritizes:

* realistic data cleaning
* real tokenizer training
* modern decoder-only architecture
* FlashAttention
* bf16
* scaling law analysis
* optional sparse MoE extensions  

---

## Planned Results

This repository is intended to produce:

* a validated smoke-stage training loop
* a cleaned and tokenized web-text corpus
* trained dense decoder-only baselines
* scaling law fits across multiple model sizes
* optional MoE comparisons against dense baselines  

---

## Limitations

* This repo targets **base-model pretraining**, not chat alignment
* It does not include SFT / RLHF / post-training
* It is designed for **single-GPU experimentation**, not industrial distributed training
* MoE is currently an experimental branch, not the default production path  

---

## Future Work

* longer context training
* stronger data quality scoring
* richer scaling law experiments
* more complete MoE routing ablations
* backend benchmarking across FlashAttention variants
* training-to-inference path cleanup

---

## Acknowledgments

This project is heavily inspired by the modern decoder-only LLM recipe family:

* BPE tokenization
* PreNorm + RMSNorm
* RoPE
* SwiGLU
* GQA
* FlashAttention
* AdamW + warmup + cosine
* bf16 mixed precision

---

## License

Choose a license that matches your intended level of openness:

* **MIT** for maximum permissiveness
* **Apache-2.0** if you want explicit patent protection
* **BSD-3-Clause** if you want a concise permissive license

---

