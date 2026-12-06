# ulwimi-lm

**A small isiXhosa language model and inference engine.**

*Ulwimi* means "language" in isiXhosa.

This project builds every layer of a language model stack myself, from raw text to a served, optimised model:

```
raw isiXhosa text → cleaning pipeline → BPE tokenizer → GPT-style transformer
                  → training → inference server (KV cache, batching, quantization)
                  → evaluation + benchmarks → public demo
```

The goal is to understand modern AI systems from the inside, not to compete with large commercial models, and to do it for a language that current AI serves poorly.

> **Status:** 🚧 In active development. See the [Roadmap](#roadmap) and the [Dev Log](docs/DEVLOG.md).

---

## Why this project?

- **African languages are under-served by AI.** isiXhosa has over 8 million first-language speakers, yet mainstream tokenizers and models handle it poorly. Words get split into many tiny pieces, which makes models slower, more expensive and less accurate for isiXhosa speakers.
- **Understanding beats wrapping.** Writing the tokenizer, the model and the serving layer myself means understanding *why* these systems behave as they do, not just how to call an API.
- **Systems matter as much as models.** A model is only useful if it can be served quickly and cheaply. Half of this project is about making inference fast and measuring it honestly.

## Goals and non-goals

**Goals**
- Implement a byte-level BPE tokenizer from scratch and measure how well it fits isiXhosa
- Implement and train a small GPT-style transformer in PyTorch
- Build an inference server with KV caching, request batching and int8 quantization
- Benchmark every optimisation (latency, throughput, memory) before and after
- Evaluate the model honestly and document its limitations
- Write up what I learn at each stage

**Non-goals**
- Competing with large commercial models
- Producing a model for real-world or production use
- Hiding failures. Negative results get documented too.

---

## Project structure

```
ulwimi-lm/
├── data/
│   ├── raw/                # downloaded corpora (not committed)
│   ├── processed/          # cleaned text (not committed)
│   └── SOURCES.md          # every data source, with its licence
├── ulwimi/
│   ├── data/               # download + cleaning pipeline
│   ├── tokenizer/          # BPE tokenizer (from scratch)
│   ├── model/              # transformer implementation
│   ├── train/              # training loop, checkpoints, logging
│   ├── inference/          # sampling, KV cache, quantization
│   └── server/             # FastAPI inference server + batching
├── eval/                   # evaluation scripts and results
├── benchmarks/             # performance benchmarks and results
├── notebooks/              # exploration and experiments
├── tests/                  # unit tests
├── docs/
│   ├── DEVLOG.md           # daily progress log
│   └── posts/              # write-ups / blog drafts
├── requirements.txt
└── README.md
```

---

## Roadmap

### Phase 1: Foundations (Month 1)

**Week 1: Learn the internals**
- [ ] Work through Karpathy's *Neural Networks: Zero to Hero* up to the makemore lectures (coding along)
- [ ] Read *Attention Is All You Need* and *The Illustrated Transformer*
- [ ] Set up repo, environment and dev log

**Week 2: Data and tokenizer**
- [ ] Collect isiXhosa corpora (SADiLaR, Masakhane, other openly licensed sources)
- [ ] Record each source and its licence in `data/SOURCES.md`
- [ ] Build the cleaning pipeline (deduplication, normalisation, language filtering)
- [ ] Implement byte-level BPE tokenizer: `train`, `encode`, `decode`
- [ ] Unit tests: `decode(encode(text)) == text`
- [ ] Compare tokens-per-word against GPT tokenizers (see [Results](#results))

**Week 3: Model**
- [ ] Implement a GPT-style transformer (embeddings, multi-head attention, MLP, layer norm)
- [ ] Training loop with checkpoints, validation loss and sample generation
- [ ] First training run on CPU, then on a free GPU (Colab or Kaggle)

**Week 4: First release**
- [ ] Clean up code and docs
- [ ] Write post: *"Building an isiXhosa language model from scratch"*
- [ ] Tag `v0.1`

### Phase 2: Systems (Month 2)
- [ ] Baseline inference (naive generation) and baseline benchmarks
- [ ] KV cache: reuse attention keys and values between generation steps
- [ ] FastAPI inference server with streaming responses
- [ ] Dynamic request batching
- [ ] int8 weight quantization
- [ ] Benchmark each step: latency, tokens/sec, memory
- [ ] Write post: *"Making a tiny LLM fast: KV cache, batching and quantization, measured"*

### Phase 3: Evaluation and polish (Month 3)
- [ ] Held-out validation perplexity
- [ ] Tokenizer efficiency report vs. other tokenizers
- [ ] Qualitative evaluation with native speakers (with consent)
- [ ] Public demo (e.g. Hugging Face Spaces)
- [ ] Final write-up and `v1.0`

---

## Getting started

> Commands below describe the intended interface and will work as each phase is completed.

### Requirements
- Python 3.11+
- PyTorch
- (Optional) A GPU, or free Colab / Kaggle notebooks

### Setup
```bash
git clone https://github.com/<your-username>/ulwimi-lm.git
cd ulwimi-lm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Usage (planned)
```bash
# 1. Prepare data
python -m ulwimi.data.prepare --out data/processed/

# 2. Train the tokenizer
python -m ulwimi.tokenizer.train --vocab-size 8000 --input data/processed/train.txt

# 3. Train the model
python -m ulwimi.train --config configs/small.yaml

# 4. Generate text
python -m ulwimi.inference.generate --checkpoint checkpoints/latest.pt --prompt "Molo"

# 5. Run the server
uvicorn ulwimi.server.app:app --reload
```

### Tests
```bash
pytest tests/
```

---

## Data

All training data comes from openly licensed sources. Every source, its licence and how it was processed is recorded in [`data/SOURCES.md`](data/SOURCES.md). Raw data is not committed to this repository.

Candidate sources:
- **SADiLaR** (South African Centre for Digital Language Resources)
- **Masakhane** community datasets
- Other openly licensed isiXhosa text, checked case by case

---

## Results

*To be filled in as the project progresses. No numbers here are invented. Everything is measured and reproducible.*

### Tokenizer efficiency
| Tokenizer | Vocab size | Avg tokens per isiXhosa word |
|-----------|-----------:|-----------------------------:|
| ulwimi BPE | TBD | TBD |
| GPT-2 | 50,257 | TBD |
| Other baseline | TBD | TBD |

### Model
| Model | Params | Layers | Context | Val loss | Perplexity |
|-------|-------:|-------:|--------:|---------:|-----------:|
| ulwimi-small | TBD | TBD | TBD | TBD | TBD |

### Inference performance
| Configuration | Latency (ms/token) | Throughput (tokens/s) | Memory (MB) |
|---------------|-------------------:|----------------------:|------------:|
| Naive baseline | TBD | TBD | TBD |
| + KV cache | TBD | TBD | TBD |
| + batching | TBD | TBD | TBD |
| + int8 quantization | TBD | TBD | TBD |

---

## Limitations

- Small model trained on limited data. Expect grammatical errors and made-up content.
- isiXhosa text available online is skewed towards certain domains (e.g. government, religious texts), which will bias the model.
- Not intended for real-world use.

---

## What I'm learning

Write-ups for each phase live in [`docs/posts/`](docs/posts/), and daily progress is in [`docs/DEVLOG.md`](docs/DEVLOG.md).

## Resources and acknowledgements

- Andrej Karpathy: *Neural Networks: Zero to Hero*, `nanoGPT`, `minbpe`
- Vaswani et al. (2017): *Attention Is All You Need*
- Jay Alammar: *The Illustrated Transformer*
- The Masakhane community and SADiLaR, for their work on African language resources
- `llama.cpp`, as a reference for efficient inference

## Licence

MIT. See [LICENSE](LICENSE).

## Author

**Neyo**, Computer Science, Rhodes University
[GitHub](https://github.com/neyonkomo) · [LinkedIn](https://linkedin.com/in/neyo-nkomo)
