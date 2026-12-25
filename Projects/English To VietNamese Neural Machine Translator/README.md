# English-to-Vietnamese Neural Machine Translator

An end-to-end English-to-Vietnamese neural machine translation system built from scratch in **PyTorch** (custom byte-level BPE tokenizer + 5.06M-parameter encoder-decoder Transformer), served through a **FastAPI** backend and **React + Vite** frontend.

[Open training in Colab](https://colab.research.google.com/github/VuxLaan156/Study/blob/main/Projects/English%20To%20VietNamese%20Neural%20Machine%20Translator/colab/Translator_1M.ipynb) · [Benchmark code](training/benchmarks) · [Results](training/benchmarks/results)

## Architecture

```mermaid
flowchart TD
    A[Parallel English and Vietnamese text] --> B[Clean and split data]
    B --> C[Fit byte-level BPE on training text]
    C --> D[Tokenized sentence pairs]
    D --> E[PyTorch Transformer training]
    E --> F[Best validation checkpoint]
    F --> G[Greedy and beam search benchmarks]
    F --> H[Translation model]
    C --> H
    I[React client] -->|English text| J[FastAPI /predict]
    J --> H
    H -->|Vietnamese text| I
```

## Model and data

- **Model (`training/src/model.py`):** 4-layer encoder, 4-layer decoder, `d_model = 128`, `nhead = 8`, `dim_feedforward = 512`, `dropout = 0.1`, learned positional embeddings (512 positions), **5,062,976 parameters**.
- **Tokenizer (`training/src/datapreprocessing.py`):** Custom **8,000-token** byte-level BPE tokenizer trained from scratch on the cleaned training split only (`PAD=0, UNK=1, BOS=2, EOS=3`, SHA-256 `43c346b1...`).
- **Dataset (`KietReal/Vietnamese-English-translation`):** HTML stripping, whitespace normalization, Unicode NFC, max retained sequence length 169 tokens:
  - **Train:** `6,283,404` retained pairs (from `6,355,063`)
  - **Validation:** `74,126` retained pairs (from `75,000`)
  - **Test:** `24,742` retained pairs (from `25,000`)

## Verified Results

All BLEU and chrF2 scores use **SacreBLEU 2.6.0** (`BLEU`: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`; `chrF2`: `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`).

### 1. Training Progression (Full 24,742-Pair Test Split, Greedy, Max 256 Tokens)

| Run (Seed 42) | Best Epoch | Total Steps | Val Loss | Val PPL | BLEU | chrF2 | Rep3x | LenCap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100K × 40` (baseline, `bs=32`) | 39 | 121,875 | 2.9456 | 19.02 | 15.01 | 32.32 | 261 (1.05%) | 46 |
| `500K × 8` (same step budget, `bs=32`) | 8 | 125,000 | 2.7064 | 14.98 | 17.36 | 35.28 | 151 (0.61%) | 15 |
| `500K × 35` (continued, `bs=32`) | 35 | 546,875 | 2.1003 | 8.17 | 27.23 | 44.87 | 54 (0.22%) | 12 |
| **`1M (ep 36 → 60)` (warm-start, `bs=128, bf16`)** | **60** | **742,200** | **1.8457** | **6.33** | **31.95** | **49.04** | **24 (0.10%)** | **4** |

- Full test decoding of `ep60` (`batch_size = 192`, NVIDIA L4): **47.60 s** (~**519.8 sent/s**), 0 empty outputs.
### 2. Beam Search vs. Greedy Decoding (`ep60`, 300 Validation Pairs, Seed 42, RTX 4060)

Single-sentence (`batch_size = 1`) latency measured with CUDA synchronization and rotated interleaving across `k = 1, 3, 5` (verified `k = 1, α = 0.0` matches `test.translate` on `20/20` pairs):

| Decoding | k | α | chrF2 | BLEU | Median (ms/sent) | Mean (ms/sent) | p95 (ms/sent) | Output tok/s |
| --- | -: | -: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 0.0 | 49.00 | 31.57 | 85.48 | 108.76 | 293.24 | 286.0 |
| **Beam Search** | **3** | **0.6** | **50.38** (+1.38) | **33.15** (+1.58) | **100.68** | **128.13** | **343.27** | **242.2** |
| Beam Search | 5 | 0.6 | 50.11 (+1.11) | 32.92 (+1.35) | 103.07 | 129.65 | 337.97 | 239.1 |

- Beam width 3 improved BLEU by 1.58 at a cost of 15.2 ms in median latency.

### 3. Pretrained Baseline Comparison (500 Held-Out Test Pairs, Seed 42, RTX 4060, Greedy, `batch_size = 32`)

| Model | Parameters | Size Ratio | chrF2 | BLEU | ms/sent | sent/s | Rep3x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Custom Transformer (`ep60`)** | 5,062,976 | 1.0× | **48.84** | **32.36** | **11.67** | **85.7** | 0 |
| `Helsinki-NLP/opus-mt-en-vi` | 72,149,504 | 14.3× | 37.86 | 19.02 | 28.81 | 34.7 | 5 |

This comparison uses 500 in-domain pairs, including legal and technical text. The scores do not establish performance on general translation tasks. Rep3x counts consecutive threefold repeats of a trigram. LenCap counts outputs that reached the generation limit.

## Training

[Two-stage notebook](colab/Translator_1M.ipynb) · [Original 500K run](colab/Translator_500k.ipynb) · [Resume to epoch 20](colab/Translator_500k_ep20.ipynb)

The two-stage notebook reconstructs the training workflow from the saved trainer and run history. Use the original 500K and 1M ZIPs in Google Drive. The older notebooks verify the original 500K archive hash. The epoch-60 best.pt and its tokenizer are tracked with Git LFS. Training archives, last.pt and Drive files stay local.

For a new run without the archives, install PyTorch and the dependencies below. Run these commands from the project directory. Preprocessing downloads the source corpus. Seeded subsets of a regenerated dataset may differ from the archived splits.

```bash
python -m pip install -r training/requirements-eval.txt tqdm
python training/src/datapreprocessing.py --max-length 169
python training/src/train.py --train-samples 500000 --epochs 35 --batch-size 32 --output-dir runs/500k
python training/src/train.py --warm-start runs/500k/last.pt --train-samples 1000000 --batch-size 128 --amp bf16 --epochs 60 --output-dir runs/1m
```

Use an empty directory for each new stage. Warm start transfers weights and counters and creates a fresh optimizer. To recover within a stage, replace the warm start argument with `--resume runs/1m/last.pt` and keep the same data, seed and batch settings. Epochs specify the total target.

## Evaluation

Fetch the bundled checkpoint and tokenizer as shown below. Keep the processed dataset and tokenizer in training/src/processed_data. Run each decoder before its scorer. The pretrained comparison downloads Helsinki-NLP/opus-mt-en-vi.

```bash
python -m unittest discover -s training/src -p test_evaluation.py -v
python training/benchmarks/decode_full.py
python training/benchmarks/score_full.py
python training/benchmarks/benchmark_beam.py
python training/benchmarks/score_beam.py
python -m pip install transformers sentencepiece sacremoses
python training/benchmarks/benchmark_pretrained.py
python training/benchmarks/score_pretrained.py
```

Generated outputs stay in training/benchmarks/evaluation. Published summaries are in [results](training/benchmarks/results).

### Run Backend API (FastAPI)

Install Git LFS and Python 3.11+ before starting. From the repository root, fetch just the inference files for this project. The API loads the epoch-60 checkpoint (60.9 MB, BLEU 31.95 on 24,742 test pairs). No training data is needed for inference.

```powershell
git lfs install
git lfs pull --include="Projects/English To VietNamese Neural Machine Translator/training/src/checkpoints/*"
cd "Projects/English To VietNamese Neural Machine Translator"
python -m pip install torch tokenizers fastapi uvicorn
```

From the project directory, start the API:

```powershell
cd backend
python -m uvicorn main:app --reload
```

- Health check: `GET http://127.0.0.1:8000/`
- Translate endpoint: `POST http://127.0.0.1:8000/predict` with JSON `{"text": "I hope you will be better."}`

### Run Frontend UI (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173/`.
