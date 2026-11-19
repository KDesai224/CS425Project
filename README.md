# Jargonaut project

CS425 Group G1T5 project: an evidence-grounded contract question answering and simplification prototype.
A user attaches a contract and asks a question in their own words; the system finds the clauses that
answer it and replies in plain English, with the clauses, their section and page, and checks on the reply.

## Project folders

| Folder | Contents |
|---|---|
| `jargonaut-app/` | The whole system (ingest, router, BM25, Model 1, evidence, Model 2, checks, web chat), unit tests, evaluation scripts and every saved evaluation result. Start with its README; `FINDINGS.md` has what was measured. |
| `deberta-docker/` | Model 1 (DeBERTa evidence extractor): training notebook and Docker setup, plus the training run's log, threshold, settings and test predictions in `runs/` (no weights). |
| `gemma-training/` | Model 2 (Gemma 4 E4B LoRA): data-preparation, training and evaluation scripts, Docker setup, the Runs 1–6 logs, metrics and predictions (see `TRAINING_PROGRESS.md`), and the Model 2 data in `data/`. `lora-sweep/` holds the learning-rate check. No adapter weights. |
| `gemma-eval-docker/` | The Gemma evaluation notebook and Docker setup, plus the saved validation run in `results/val/`. |
| `Notebooks/` | `CUAD_EDA.ipynb` (exploration of CUAD and its split) and `BM25_Retrieval_and_Evaluation.ipynb` (BM25 tuning and Recall@K; writes the `bm25_top10_*.jsonl.gz` files Model 1 trains on). |
| `docs/test-data/` | The ten fictional test contracts (PDF); its README names each file's topic. |
| `data/` | Training and test data (below). |

## Data included

| Path | Contents |
|---|---|
| `data/model1_training/Data Prep.zip` | Model 1's inputs: contract table, questions, contract-level split (346 / 61 / 102), 300-word chunks with 60-word overlap, and `run_all.sh` to rebuild them from CUAD |
| `data/model1_training/BM25/bm25_top10_{train,val,test}.jsonl.gz` | BM25's top 10 chunks for every question, which Model 1's hard negatives and test evaluation use |
| `data/cuad_test_pdfs/` | The 102 CUAD test contracts as PDF files, read by `jargonaut-app/scripts/eval_end_to_end.py` |
| `gemma-training/data/processed/` | Model 2's training, validation and test files: the SimpLegal splits, the 886 synthetic rewrites (`simplegal_train_syn.jsonl`), the strict and cleaned variants, and the augmentation candidates, scores and shards they were built from |
| `gemma-training/data/raw/SimpLegalPref.xlsx` | The public SimpLegal-Pref source file |
| `docs/test-data/` | The fictional contracts used as an independent test set (labels and questions are in `jargonaut-app/eval/fictional*/`) |
| `jargonaut-app/eval/` | Router questions and every saved evaluation result |

## What is not in the repository

Model weights, Hugging Face caches and the public source datasets are left out because of their size.
CUAD v1 (510 contracts, CC BY 4.0, Atticus Project) and ContractNLI are public downloads;
`Data Prep.zip`'s `run_all.sh` downloads CUAD and rebuilds its outputs.

| Asset | How to get it | Where it goes |
|---|---|---|
| Trained Model 1 | Retrain with `deberta-docker/` (62 min on an RTX 3090) | `deberta-docker/runs/deberta-v3-large-squad2_all0_syn0_neg3/final/` |
| Run 6 adapter (Model 2) | Retrain with `gemma-training/` on `data/processed/simplegal_train_syn.jsonl` | `outputs/e4b-r16-lr0.0002-e2-s42-syn/best/` |
| Gemma 4 E4B (`google/gemma-4-E4B-it`) and the NLI model (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`) | Downloaded from Hugging Face on first run | the Hugging Face cache mounted by each `docker-compose.yml` (`gemma-training/.cache/huggingface` by default) |
| Full CUAD v1 (only to rebuild the data) | Public download from the Atticus Project | anywhere; used by `Data Prep.zip`'s `run_all.sh` |

The weights the reported results come from have these SHA-256 checksums:

| File | Size | SHA-256 |
|---|---|---|
| `deberta-docker/runs/deberta-v3-large-squad2_all0_syn0_neg3/final/model.safetensors` | 1,736,105,880 bytes | `8f1ce958ba4cf7ae2fda8689074f9d60205d2d66c2dd5e2d7cc9602a67a6b96b` |
| `deberta-docker/runs/deberta-v3-large-squad2_all0_syn0_neg3/threshold.json` (in git) | | `b57e65b85a88422367dc3861aa563ce19b41ed07364e1549579021d776002e01` |
| `outputs/e4b-r16-lr0.0002-e2-s42-syn/best/adapter_model.safetensors` | 139,602,808 bytes | `0973019d25da4302a03ecc1317e6b68d9b57a2ea57828c3afb86833e140e98bd` |
| `outputs/e4b-r16-lr0.0002-e2-s42-syn/best/adapter_config.json` | | `7509af4ebeb94b636844a888f0b25e46a6697e296bfd132f0746881cffda8c05` |

## Where to download the datasets and models

Training and running the app need only the data already in this repository and the Hugging Face
models (downloaded automatically). CUAD and ContractNLI are needed only to rebuild the data from scratch.

| Data or model | Link | Used for | In this repository |
|---|---|---|---|
| CUAD v1 (Hendrycks et al., 2021; CC BY 4.0, The Atticus Project) | https://github.com/TheAtticusProject/cuad, https://www.atticusprojectai.org/cuad (also Zenodo record 4595826) | Rebuilding the data with `Data Prep.zip`'s `run_all.sh`; source of the 102 test PDFs | Derived data and the 102 test PDFs only |
| ContractNLI (Koreeda and Manning, 2021) | https://stanfordnlp.github.io/contract-nli/ (code: https://github.com/stanfordnlp/contract-nli) | Clauses for the synthetic rewrites (`gemma-training/scripts/07_build_augmentation_set.py`) | No |
| SimpLegal-Pref (GSLD-SimpLegal) | https://github.com/GSLD-SimpLegal/FromJargonToClarity | `gemma-training/scripts/01_prepare_simplegal.py` downloads it | `gemma-training/data/raw/SimpLegalPref.xlsx` |
| DeBERTa-v3-large fine-tuned on SQuAD 2.0 (deepset) | https://huggingface.co/deepset/deberta-v3-large-squad2 | Model 1's starting point | No (downloaded automatically) |
| Gemma 4 E4B (`google/gemma-4-E4B-it`) | https://huggingface.co/google/gemma-4-E4B-it | Model 2 (may need a Hugging Face access token) | No (downloaded on first run) |
| NLI checker (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`) | https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli | The checking step | No (downloaded on first run) |

## How to run it

Everything runs in Docker with an NVIDIA GPU (24 GB; an RTX 3090 was used). Each folder's README
has the full commands; in order. The `docker-compose.yml` files already point at the data folders
above (override with the environment variables `EVIDENCE`, `GRPPROJ`, `CUAD_PDF`, `DATA_PREP`,
`DEBERTA_RUN_DIR`, `ADAPTER`).

1. **Data preparation.** Already done: see `data/model1_training/`. To rebuild, unzip `Data Prep.zip`
   and run its `run_all.sh`, then run `Notebooks/BM25_Retrieval_and_Evaluation.ipynb` for the BM25 files.
2. **Model 1.** In `deberta-docker/`: `docker compose build`, then run `deBERTa_training.ipynb`
   (or headless with `jupyter nbconvert --execute`; see its README). It reads
   `data/model1_training/`, trains, tunes the threshold on validation and scores the test split.
3. **Model 2.** In `gemma-training/`: the data is in `data/processed/` (script 01 rebuilds the
   SimpLegal splits; scripts 07, 08 and 10 build the synthetic training file);
   `scripts/03_train.py --config configs/e4b.yaml` trains, and scripts 04 and 05 generate and
   score rewrites. The exact Run 6 command (the adapter the app uses) is in its README, Step 4.
4. **The app.** Model weights are not included, so steps 2 and 3 must be run first (Model 1 takes
   about an hour and Model 2 under an hour on an RTX 3090). The app expects Model 1 in
   `deberta-docker/runs/deberta-v3-large-squad2_all0_syn0_neg3/` (where step 2 writes it) and the
   Model 2 adapter at `ADAPTER`; point it at the step 3 output with
   `$env:ADAPTER="../gemma-training/outputs/adapters/e4b-r16-lr0.0002-e2-s42-syn/best"`.
   Then, in `jargonaut-app/`:

   ```powershell
   docker compose build
   docker compose up        # open http://localhost:8765 when the log says "Models ready"
   docker compose run --rm jargonaut-app python ask.py contract.pdf "Can I cancel this early?"
   docker compose run --rm jargonaut-app python -m pytest -q tests     # unit tests; no models are loaded
   ```

   The app loads models offline. On a new machine, start it once with `HF_HUB_OFFLINE=0`
   (and `HF_TOKEN` if Hugging Face asks for one) to download Gemma and the NLI model. The
   container sees `data/cuad_test_pdfs/` as `/data/cuad_v1/full_contract_pdf`; set `CUAD_PDF` to
   use another folder of PDFs.
5. **Evaluation.** The scripts in `jargonaut-app/scripts/` (parity, router, calibration, end to
   end on the CUAD test PDFs, the fictional set, the answer-input comparison and the Claude Sonnet
   reference) and how to re-run them are in `jargonaut-app/FINDINGS.md`. Their saved results
   are in `jargonaut-app/eval/`, so the reported figures can be checked without re-running anything.

## Current scope

The deployed pipeline routes questions among ten CUAD topics, retrieves passages with BM25, extracts
candidate spans with DeBERTa, answers the user's question with Gemma (from Model 2's plain-English
rewrite of the clauses when every rewrite passes its checks, otherwise from the clauses), and checks
the answer with heuristics and NLI. "In plain English" under a quoted clause shows Model 2's rewrite.
Scope and settings are described in `jargonaut-app/README.md` and `FINDINGS.md`.
