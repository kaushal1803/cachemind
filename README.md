# CacheMind

**CacheMind: From Miss Rates to Why — Natural-Language, Trace-Grounded Reasoning for Cache Replacement**
Kaushal Mhapsekar, Azam Ghanbari, Bita Aslrousta, Samira Mirbagher-Ajorpaz (North Carolina State University)
ASPLOS 2026 · [Paper (ACM DL)](https://doi.org/10.1145/3779212.3790136) · [arXiv:2602.12422](https://arxiv.org/abs/2602.12422)

CacheMind is a conversational tool that answers natural-language questions
about cache behavior, such as *"why does this PC cause so many evictions under
LRU?"*. It retrieves the relevant entries from simulated cache-replacement traces
and passes them to an LLM, so answers are grounded in trace data rather than
the model's general knowledge.

This repository contains the code, the CacheMindBench benchmark, and the model
outputs used in the paper.

## Try it

- **[Recorded runs](https://kaushal1803.github.io/cachemind/)**: browse every
  benchmark question with the evidence each model was given and the answer it
  returned in the paper's runs. Nothing to install.
- **[Live demo](demo/README.md)**: ask your own questions against the real
  traces with Sieve or Ranger (`python demo/app.py`, an OpenAI API key, and the
  466 MB trace database).

## Retrievers

CacheMind uses one of two retrievers to pull evidence from the trace database.

| Retriever | How it works | Code |
| --- | --- | --- |
| **CacheMind-Sieve** | Filter-based. Matches the workload and replacement policy named in the question to traces, ranks them by embedding similarity, and filters rows by any PC or memory address in the question. It then computes per-PC statistics (miss rate, reuse distances, wrong evictions) for the prompt. | `process_query` in [`code_files/rag_source.py`](code_files/rag_source.py) |
| **CacheMind-Ranger** | LLM-based. An LLM is given the database schema and writes Python/pandas code that extracts the relevant entries. This handles questions that Sieve's filters do not anticipate. | `llm_code_retrieval` in [`code_files/RAG_application_OpenAI.ipynb`](code_files/RAG_application_OpenAI.ipynb), section *LLM_Retriever Experiment* |

The traces cover SPEC CPU2006 `astar`, `lbm` and `mcf` under Belady's optimal
policy, LRU, PARROT and an MLP-based learned policy.

## CacheMindBench

100 questions with verified answers, in
[`data/Benchmark Questions_GPT - Categorized.csv`](data/Benchmark%20Questions_GPT%20-%20Categorized.csv)
and, in readable form, [`Categorized Benchmark Questions.pdf`](Categorized%20Benchmark%20Questions.pdf).

| Tier | Categories (number of questions) |
| --- | --- |
| Trace-grounded (75) | Cache hit/miss (30), policy comparison (15), miss rate (10), arithmetic (10), count (5), trick questions (5) |
| Architectural reasoning and analysis (25) | Microarchitecture concepts, code generation, replacement policy, workload analysis, semantic analysis (5 each) |

## Repository layout

| Path | Contents |
| --- | --- |
| `code_files/make_rag_dataset.ipynb` | Builds the trace database (`processed_data.pkl`) from raw eviction traces, disassembly and workload source |
| `code_files/rag_source.py` | CacheMind-Sieve retriever and prompt construction |
| `code_files/RAG_application_OpenAI.ipynb` | Main experiments with OpenAI models: Sieve and Ranger, zero-, one- and few-shot prompting, the LlamaIndex baseline, answer scoring (BERTScore), and an interactive chatbot |
| `code_files/RAG_application_HF.ipynb` | Open-weight models served through Hugging Face endpoints |
| `code_files/RAG_application.ipynb` | Local Llama models via `transformers` |
| `code_files/Finetune_OpenAI.ipynb` | Fine-tuning `gpt-4o-mini` through the OpenAI API |
| `analysis/` | Scoring of model answers: LLM-as-judge with Evidently, and lexical-overlap metrics |
| `data/` | Benchmark, prompting examples, fine-tuning samples and model outputs. See [`data/README.md`](data/README.md) |
| `demo/` | Live demo app (Gradio), the Parquet trace-database builder, and the explorer's data builder. See [`demo/README.md`](demo/README.md) |
| `docs/` | Replay explorer: a static page of the recorded runs, served by GitHub Pages |

## Setup

The `code_files/` notebooks were run with Python 3.8 on Linux with a CUDA GPU.
A GPU is only needed for local models (`RAG_application.ipynb`) and is helpful
for the sentence embedder.

```sh
git clone https://github.com/kaushal1803/cachemind.git
cd cachemind
conda create -n cachemind python=3.8
conda activate cachemind
pip install -r requirements.txt
python -m ipykernel install --user --name cachemind
```

`code_files/RAG.yaml` is the full conda export of the environment used for
the paper, if you need every transitive version.

The `analysis/` notebooks use a newer Evidently API that needs Python 3.9 or
later, so they need a separate environment:

```sh
conda create -n cachemind-analysis python=3.9
conda activate cachemind-analysis
pip install -r requirements-analysis.txt
```

### Data

Small files are included in `data/`. The trace database `processed_data.pkl`
(4.9 GB) and the full fine-tuning dumps are distributed separately. Place them
in `data/` (see [`data/README.md`](data/README.md) for checksums), or point
`CACHEMIND_DATA` at another directory.

### Environment variables

| Variable | Used for |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI models, the Ranger retriever, fine-tuning and the LLM judge |
| `HF_TOKEN`, `CACHEMIND_HF_ENDPOINT` | Hugging Face Inference API and your own Inference Endpoint (`RAG_application_HF.ipynb`) |
| `CACHEMIND_DATA` | Data directory (default: `../data` relative to the notebook) |
| `CACHEMIND_RAW` | Raw traces and workload sources for `make_rag_dataset.ipynb` (default: `data/raw`) |

Hosted models are billed to your own API account.

## Running

Run the notebooks from their own folder so that the default `../data` path
resolves.

1. **Ask questions.** Open `code_files/RAG_application_OpenAI.ipynb` and run the
   setup cells, which load `processed_data.pkl` and the sentence embedder. Then
   call `analyze_text_prompt(query, loaded_data)` for Sieve, or
   `analyze_text_prompt_llm(query, loaded_data)` for Ranger.
2. **Run the benchmark.** The *Zero-Shot* and *Few-Shot – One-Shot Prompting*
   sections answer all 100 questions and write one CSV per model to `data/`.
3. **Score answers.** The *Evaluating LLMs* section adds BERTScore. The
   notebooks in `analysis/` apply the LLM judge and lexical metrics.

### Known limitations

- **Ranger runs code written by an LLM.** It passes the generated Python to
  `exec` with access to the trace database. Run it only in an environment you
  are prepared to have modified, such as a container.
- **The `analysis/` notebooks need a missing file.** They read the manually
  graded results, `gpt-4o_eval_with_bert_REFERENCE - full.csv`, which is not
  yet in `data/`. The model-output CSVs in `data/` have an empty `Evaluation`
  column.
- **Raw inputs are not included.** These are the eviction traces and
  workload sources needed to rebuild `processed_data.pkl`, the Mockingjay trace
  used in the chatbot section, and the fine-tuned Llama checkpoint loaded in
  `RAG_application.ipynb`.
- **Some sections need their own data.** The gem5 chatbot sections of
  `RAG_application_OpenAI.ipynb` read `data/exp2.csv`, which is not included.

## Citation

If you use CacheMind or CacheMindBench, please cite:

```bibtex
@inproceedings{mhapsekar2026cachemind,
  author    = {Mhapsekar, Kaushal and Ghanbari, Azam and Aslrousta, Bita and Mirbagher-Ajorpaz, Samira},
  title     = {{CacheMind}: From Miss Rates to Why --- Natural-Language, Trace-Grounded Reasoning for Cache Replacement},
  booktitle = {Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2},
  series    = {ASPLOS '26},
  year      = {2026},
  pages     = {307--322},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  doi       = {10.1145/3779212.3790136}
}
```

GitHub's *Cite this repository* button uses [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE)

This repository is maintained by the authors and does not accept outside pull
requests. Please report problems by opening an issue.
