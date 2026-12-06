# CacheMind data

The notebooks read everything from this directory. They locate it via the
`CACHEMIND_DATA` environment variable, which defaults to `../data` relative to
the notebook, i.e. this folder.

Files in this directory fall into two groups:

- **Included in the repository**: the CacheMindBench questions, few-shot
  examples, fine-tuning samples, and the model outputs behind the paper's
  evaluation (about 11 MB in total).
- **Distributed separately**: the trace database and the full training-set
  dumps, which are several GB each.

## Large files (not in git)

These must be placed in this directory before running the RAG notebooks.

| File | Size | SHA-256 | Produced by |
| --- | --- | --- | --- |
| `processed_data.pkl` | 4.9 GB | `6f7c29a36354053d6ad29162481b5601afa88cc4e696c2954b029ea7b8fd65dd` | `code_files/make_rag_dataset.ipynb` |
| `llm_training_data_with_program_semantics.json` | 6.3 GB | `8104670da35f0dc96669f5d4d3a1cda807cfc7584c2efba90ebfbaada2fa12e2` | `code_files/make_rag_dataset.ipynb` (last section) |
| `openai_training_data_with_program_semantics.jsonl` | 6.6 GB | `aa30ff719c386f26631dfa6fdb1d39451a68bca08e0f195e786f47bb7727826b` | OpenAI chat-format version of the file above |

**Download:** _link to be added once the files are archived._

Verify a download with:

```sh
sha256sum -c <<'EOF'
6f7c29a36354053d6ad29162481b5601afa88cc4e696c2954b029ea7b8fd65dd  processed_data.pkl
EOF
```

`processed_data.pkl` is a Python pickle. Only load copies obtained from the
link above. Unpickling a file from an untrusted source can execute arbitrary
code.

### Structure of `processed_data.pkl`

A dict keyed by trace ID `<workload>_evictions_<policy>`, for example
`mcf_evictions_parrot`. Workloads are SPEC CPU2006 `astar`, `lbm` and `mcf`.
Policies are `belady`, `lru`, `mlp` and `parrot`. Each value is a dict with:

- `data_frame`: a pandas DataFrame with one row per cache access. Columns
  include `program_counter`, `memory_address`, `cache_set_id`, `evict`
  (`Cache Hit` / `Cache Miss`), `evicted_address`,
  `accessed_address_reuse_distance`, `evicted_address_reuse_distance`,
  `function_name`, `function_code`, `assembly_code` and
  `cache_line_eviction_scores`.
- `metadata`: a text summary of the whole trace (miss rate, evictions, wrong
  evictions, recency correlation).
- `description`: the replacement-policy and workload descriptions.

## Included files

### CacheMindBench questions

| File | Contents |
| --- | --- |
| `Benchmark Questions_GPT - Categorized.csv` | The 100 benchmark questions with `Type` (category) and `Expected_Answer` |
| `Benchmark Questions_GPT.docx` | The same 100 questions, as alternating question/answer paragraphs |
| `10_questions.docx` | A 10-question sample (nine taken from the benchmark), used for quick runs |
| `Questions_Emergence.docx` | 10 questions used for the open-weight model comparison |

The categorized PDF at the repository root has the same questions in readable
form.

### Prompting and fine-tuning inputs

| File | Contents |
| --- | --- |
| `cache_examples - list.csv` | 33 worked examples (`Type`, `input`, `output`) used for one-shot and few-shot prompting |
| `openai_finetune_data_v2.jsonl` | The same examples in OpenAI chat fine-tuning format |
| `limited_100_examples.jsonl`, `limited_1000_examples.jsonl` | First 100 and 1000 records of `openai_training_data_with_program_semantics.jsonl` |

### Model outputs

Each file holds one model's answers to the benchmark: the question, the
expected answer, the model's answer, and the full prompt sent to the model.
The `Evaluation` column is empty in these files. The manually graded results
are not yet in the repository (see the README).

| Files | Experiment |
| --- | --- |
| `<model>_eval_output.csv` | RAG with the CacheMind-Sieve retriever, zero-shot (`gpt-3.5-turbo`, `gpt-4o-mini`, `o3`, and `ft_gpt-4o-mini_1000-examples`, the model fine-tuned on `limited_1000_examples.jsonl`). `gpt-4o_eval_output.csv` is a later 10-question run on `10_questions.docx`; the full `gpt-4o` run is in `gpt-4o_eval_with_bert.csv` |
| `<model>_eval_with_bert.csv` | The same runs with a `BERT Score` column added |
| `rag_eval_{one,few}-shot_<model>.csv` | Sieve with one-shot and few-shot prompting, using `cache_examples - list.csv` |
| `rag_eval_zero-shot_ft_gpt-4o-mini-…_BuNbgWlo.csv` | Zero-shot run of the model fine-tuned on `openai_finetune_data_v2.jsonl` |
| `one_shot_eval_output.csv`, `few_shot_eval_output.csv` | Earlier one-shot and few-shot runs |
| `llm_rag_gpt-4o_eval_output.csv` | The CacheMind-Ranger (LLM code-generation) retriever on `10_questions.docx` |
| `Llama-3.2-1B.csv`, `Llama-3.1-8B.csv`, `Llama-3.1-70B.csv`, `Mistral-7B.csv`, `Gemma-3-27B.csv`, `DeepSeek-R1-distill-Qwen-32B.csv`, `DeepSeek-R1-distill-Llama-70B.csv` | Open-weight models on `Questions_Emergence.docx` |
| `HuggingFaceEndpoint_eval_output.csv`, `meta-llama_Llama-3.1-8B_eval_output.csv` | Raw outputs from the Hugging Face notebook |
