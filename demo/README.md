# CacheMind demos

There are two ways to try CacheMind:

| | What it does | Needs |
| --- | --- | --- |
| **Replay explorer** ([`docs/`](../docs)) | Browse the 100 CacheMindBench questions with the evidence each model was given and the answer it returned in the paper's runs | A web browser. Static page; can be hosted on GitHub Pages |
| **Live demo** (`demo/app.py`) | Ask your own questions. Sieve or Ranger retrieves evidence from the real traces, and an OpenAI model answers | Python, the trace database (466 MB), an OpenAI API key |

## Live demo

### 1. Install

```sh
python3.12 -m venv .venv-demo
source .venv-demo/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r demo/requirements.txt
```

The demo has its own environment because it uses current library versions; the
paper's notebooks keep the Python 3.8 environment in `requirements.txt`.

### 2. Get the trace database

The demo reads `data/trace_db/`, a Parquet copy of `processed_data.pkl`: 12 traces
(astar, lbm and mcf under LRU, Belady, MLP and PARROT), 466 MB.

- **Download** it (link to be added) and unpack it into `data/trace_db/`, or
- **build** it from `processed_data.pkl`, in the paper's environment (`requirements.txt`,
  about 45 GB of RAM, 10 minutes):

  ```sh
  python demo/build_trace_db.py data/processed_data.pkl data/trace_db
  ```

  The script reads every converted trace back and checks that it is identical
  to the pickle, value for value and type for type.

### 3. Run

```sh
export OPENAI_API_KEY=...        # optional: visitors can also paste their own key
python demo/app.py
```

Open http://127.0.0.1:7860. Startup takes about 45 s and 4 GB of RAM.

By default the demo leaves out three per-access columns: the cache-set contents,
the access history and the eviction scores. Sieve never uses them. Ranger can
query them, so `--full` loads them as well, at about 3.5 minutes and 40 GB of
RAM, the same as `processed_data.pkl` in the notebooks. `--traces lbm,astar`
loads only matching traces. Other options: `--port`, `--host`, `--share`,
`--no-ranger`, and `--db` to read `processed_data.pkl` directly.

### Using it

- **Sieve** filters the traces by the workload, policy, PC and address named in
  the question and computes per-PC statistics. It needs no API key until the
  answer step; tick *Retrieval only* to see the evidence without calling a model.
  Run on the 100 benchmark questions, it gives the same prompts as the paper's
  recorded runs, line for line. Only the order of the "workloads involved" and
  "policies involved" lists varies, because `rag_source.py` builds them from a
  Python set, whose order changes from one process to the next.
- **Ranger** asks the *Ranger code model* to write pandas code against the
  trace database, runs it in a sandbox, and passes the result to the answer model.
  Its prompts are those of the paper's notebook, word for word.
- The answer and code models default to `gpt-4o`, the model used for most
  of the paper's results. Any OpenAI chat model name can be typed in.
- The prompt sent to the answer model and Ranger's generated code are shown
  under each answer.

### Sharing the live demo

By default the demo listens on this machine only (`127.0.0.1`). Before you let
other people use it, consider:

- **Who pays for the questions.** If the server has `OPENAI_API_KEY` set, every
  visitor's question is billed to that key. For a demo open to strangers, start
  it without the variable so visitors paste their own key; a pasted key is used
  for that one request and is not stored or logged.
- **How people reach it.** For colleagues, an SSH tunnel keeps it private:
  `ssh -L 7860:127.0.0.1:7860 <server>`, then open http://127.0.0.1:7860.
  `--host 0.0.0.0` opens it to your network, and `--share` creates a public
  `gradio.live` link that anyone holding it can use for 72 hours.
- **Ranger runs code written by an LLM.** It runs in a separate worker
  process that is started before any API key is read and that deletes API keys
  from its environment. Each piece of code runs in a fresh child process that
  cannot open files or network connections, start programs or write files, and
  is stopped after 30 s of CPU time or 8 GB of extra memory; `open`, `eval`,
  `exec` and most imports are removed. Testing showed these attempts blocked:
  reading files and `/proc`, network access through pandas, spawning shells,
  reading the API key, infinite loops and memory exhaustion. This is still not
  a security boundary like a container or VM. For a public deployment, run the
  demo in a container, or disable Ranger with `--no-ranger`.

## Replay explorer

`docs/index.html` loads `docs/data.json`, which `demo/build_explorer.py` builds
from the run CSVs in `data/`:

```sh
python demo/build_explorer.py      # rebuild docs/data.json after changing data/
python -m http.server -d docs      # preview at http://127.0.0.1:8000
```

To publish it, enable GitHub Pages for the repository: *Settings → Pages →
Deploy from a branch → `main`, folder `/docs`*. The explorer will be at
`https://kaushal1803.github.io/cachemind/`.

It shows 22 runs: Sieve with zero-, one- and few-shot prompting on four OpenAI
models, two fine-tuned gpt-4o-mini variants, Ranger with gpt-4o (10 questions),
and seven open-weight models (10 questions). Runs whose CSV holds only errors,
and two whose model is not recorded, are left out. Five zero-shot runs were
asked an earlier wording of question 77 (a 32-bit rather than 64-bit CPU); the
explorer shows the wording each run received.
