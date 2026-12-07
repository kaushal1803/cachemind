"""CacheMind live demo: ask questions about cache-replacement traces.

    python demo/app.py                      # all traces from data/trace_db, http://127.0.0.1:7860 (about 4 GB RAM)
    python demo/app.py --full               # also load per-access cache contents and history (about 40 GB RAM)
    python demo/app.py --traces lbm         # only traces whose name contains "lbm" (faster start, less RAM)
    python demo/app.py --db data/processed_data.pkl   # read the original pickle instead

See demo/README.md for setup, and for what to consider before exposing the demo to other people.
"""
import argparse
import os
import pickle
import re
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "code_files"))

import ranger  # noqa: E402
from trace_db import load_trace_db  # noqa: E402

MODELS = ["gpt-4o", "gpt-4o-mini", "o3", "gpt-5", "gpt-3.5-turbo"]
BENCHMARK_CSV = REPO / "data" / "Benchmark Questions_GPT - Categorized.csv"

INTRO = """
# CacheMind demo
Ask a question about the cache-replacement traces used in the paper
[*CacheMind: From Miss Rates to Why*](https://doi.org/10.1145/3779212.3790136) (ASPLOS 2026).
The traces cover SPEC CPU2006 **astar**, **lbm** and **mcf** under **LRU**, **Belady**, **MLP** and **PARROT**.
Name a workload, a policy and, if you like, a PC or memory address, e.g. *"What is the miss rate for PC 0x4037ba
on the mcf workload with PARROT?"*

- **Sieve** filters the traces by workload, policy, PC and address, and summarizes what it finds.
- **Ranger** has an LLM write pandas code that pulls the evidence out of the traces.

The retrieved evidence and the generated code are shown under the answer, so you can see what the model was given.
"""


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(REPO / "data" / "trace_db"),
                    help="trace database: a directory from build_trace_db.py, or processed_data.pkl")
    ap.add_argument("--traces", default="", help="comma-separated substrings; load only matching traces")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this machine only)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    ap.add_argument("--full", action="store_true",
                    help="also load the per-access list columns (cache-set contents, access history, eviction "
                         "scores), which Ranger can query; needs about 40 GB of RAM instead of 4 GB")
    ap.add_argument("--no-ranger", action="store_true", help="disable the Ranger retriever")
    return ap.parse_args()


def load_data(db: str, wanted: list, lite: bool) -> dict:
    t = time.time()
    if db.endswith(".pkl"):
        print(f"loading {db} (needs about 45 GB of RAM; only open pickles you trust)", flush=True)
        with open(db, "rb") as f:
            data = pickle.load(f)
        data = {k: v for k, v in data.items() if not wanted or any(w in k for w in wanted)}
        if lite:
            for v in data.values():
                df = v["data_frame"]
                v["data_frame"] = df[[c for c in df.columns if df[c].map(type).ne(list).all()]]
    else:
        index_traces = None
        if wanted:
            import json
            names = json.loads((Path(db) / "traces.json").read_text())
            index_traces = [k for k in names if any(w in k for w in wanted)]
        data = load_trace_db(db, traces=index_traces, lite=lite)
    if not data:
        sys.exit(f"no traces loaded from {db} (filter: {wanted})")
    print(f"loaded {len(data)} traces in {time.time() - t:.0f} s", flush=True)
    return data


def trace_table(data: dict) -> pd.DataFrame:
    rows = []
    for trace_id, entry in data.items():
        workload, _, policy = trace_id.partition("_evictions_")
        m = entry["metadata"]

        def num(pattern):
            found = re.search(pattern, m)
            return found.group(1) if found else ""

        rows.append({
            "trace": trace_id, "workload": workload, "policy": policy.upper(),
            "accesses": num(r"(\d+) total accesses"), "miss rate": num(r"([\d.]+%) miss rate"),
            "wrong evictions": num(r"\(([\d.]+%)\) wrong evictions"),
        })
    return pd.DataFrame(rows)


def example_questions() -> list:
    if not BENCHMARK_CSV.exists():
        return []
    qs = pd.read_csv(BENCHMARK_CSV)
    qs["Type"] = qs["Type"].str.strip()
    wanted = ["Cache Hit/Miss", "Miss Rate", "Policy Comparison", "Count", "Workload Analysis", "Replacement Policy"]
    out = []
    for qtype in wanted:
        match = qs[qs["Type"] == qtype]
        if len(match):
            out.append([match.iloc[0]["Question"], "Sieve"])
            if qtype in ("Miss Rate", "Policy Comparison"):
                out.append([match.iloc[0]["Question"], "Ranger"])
    return out


def build_ui(data, embedder, process_query, sandbox, lite):
    import gradio as gr
    from openai import OpenAI

    def client_for(key: str):
        key = (key or "").strip() or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise gr.Error("Enter an OpenAI API key (or start the demo with OPENAI_API_KEY set).")
        return OpenAI(api_key=key)

    def complete(client, model, prompt):
        resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content

    def ask(question, retriever, answer_model, code_model, api_key, retrieval_only):
        question = (question or "").strip()
        if not question:
            raise gr.Error("Type a question first.")
        code = ""
        if retriever == "Sieve":
            yield "_Retrieving with Sieve…_", "", code
            prompt = process_query(question, data, embedder) + " The correct answer is, "
        else:
            if sandbox is None:
                raise gr.Error("Ranger is disabled on this server.")
            client = client_for(api_key)
            yield f"_Asking {code_model} to write retrieval code…_", "", code
            try:
                result, code = ranger.llm_code_retrieval(question, sandbox, client, code_model)
            except Exception as e:  # noqa: BLE001
                raise gr.Error(f"Code generation failed: {e}")
            prompt = ranger.prompt_gen(str(result), question)
        if retrieval_only:
            yield "_Retrieval only: no answer requested._", prompt, code
            return
        client = client_for(api_key)
        yield f"_Asking {answer_model}…_", prompt, code
        try:
            answer = complete(client, answer_model, prompt)
        except Exception as e:  # noqa: BLE001
            raise gr.Error(f"{answer_model} request failed: {e}")
        yield answer, prompt, code

    retrievers = ["Sieve"] + ([] if sandbox is None else ["Ranger"])
    with gr.Blocks(title="CacheMind demo") as demo:
        gr.Markdown(INTRO)
        if lite and sandbox is not None:
            gr.Markdown("_This server has not loaded the per-access cache-set contents, access history and eviction "
                        "scores, so Ranger cannot use them. Sieve does not need them._")
        with gr.Tab("Ask"):
            with gr.Row():
                with gr.Column(scale=2):
                    question = gr.Textbox(label="Question", lines=3,
                                          placeholder="Does the memory access with PC 0x401dc9 and address 0x47ea85d37f "
                                                      "result in a cache hit or cache miss for the lbm workload and "
                                                      "Parrot replacement policy?")
                    retriever = gr.Radio(retrievers, value="Sieve", label="Retriever")
                    retrieval_only = gr.Checkbox(label="Retrieval only (show the evidence, don't call the answer model)")
                    ask_btn = gr.Button("Ask", variant="primary")
                with gr.Column(scale=1):
                    answer_model = gr.Dropdown(MODELS, value="gpt-4o", label="Answer model", allow_custom_value=True)
                    code_model = gr.Dropdown(MODELS, value="gpt-4o", label="Ranger code model", allow_custom_value=True,
                                             visible=sandbox is not None)
                    api_key = gr.Textbox(label="OpenAI API key", type="password",
                                         placeholder="optional if the server has one",
                                         info="Used for this request only; never stored. Calls are billed to this key.")
            answer = gr.Markdown(label="Answer")
            with gr.Accordion("Prompt sent to the answer model (retrieved evidence)", open=False):
                context = gr.Textbox(show_label=False, lines=16, max_lines=40)
            with gr.Accordion("Ranger: generated retrieval code", open=False, visible=sandbox is not None):
                code = gr.Code(language="python", show_label=False)
            examples = example_questions()
            if examples:
                gr.Examples(examples, inputs=[question, retriever], label="Questions from CacheMindBench")
        with gr.Tab("Traces"):
            gr.Markdown("Traces loaded in this demo, with the summary statistics Sieve gives the model.")
            gr.Dataframe(trace_table(data), interactive=False)
        inputs = [question, retriever, answer_model, code_model, api_key, retrieval_only]
        ask_btn.click(ask, inputs, [answer, context, code])
        question.submit(ask, inputs, [answer, context, code])
    return demo


def main():
    args = parse_args()
    wanted = [w.strip() for w in args.traces.split(",") if w.strip()]
    data = load_data(args.db, wanted, lite=not args.full)
    # Start the Ranger worker before anything reads an API key; it never sees one.
    sandbox = None if args.no_ranger else ranger.RangerSandbox(data)

    from sentence_transformers import SentenceTransformer
    from rag_source import process_query

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    demo = build_ui(data, embedder, process_query, sandbox, lite=not args.full)
    demo.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
