"""Build docs/data.json for the static replay explorer (docs/index.html) from the run CSVs in data/.

    python demo/build_explorer.py

Each recorded run is a CSV with one row per question: the prompt the model received
(including the retrieved evidence) and its answer. Questions are matched to
CacheMindBench by text; the zero-shot runs read a .docx copy of the benchmark whose
wording differs slightly for one question, so the closest benchmark question is used
when there is no exact match, and the answer keeps the wording the model was asked.
"""
import difflib
import json
import math
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
OUT = REPO / "docs" / "data.json"

TIERS = {
    "Trace-grounded": ["Cache Hit/Miss", "Policy Comparison", "Miss Rate", "Arithmetic", "Count", "Trick Questions"],
    "Architectural reasoning": ["Microarchitecture Concepts", "Code Generation", "Replacement Policy",
                                "Workload Analysis", "Semantic Analysis"],
}
CATEGORY_FIX = {"microarhcitecture concepts": "Microarchitecture Concepts"}

FT_EXAMPLES = "rag_eval_zero-shot_ft_gpt-4o-mini-2024-07-18_ncsu-ece-smirbag_cache-replacement-finetuning-few-shot-examples_BuNbgWlo.csv"
GROUPS = [
    ("sieve-zero", "Sieve, zero-shot", "CacheMind-Sieve retrieval; the model sees the retrieved evidence and the question.", [
        ("gpt-3.5-turbo", "gpt-3.5-turbo_eval_with_bert.csv"),
        ("gpt-4o-mini", "gpt-4o-mini_eval_with_bert.csv"),
        ("gpt-4o", "gpt-4o_eval_with_bert.csv"),
        ("o3", "o3_eval_with_bert.csv"),
    ]),
    ("sieve-one", "Sieve, one-shot", "As zero-shot, plus one worked example of the same question type.", [
        ("gpt-3.5-turbo", "rag_eval_one-shot_gpt-3.5-turbo.csv"),
        ("gpt-4o-mini", "rag_eval_one-shot_gpt-4o-mini.csv"),
        ("gpt-4o", "rag_eval_one-shot_gpt-4o.csv"),
        ("o3", "rag_eval_one-shot_o3.csv"),
    ]),
    ("sieve-few", "Sieve, few-shot", "As zero-shot, plus every worked example of the same question type.", [
        ("gpt-3.5-turbo", "rag_eval_few-shot_gpt-3.5-turbo.csv"),
        ("gpt-4o-mini", "rag_eval_few-shot_gpt-4o-mini.csv"),
        ("gpt-4o", "rag_eval_few-shot_gpt-4o.csv"),
        ("o3", "rag_eval_few-shot_o3.csv"),
    ]),
    ("finetuned", "Fine-tuned gpt-4o-mini", "Sieve, zero-shot, with gpt-4o-mini fine-tuned on traces or on worked examples.", [
        ("ft on 1000 trace records", "ft_gpt-4o-mini_1000-examples_eval_with_bert.csv"),
        ("ft on worked examples", FT_EXAMPLES),
    ]),
    ("ranger", "Ranger", "CacheMind-Ranger: gpt-4o writes pandas code to retrieve the evidence, then gpt-4o answers. Run on 10 questions.", [
        ("gpt-4o", "llm_rag_gpt-4o_eval_output.csv"),
    ]),
    ("open", "Open-weight models", "Sieve, zero-shot, through Hugging Face endpoints. Run on 10 questions.", [
        ("Llama-3.2-1B", "Llama-3.2-1B.csv"),
        ("Llama-3.1-8B", "Llama-3.1-8B.csv"),
        ("Mistral-7B", "Mistral-7B.csv"),
        ("Gemma-3-27B", "Gemma-3-27B.csv"),
        ("DeepSeek-R1-distill-Qwen-32B", "DeepSeek-R1-distill-Qwen-32B.csv"),
        ("Llama-3.1-70B", "Llama-3.1-70B.csv"),
        ("DeepSeek-R1-distill-Llama-70B", "DeepSeek-R1-distill-Llama-70B.csv"),
    ]),
]


def col(df, *names):
    for n in names:
        if n in df.columns:
            return df[n]
    raise KeyError(f"none of {names} in {list(df.columns)}")


def main():
    bench = pd.read_csv(DATA / "Benchmark Questions_GPT - Categorized.csv")
    questions, by_text = [], {}
    for i, row in bench.iterrows():
        cat = str(row["Type"]).strip()
        cat = CATEGORY_FIX.get(cat.lower(), cat)
        text = str(row["Question"]).strip()
        questions.append({"id": i + 1, "text": text, "category": cat, "expected": str(row["Expected_Answer"]).strip()})
        by_text[text] = i
    known = {c for cats in TIERS.values() for c in cats}
    missing = {q["category"] for q in questions} - known
    assert not missing, f"categories not placed in a tier: {missing}"

    prompts, prompt_ix = [], {}
    answers = [dict() for _ in questions]  # per question: run id -> [answer, prompt index, bert or None, question as asked if worded differently]
    groups, fuzzy = [], []
    for gid, label, note, runs in GROUPS:
        group = {"id": gid, "label": label, "note": note, "runs": []}
        for model, fname in runs:
            df = pd.read_csv(DATA / fname)
            rid = f"{gid}:{model}"
            qs, ans = col(df, "Question"), col(df, "Model Answer")
            prm = col(df, "Prompt", "Prompt Used")
            bert = df["BERT Score"] if "BERT Score" in df.columns else None
            n = 0
            for k in range(len(df)):
                text = str(qs.iloc[k]).strip()
                qi = by_text.get(text)
                if qi is None:
                    close = difflib.get_close_matches(text, list(by_text), n=1, cutoff=0.9)
                    if not close:
                        raise SystemExit(f"{fname}: no benchmark question matches {text!r}")
                    qi = by_text[close[0]]
                    fuzzy.append((fname, text[:60], close[0][:60]))
                p = str(prm.iloc[k])
                if p not in prompt_ix:
                    prompt_ix[p] = len(prompts)
                    prompts.append(p)
                b = None if bert is None or pd.isna(bert.iloc[k]) else round(float(bert.iloc[k]), 3)
                a = "" if pd.isna(ans.iloc[k]) else str(ans.iloc[k]).strip()
                asked = None if text == questions[qi]["text"] else text
                answers[qi][rid] = [a, prompt_ix[p], b, asked]
                n += 1
            group["runs"].append({"id": rid, "model": model, "file": fname, "n": n})
        groups.append(group)

    for q, a in zip(questions, answers):
        q["runs"] = a
    out = {
        "tiers": [{"name": t, "categories": cats} for t, cats in TIERS.items()],
        "groups": groups,
        "questions": questions,
        "prompts": prompts,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for f in sorted(set(fuzzy)):
        print("matched by closest text:", f)
    print(f"{len(questions)} questions, {sum(len(g['runs']) for g in groups)} runs, "
          f"{len(prompts)} distinct prompts, {OUT.stat().st_size / 1e6:.1f} MB -> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
