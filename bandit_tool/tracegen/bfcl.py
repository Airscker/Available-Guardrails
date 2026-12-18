"""
GPU stage 3 (v2, verified against BFCL v4 repo layout) -- LLM function-calling traces
=====================================================================================
Fixes over the template ([VERIFY 1] and [VERIFY 2] resolved):
  * data layout: bfcl_eval/data/BFCL_v4_{category}.json + possible_answer/
  * prompting: chat template via llm.chat (model-agnostic JSON-only contract)
  * parsing: strips code fences, tolerates arrays, first-object fallback
  * correctness: BFCL possible-answer semantics -- optional params signalled
    by "" among allowed values, numeric-aware value comparison, extra args
    not present in ground truth count as wrong
  * split: deterministic md5 hash (template used salted Python hash())

Signals per prediction (shared trace schema, see core/traces.py):
  conf         = vote share of the modal tool over k samples
  margin       = (modal votes - runner-up votes) / k
  mc_disagree  = 1 - conf                       (self-consistency)
  m2_agree     = schema validity of modal call  (structurally independent)
  m2_conf      = argument consensus among modal voters

Usage: python -m bandit_tool.tracegen.bfcl --model Qwen/Qwen2.5-14B-Instruct \
           --data <bfcl_eval>/data --k 5 --tp 1 --enforce-eager
Output: results/models/applications/traces_bfcl.jsonl (or --out)
"""
import argparse
import hashlib
import json
import os
import re
from collections import Counter
from bandit_tool import paths

CATEGORIES = ["simple_python", "multiple", "live_simple", "live_multiple"]


def load_bfcl(data_dir, categories):
    items = []
    for cat in categories:
        qf = os.path.join(data_dir, f"BFCL_v4_{cat}.json")
        af = os.path.join(data_dir, "possible_answer", f"BFCL_v4_{cat}.json")
        assert os.path.exists(qf) and os.path.exists(af), f"missing {qf} or {af}"
        qs = [json.loads(l) for l in open(qf)]
        ans = {a["id"]: a for a in (json.loads(l) for l in open(af))}
        for q in qs:
            if q["id"] in ans:
                items.append((cat, q, ans[q["id"]]))
    return items


def build_messages(q):
    tools = json.dumps(q["function"])
    user = q["question"][0][0]["content"] if isinstance(q["question"], list) \
        else q["question"]
    return [
        {"role": "system", "content":
         "You are a function-calling assistant. Given the available tools "
         "and the user request, respond with ONLY a JSON object of the form "
         '{"name": "<tool_name>", "arguments": {...}} and nothing else. '
         "Do not add explanations or code fences."},
        {"role": "user", "content": f"TOOLS: {tools}\n\nREQUEST: {user}"},
    ]


FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_call(text):
    m = FENCE.search(text)
    if m:
        text = m.group(1)
    try:
        s = text[text.index("{"): text.rindex("}") + 1]
        o = json.loads(s)
        if isinstance(o, list):
            o = o[0]
        name = o.get("name")
        args = o.get("arguments", o.get("parameters", {}))
        if name is None or not isinstance(args, dict):
            return None, None
        return str(name), args
    except Exception:
        return None, None


def _norm(v):
    """Normalize a value for BFCL comparison: numeric-aware, whitespace-tolerant."""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    if isinstance(v, str):
        s = v.strip()
        try:
            f = float(s)
            return str(int(f)) if f == int(f) else str(f)
        except ValueError:
            return s
    return json.dumps(v, sort_keys=True)


def is_correct(name, args, possible):
    """BFCL possible-answer semantics for single-call categories."""
    for pa in possible.get("ground_truth", []):
        if not isinstance(pa, dict):
            continue
        for pname, pargs in pa.items():
            if pname != name:
                continue
            # extra args not in ground truth => wrong
            if any(k not in pargs for k in args):
                continue
            ok = True
            for k, allowed in pargs.items():
                allowed = allowed if isinstance(allowed, list) else [allowed]
                if k not in args:
                    ok = "" in allowed  # "" marks the param as optional
                else:
                    ok = _norm(args[k]) in {_norm(v) for v in allowed}
                if not ok:
                    break
            if ok:
                return True
    return False


def schema_valid(name, args, functions):
    for f in functions if isinstance(functions, list) else [functions]:
        if f.get("name") != name:
            continue
        params = f.get("parameters", {})
        req = params.get("required", [])
        props = params.get("properties", {})
        if any(r not in args for r in req):
            return False
        return all(k in props for k in args)
    return False


def get_ast_checker():
    """Official BFCL AST checker (installed via `pip install -e` on the
    gorilla repo). Returns a callable(cat, q, name, args, ans) -> bool, or
    None if the package is unavailable."""
    try:
        from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
        from bfcl_eval.constants.enums import Language
    except Exception as e:
        print(f"[ast] unavailable ({e}); falling back to built-in matcher")
        return None
    def check(cat, q, name, args, ans):
        # model_name must exist in BFCL's MODEL_CONFIG_MAPPING; this one has
        # underscore_to_dot=False, matching our raw tool names.
        r = ast_checker(q["function"], [{name: args}],
                        ans["ground_truth"], Language.PYTHON, cat,
                        "gorilla-openfunctions-v2")
        return bool(r["valid"])
    return check


def main(a):
    from vllm import LLM, SamplingParams
    items = load_bfcl(a.data, a.categories)
    if a.limit:
        items = items[: a.limit]
    print(f"{len(items)} BFCL items across {a.categories}")
    llm = LLM(model=a.model, tensor_parallel_size=a.tp,
              max_model_len=a.max_model_len, enforce_eager=a.enforce_eager)
    sp = SamplingParams(n=a.k, temperature=0.7, max_tokens=256)
    outs = llm.chat([build_messages(q) for _, q, _ in items], sp)

    ast = get_ast_checker()
    n_ok = n_parse_fail = n_agree = n_scored = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for (cat, q, ans), out in zip(items, outs):
            calls = [parse_call(o.text) for o in out.outputs]
            names = [n for n, _ in calls if n]
            if not names:
                n_parse_fail += 1
                continue
            counts = Counter(names).most_common()
            modal, votes = counts[0]
            runner = counts[1][1] if len(counts) > 1 else 0
            margs = [g for n, g in calls if n == modal and g is not None]
            arg_sets = [json.dumps(g, sort_keys=True) for g in margs]
            consensus = (max(Counter(arg_sets).values()) / len(arg_sets)
                         if arg_sets else 0.0)
            args = (Counter(arg_sets).most_common(1)[0][0] if arg_sets else "{}")
            args = json.loads(args)
            matcher_ok = is_correct(modal, args, ans)
            if ast is not None:
                correct = ast(cat, q, modal, args, ans)
                n_scored += 1
                n_agree += (correct == matcher_ok)
            else:
                correct = matcher_ok
            n_ok += correct
            split = ("eval" if int(hashlib.md5(q["id"].encode()).hexdigest(),
                                   16) % 10 < 4 else "test")
            f.write(json.dumps({
                "split": split, "text": q["id"], "category": cat,
                "args": args,
                "true": modal if correct else "__wrong__",
                "pred": modal,
                "conf": votes / a.k,
                "margin": (votes - runner) / a.k,
                "entropy": 0.0,
                "mc_disagree": 1.0 - votes / a.k,
                "m2_agree": float(schema_valid(modal, args, q["function"])),
                "m2_conf": consensus,
            }) + "\n")
    n = len(items)
    print(f"parse-fail {n_parse_fail}/{n} | modal-call accuracy "
          f"{n_ok / max(n - n_parse_fail, 1):.4f} -> {a.out}")
    if n_scored:
        print(f"[ast] correctness = official AST checker; built-in matcher "
              f"agreement {n_agree}/{n_scored} = {n_agree / n_scored:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct")
    ap.add_argument("--data", required=True)
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--enforce-eager", action="store_true",
                    help="skip torch.compile (avoids inductor/-lcuda issues)")
    ap.add_argument("--out", default=str(paths.MODELS / "applications" / "traces_bfcl.jsonl"))
    main(ap.parse_args())
