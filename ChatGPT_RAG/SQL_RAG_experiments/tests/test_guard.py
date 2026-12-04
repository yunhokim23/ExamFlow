import importlib.util, os, sys
for k in ("EMBED_URL", "LLM_GW_URL", "STUDENT_ID"):
    os.environ[k] = "http://dummy"
path = "/home/claude/examflow/ChatGPT_RAG/SQL_RAG_experiments/agents/A04a_token_guard.py"
spec = importlib.util.spec_from_file_location("a04a", path)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
budget = m.CONTEXT_LIMIT - m.OUTPUT_RESERVE - m.SAFETY_MARGIN
q = "테스트 질문"
def est(ctxs):
    return m._estimate_tokens(m.SYSTEM_PROMPT) + m._estimate_tokens(m._build_user_message(q, ctxs))
mk = lambda n, size: [{"chunk_id": i, "content": ("SELECT a FROM t;\n" * 100)[:size]} for i in range(n)]
c = mk(5, 760); r = m._fit_contexts(m.SYSTEM_PROMPT, q, c)
assert len(r) == 5 and est(r) <= budget, "a"; print("a OK", len(r), est(r))
c = mk(20, 760); r = m._fit_contexts(m.SYSTEM_PROMPT, q, c)
assert 0 < len(r) < 20 and est(r) <= budget and [x["chunk_id"] for x in r] == list(range(len(r))) and len(c) == 20, "b"
print("b OK", len(r), est(r))
c = [{"chunk_id": 1, "content": "SELECT a FROM t;\n" * 1800}]; r = m._fit_contexts(m.SYSTEM_PROMPT, q, c)
assert len(r) == 1 and est(r) <= budget and r[0]["content"].endswith("…") and len(c[0]["content"]) > 29000, "c"
print("c OK", len(r[0]["content"]), est(r))
