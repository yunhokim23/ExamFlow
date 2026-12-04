import importlib.util, os
for k in ("EMBED_URL", "LLM_GW_URL", "STUDENT_ID"):
    os.environ[k] = "http://dummy"
D = "/home/claude/examflow/ChatGPT_RAG/SQL_RAG_experiments/agents/"
def load(n, f):
    sp = importlib.util.spec_from_file_location(n, D + f)
    mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); return mod
v = load("a02v", "A02v_refusal_v2.py"); x = load("a02x", "A02x_contextual.py")
parsed = x.parse(open("/home/claude/sqlrag/practice_17p.pdf", "rb").read(), "practice_17p.pdf")
text, meta = parsed["text"], {"filename": "practice_17p.pdf"}
raw = v.chunk(text, meta)
n = 0
def chk(c, l):
    global n; n += 1; assert c, l; print("OK", l)
CTX = "직원 표 예제의 정유나 행에 대한 설명"
prompts = []
def ok(messages, **k):
    prompts.append(sum(len(mm["content"]) for mm in messages)); chk_kw(k); return CTX
def chk_kw(k):
    assert k == {"temperature": 0.0, "max_tokens": 80, "thinking": False}, k
x.llm = ok
r = x.chunk(text, meta)
chk(len(r) == len(raw) and all(c["content"] == f"[맥락] {CTX}\n" + o["content"] for c, o in zip(r, raw)), "all prefixed")
chk(all(c["ord"] == o["ord"] and c["meta"]["context"] == CTX and c["meta"]["filename"] == "practice_17p.pdf" for c, o in zip(r, raw)), "ord/meta")
chk(len(prompts) == len(raw) and max(prompts) < 4000, f"calls={len(prompts)} max prompt chars={max(prompts)}")
def boom(messages, **k): raise RuntimeError("x")
x.llm = boom
r = x.chunk(text, meta)
chk([c["content"] for c in r] == [o["content"] for o in raw] and all("context" not in c["meta"] for c in r), "raise -> raw")
calls = []
def b3(messages, **k): calls.append(1); raise RuntimeError("x")
x.llm = b3; x.chunk(text, meta)
chk(len(calls) == 3, f"stops after 3 fails ({len(calls)})")
calls.clear()
seq = []
def mixed(messages, **k):
    seq.append(1)
    if len(seq) in (1, 2, 4, 5): raise RuntimeError("x")
    return "<think>생각\n</think>\n  첫줄 맥락  \n둘째줄"
x.llm = mixed; r = x.chunk(text, meta)
chk(len(seq) == len(raw) and r[2]["content"].startswith("[맥락] 첫줄 맥락\n") and r[0]["content"] == raw[0]["content"], "non-consecutive fails continue; clean reply")
x.llm = lambda m, **k: ""
r = x.chunk(text, meta); chk([c["content"] for c in r] == [o["content"] for o in raw], "empty -> raw")
x.llm = lambda m, **k: "가" * 300
chk(len(x.chunk("abc " * 10, {})[0]["meta"]["context"]) == 80, "cut 80")
t = [0.0]; cnt = []
x.time.monotonic = lambda: t[0]
def slow(messages, **k): cnt.append(1); t[0] += 100; return CTX
x.llm = slow; x.chunk(text, meta)
chk(len(cnt) == 3, f"time budget stops ({len(cnt)})")
x.CONTEXTUAL_ON = False; x.llm = boom
chk([c["content"] for c in x.chunk(text, meta)] == [o["content"] for o in raw], "off -> raw")
# answer with prefixed content
x.CONTEXTUAL_ON = True
Q = "정유나의 부서 ID는?"
pc = [{"chunk_id": 1, "content": f"[맥락] {CTX}\n106 정유나 NULL 101"}]
x.llm = lambda m, **k: "주어진 표에서 정유나의 부서는 명시되지 않았습니다(NULL). [1]"
res = x.answer(Q, pc); chk(res["abstained"] is False, "answer substantive w/ prefix")
x.llm = lambda m, **k: "문서에서 명시된 RAM 용량에 대한 정보는 제공되지 않았습니다. [1260]"
res = x.answer("실습 환경의 RAM 용량은?", pc); chk(res["abstained"] is True and res["text"] == x.NO_ANSWER, "answer refusal w/ prefix")
print("ALL", n, "PASSED; pieces", len(raw))
