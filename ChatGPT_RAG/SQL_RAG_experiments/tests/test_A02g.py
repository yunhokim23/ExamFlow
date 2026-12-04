import importlib.util, os
for k in ("EMBED_URL", "LLM_GW_URL", "STUDENT_ID"):
    os.environ[k] = "http://dummy"
path = "/home/claude/examflow/ChatGPT_RAG/SQL_RAG_experiments/agents/A02g_guard_refusal_name.py"
spec = importlib.util.spec_from_file_location("a02g", path)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
n = 0
def chk(c, label):
    global n; n += 1; assert c, label; print("OK", label)
def refl(t): return m._is_refusal(t) or m._is_refusal_like(t)
T = ["문서에서 명시된 SQLite 패치 버전에 대한 정보는 제공되지 않았습니다. 따라서 … [문서에서 찾을 수 없습니다.] [1216]",
     "문서에서 명시된 실습 환경의 RAM 용량에 대한 정보는 제공되지 않았습니다. [1260] 발췌들은 …",
     "SQLite 패치 버전은 문서에서 찾을 수 없습니다", "문서에서 찾을 수 없습니다."]
F = ["이 출력에는 실제 실행시간이 포함되어 있지 않습니다. [12]",
     "NULL은 NULL과도 같지 않으므로 어떤 행과도 일치하지 않습니다.",
     "지원팀은 employees에 해당 부서의 행이 없어서 그룹이 생기지 않습니다.",
     "정유나의 직속 관리자 이름은 김하늘입니다. 하지만 … 언급은 없습니다.",
     "전체 행 수는 **8**이고, 고유 사원 수는 **3**입니다."]
for t in T: chk(refl(t), "refusal True: " + t[:25])
for t in F: chk(not refl(t), "refusal False: " + t[:25])
Q = "원본 사원 표에서 정유나의 ID, 부서 ID, 관리자 ID는 각각 무엇인가요?"
A = "정유진의 ID는 106, 부서 ID는 NULL, 관리자 ID는 101입니다. [1214]"
ctx = [{"chunk_id": 1214, "content": "106 정유나 NULL 101 420"}]
chk(m._fix_name_typos(A, Q, ctx) == A.replace("정유진", "정유나"), "name fix")
ctx2 = ctx + [{"chunk_id": 1215, "content": "107 정유진 10 101 300"}]
chk(m._fix_name_typos(A, Q, ctx2) == A, "name keep")
chk(m._fix_name_typos("김하늘이 관리자입니다.", Q, ctx) == "김하늘이 관리자입니다.", "noop name")
cb = "```sql\nSELECT 정유진\n```"
chk(m._fix_name_typos(cb, Q, ctx) == cb, "code block")
ic = "값 `정유진` 과 정유진"
chk(m._fix_name_typos(ic, Q, ctx) == "값 `정유진` 과 정유나", "inline code")
Q2 = "SELF JOIN 예제에서 정유나의 직속 관리자 이름은 무엇이며 어떤 열을 연결하나요?"
C2 = [{"chunk_id": 1, "content": "정유나는 manager_id가 101이므로 관리자 김하늘이 표시된다. 연결 방향을 바꾸면 관리자의 부하를 찾는다. 예제에서"}]
for t in ["관리하는 사원은 김하늘입니다.", "예제의 결과에서 관리할 수 있습니다.", "연결하면 됩니다."]:
    chk(m._fix_name_typos(t, Q2, C2) == t, "regress unchanged: " + t[:12])
chk(m._fix_name_typos("정유진의 직속 관리자는 김하늘입니다.", Q2, C2).startswith("정유나의"), "regress 정유진 fixed")
m._fix_name_typos("정유가 급여 조건을 만족합니다", Q2, C2); chk(True, "2-syllable no crash")
budget = m.CONTEXT_LIMIT - m.OUTPUT_RESERVE - m.SAFETY_MARGIN
q = "테스트 질문"
est = lambda c: m._estimate_tokens(m.SYSTEM_PROMPT) + m._estimate_tokens(m._build_user_message(q, c))
mk = lambda k, size: [{"chunk_id": i, "content": ("SELECT a FROM t;\n" * 100)[:size]} for i in range(k)]
c = mk(5, 760); r = m._fit_contexts(m.SYSTEM_PROMPT, q, c)
chk(len(r) == 5 and est(r) <= budget, "guard a")
c = mk(20, 760); r = m._fit_contexts(m.SYSTEM_PROMPT, q, c)
chk(0 < len(r) < 20 and est(r) <= budget and [x["chunk_id"] for x in r] == list(range(len(r))) and len(c) == 20, "guard b")
c = [{"chunk_id": 1, "content": "SELECT a FROM t;\n" * 1800}]; r = m._fit_contexts(m.SYSTEM_PROMPT, q, c)
chk(len(r) == 1 and est(r) <= budget and r[0]["content"].endswith("…") and len(c[0]["content"]) > 29000, "guard c")
kw = {}
def fake(ret):
    def f(messages, **k): kw.update(k); return ret
    return f
m.llm = fake("문서에서 명시된 실습 환경의 RAM 용량에 대한 정보는 제공되지 않았습니다. [1260]")
res = m.answer(Q, ctx)
chk(res == {"text": m.NO_ANSWER, "citations": [], "abstained": True}, "e2e refusal")
chk(kw.get("max_tokens") == m.OUTPUT_RESERVE, "max_tokens passed")
m.llm = fake(A)
res = m.answer(Q, ctx)
chk(res["text"].startswith("정유나의 ID") and res["citations"] == [1214] and res["abstained"] is False, "e2e name fix")
print("ALL", n, "PASSED")
