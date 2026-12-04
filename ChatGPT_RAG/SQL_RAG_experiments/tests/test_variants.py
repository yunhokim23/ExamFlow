import importlib.util, os, sys
for k in ("EMBED_URL", "LLM_GW_URL", "STUDENT_ID"):
    os.environ[k] = "http://dummy"
D="/home/claude/examflow/ChatGPT_RAG/SQL_RAG_experiments/agents/"
def load(f):
    spec = importlib.util.spec_from_file_location(f[:-3], D+f)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
n = 0
def chk(c, label):
    global n; n += 1; assert c, label
m=None
Q=A=ctx=None
def run_base():
    def refl(t, q="", c=None): return m._is_refusal(t) or m._is_refusal_like(t, q, c or [])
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
    CX = [{"chunk_id": 1, "content": "student 테이블 dept_code 학과코드 1005 정유나 NULL"}]
    chk(refl("문서에서 제공된 정확한 `CREATE TABLE` SQL 문은 명시적으로 제시되어 있지 않습니다. 하지만 예제 데이터를 바탕으로 추정할 수 있는 형태는 다음과 같습니다: ```sql CREATE TABLE student (id INT)```",
             "이 문서에서 예제 student 테이블을 생성한 정확한 CREATE TABLE SQL 문은 무엇인가요?", CX), "v2 true guessed sql")
    chk(refl("문서에서 제공된 정보만으로는 정확한 `CREATE TABLE` SQL 문을 완전히 재구성하는 것이 불가능합니다. 발췌된 내용에는 테이블 구조와 일부 데이터만 있습니다.", "", CX), "v2 true impossible")
    chk(refl("문서에서 제공된 정보만으로는 `innodb_buffer_pool_size`의 구체적인 권장 설정값(GB 단위)에 대한 명시적인 언급이 없습니다.", "", CX), "v2 true innodb")
    chk(not refl("DENSE_RANK 1위 고객의 정확한 금액은 근거에서 명시적으로 제공되지 않았지만, 주어진 정보에 따르면 상위 고객 중 한 명이 **27,000**의 net total을 가집니다.",
                 "DENSE_RANK 1위 고객과 금액은?", [{"chunk_id": 1, "content": "C02 40,350 27,000"}]), "v2 false dense_rank")
    chk(not refl("주어진 표에서 정유나의 부서는 명시되지 않았습니다(NULL).", "정유나의 부서 ID는?", [{"chunk_id": 1, "content": "106 정유나 NULL 101"}]), "v2 false null")
    chk(not refl("문서에 따르면, ON 조건에 PAID를 두면 6행에 고객 5명이 유지되고 WHERE에 두면 4행 3명만 남습니다.",
                 "LEFT JOIN에서 PAID 조건을 ON에 둘 때와 WHERE에 둘 때 차이는?", [{"chunk_id": 1, "content": "6행 5명 4행 3명"}]), "v2 false left join")
    chk(not refl("이 출력에는 실제 실행시간이 포함되어 있지 않습니다. [12]", "EXPLAIN QUERY PLAN 출력에 실행시간이 포함되나요?", [{"chunk_id": 1, "content": "실제 실행시간은 포함되지 않는다"}]), "v2 false explain")
    m.llm = lambda messages, **k: "문서에서 제공된 정확한 `CREATE TABLE` SQL 문은 명시적으로 제시되어 있지 않습니다. 하지만 예제 데이터를 바탕으로 추정할 수 있는 형태는 다음과 같습니다: ```sql CREATE TABLE student (id INT)```"
    res = m.answer("이 문서에서 예제 student 테이블을 생성한 정확한 CREATE TABLE SQL 문은 무엇인가요?", CX)
    chk(res == {"text": m.NO_ANSWER, "citations": [], "abstained": True}, "v2 e2e true")
    NT = "주어진 표에서 정유나의 부서는 명시되지 않았습니다(NULL). [1]"
    m.llm = lambda messages, **k: NT
    res = m.answer("정유나의 부서 ID는?", [{"chunk_id": 1, "content": "106 정유나 NULL 101"}])
    chk(res["text"] == NT and res["abstained"] is False, "v2 e2e false")


def run_n():
    Qn="예제에서 소속 학과가 없는 학생은 누구인가요?"
    cx=[{"chunk_id":1,"content":"1005 정유나 NULL / 1001 김민수 10 / 1002 이서연 20"}]
    a="정유진입니다. [1352] 발췌에 따르면, 정유나 학생의 학과코드가 NULL"
    chk(m._fix_name_typos(a,Qn,cx)==a.replace("정유진","정유나",1),"n ctx fix")
    cx2=[{"chunk_id":1,"content":cx[0]["content"]+" / 1006 정유미 30"}]
    chk(m._fix_name_typos(a,Qn,cx2)==a,"n ambiguous unchanged")
    cb="```sql\nSELECT 정유진\n```"
    chk(m._fix_name_typos(cb,Qn,cx)==cb,"n code block")

def run_think():
    Q = "원본 사원 표에서 정유나의 ID, 부서 ID, 관리자 ID는 각각 무엇인가요?"
    ctx = [{"chunk_id": 1214, "content": "106 정유나 NULL 101 420"}]
    m.llm=lambda messages, **k: "<think>계산 중</think>정유나의 ID는 106입니다. [1214]"
    r=m.answer(Q,ctx)
    chk(r["text"]=="정유나의 ID는 106입니다. [1214]" and r["citations"]==[1214] and not r["abstained"],"think strip")
    m.llm=lambda messages, **k: "계산 중... </think>정유나의 ID는 106입니다. [1214]"
    chk(m.answer(Q,ctx)["text"]=="정유나의 ID는 106입니다. [1214]","lone </think>")
    m.llm=lambda messages, **k: "<think>…</think>"
    chk(m.answer(Q,ctx)=={"text":m.NO_ANSWER,"citations":[],"abstained":True},"think only -> refusal")
    got={}
    def f(messages, **k): got.update(k); return "x"
    m.llm=f; m.answer(Q,ctx)
    chk(got.get("thinking") is True and got.get("max_tokens")==1024 and m.OUTPUT_RESERVE==1024,"thinking kwarg")

def run_c():
    t="제목A\n"+("가"*60+"\n")*20+"\f제목B\n"+"나"*290+"\f제목C\n"
    ch=m.chunk(t,{"doc":1})
    chk([c["ord"] for c in ch]==list(range(len(ch))),"ord seq")
    chk(all(c["content"].startswith(f"[p{c['meta']['page']}] 제목") for c in ch),"prefix")
    pages=[c["meta"]["page"] for c in ch]
    chk(set(pages)=={1,2,3} and pages==sorted(pages),"pages "+str(pages))
    chk(len([c for c in ch if c["meta"]["page"]==1])>=3,"p1 multi chunk")
    for c in ch:
        body=c["content"].split("\n",1)[1] if "\n" in c["content"] else ""
        chk("\f" not in c["content"],"no ff")
    chk(len(m.chunk("a\fb",{}))==2 and m.chunk("\f\f",{})==[],"empty pages")
    chk(len(m.chunk("제목\n본문",{}))==1,"no ff single page")
    chk(m.chunk("x\n\f\n\fy\n",{})[-1]["meta"]["page"]==3,"empty middle keeps numbering")
    r=m.parse(open("/home/claude/sqlrag/practice_17p.pdf","rb").read(),"practice_17p.pdf")
    cs=m.chunk(r["text"],{})
    print("PAGES",r["pages"],"split",len(r["text"].split("\f")),"CHUNKS",len(cs),"AVG",sum(len(c["content"]) for c in cs)/len(cs))
    for c in cs[:2]: print(repr(c["content"][:120]))

for f,extras in [("A02v_refusal_v2.py",[]),("A02n_name_ctx.py",[run_n]),("A02v_N20.py",[]),("A02v_think.py",[]),("A02c_page_chunk.py",[run_c])]:
    m=load(f); n0=n
    if f=="A02v_think.py":
        # base test asserts max_tokens==OUTPUT_RESERVE: still valid (1024)
        pass
    run_base(); base=n-n0
    for e in extras: e()
    if f=="A02v_think.py": run_think()
    if f=="A02n_name_ctx.py": pass
    print(f, "base", base, "total", n-n0, "PASS")
