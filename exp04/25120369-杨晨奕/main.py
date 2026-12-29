# 关于这份代码的一点说明：
#
# 这份代码其实是我给自己做的一份手敲教程。
# 我先让 GPT 生成了实验代码，然后让它按照我的理解方式，
# 把整个项目拆成一个个步骤，解释每一步在做什么、为什么这么做。
#
# 虽然感觉现在已经很少有人会从头到尾手敲一遍代码了，
# 但我觉得看懂代码和自己写出来还是有一定区别的。
# 所以最后我选择让 GPT 教我，自己跟着一步一步手敲，
# 遇到不理解的地方就继续问，直到理解整个项目的实现过程。
#
# 这也是为什么这份代码的注释会比较多，有些地方甚至显得很基础，
# 因为这些注释本身就是我在学习过程中给自己准备的教程。

"""实验 4 · 对比「纯向量检索 (A)」与「实验 3 知识辅助重排 (B)」在文档问答中的效果。
python main.py                              回放固定 20 题的召回分数，重算 A/B 排序与指标
python main.py --live                       连接本地服务，为 20 题重新检索并生成回答
python main.py --ask "What happened after famotidine withdrawal?"   现场单题提问
python -m streamlit run main.py -- --ui     启动双栏对比界面，可查看已有题或输入新问题
说明：现场模式依赖本地 BGE-M3 嵌入服务与 Qwen 服务（可先运行实验 4 目录下的「启动问答.ps1」）。
"""

# ==================== 第 1 步：读取参数、文献段落与 20 道评测题 ====================
# 目标：将实验 3 的 10 篇摘要展开成 "文献号:段落号 -> 段落正文" 的平铺字典，方便按编号检索和引用。
# 核对：运行后应看到「文档 10 段落 49 问题 20」。
import argparse
import csv
import json
import os
import re
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--handoff", type=Path, help="实验 3 核验过证据的交接三元组 JSON")
parser.add_argument("--live", action="store_true")
parser.add_argument("--ask", help="输入新问题，执行现场检索和生成")
parser.add_argument("--ui", action="store_true", help="由 streamlit run main.py -- --ui 启动")
args = parser.parse_args()

project = args.project.resolve()
lab3 = project.parent / "03 医学文档实体与关系抽取"
archive = project / "运行结果"
output = project / "手敲教程" / "运行结果" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
bonus = 0.12  # B 组知识辅助重排时的固定加分幅度


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


docs = read(lab3 / "数据" / "abstracts.json")
# 将嵌套结构展平为 {"8701013:P03": "段落内容", ...}，作为后续检索、加分和引用的统一键
body = {doc_id + ":" + pid: text for doc_id, doc in docs.items() for pid, text in doc["paragraphs"].items()}
questions = read(project / "数据" / "questions.json")
print("文档", len(docs), "段落", len(body), "问题", len(questions))


# ==================== 第 2 步：读取实验 3 交接三元组，建立「实体 -> 证据段落」索引 ====================
# 目标：校验证据引文与核验署名有效后，记录每个药物/疾病实体分别对应哪些证据段落。
# 核对：famotidine 应能查到证据段落 ['8701013:P03']。
entity_index = defaultdict(set)
handoff = args.handoff or lab3 / "运行结果" / "交接三元组.json"
for row in read(handoff):
    key = row["doc_id"] + ":" + row["para_id"]
    if not row["evidence"].strip() or row["evidence"] not in body[key] or not row["verification"].strip():
        raise ValueError(f"请检查交接证据和来源 {key}")
    for word in (row["head"], row["tail"]):
        entity_index[word].add(key)
print("famotidine 的证据段落", sorted(entity_index.get("famotidine", set())))


# ==================== 第 3 步：基于同一批 Top-10 候选做 A/B 排序对比 ====================
# 目标：
#   A 组：直接按向量余弦相似度从高到低排序；
#   B 组：先找出问题中提到的实体；若候选段落恰好是该实体在实验 3 里的证据段落，就在余弦基础上 +0.12 再重排。
#   两组最终都只把排名前 3 的段落送给大模型作答。
# 核对：默认运行会打印 Q16，可看到 8701013:P03 在 A 组排第 4，B 组加分后升到第 2 进入前三。
def rank(question, hits):
    """对 10 条 (段落ID, 余弦分数) 候选分别计算 A、B 两套排序结果。"""
    if len(hits) != 10 or len({key for key, score in hits}) != 10:
        raise ValueError("每道题应有 10 个不同的候选段落")
    # (?<!\w) 和 (?!\w) 要求实体两侧不能紧挨字母/数字/下划线（整词匹配）：
    # 既能让 "TAC" 匹配到 "(TAC)"，又避免在 "contact" 里误匹配出 "tac"
    terms = [term for term in entity_index
             if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", question, re.IGNORECASE)]
    candidates = []
    for key, cosine in hits:
        if key not in body:
            raise ValueError(f"未找到候选原文 {key}")
        # 只有当前候选段落确实属于“问题中实体对应的证据段”时，才触发 +0.12 加分
        matched = sorted(term for term in terms if key in entity_index[term])
        adjusted = cosine + bonus if matched else cosine
        candidates.append(dict(id=key, cosine=cosine, matched=matched, adjusted=adjusted))
    a = sorted(candidates, key=lambda row: (-row["cosine"], row["id"]))
    # Python 的 sorted 是稳定排序：以 A 的顺序为基础重排 B，加分后若同分则保持 A 原有先后顺序
    b = sorted(a, key=lambda row: -row["adjusted"])
    return {"A": a, "B": b}


def top_three(rows):
    return [row["id"] for row in rows[:3]]


def replay(q):
    """离线回放单题：用已保存的 10 条余弦分数重算排序；只要前三段及顺序不变，直接复用已保存的回答。"""
    old = read(archive / "逐题输出" / (q["id"] + ".json"))
    if old["question"] != q["question"]:
        raise ValueError("题目和保存的候选记录不一致")
    rankings = rank(q["question"], [(r["id"], r["cosine"]) for r in old["A"]])
    result = {"question": q["question"], **rankings}
    for arm in ("A", "B"):
        if top_three(rankings[arm]) != top_three(old[arm]):
            raise ValueError(f"{q['id']} {arm} 上下文改变，请用 --live 重新生成")
        result["answer_" + arm] = old["answer_" + arm]
    return result


if not (args.live or args.ask or args.ui):
    example = next(q for q in questions if q["id"] == "Q16")
    saved_hits = read(archive / "逐题输出" / "Q16.json")["A"]
    ordered = rank(example["question"], [(r["id"], r["cosine"]) for r in saved_hits])
    for arm, rows in ordered.items():
        for position, row in enumerate(rows, 1):
            if row["id"] == "8701013:P03":
                print(arm, row["id"], "排第", position, "余弦", round(row["cosine"], 3), "命中", row["matched"])


# ==================== 第 4 步：现场向量检索（BGE-M3 嵌入 + Milvus Lite 索引） ====================
# 目标：遇到新问题或使用 --live 时，把所有段落和问题转成 1024 维向量，从 Milvus Lite 检索 Top-10 候选。
# 核对：这里仅定义索引类与向量化接口，实际调用由 --live / --ask / --ui 触发。
def post(url, data):
    """向本地 HTTP 服务发送 JSON POST 请求，绕过系统代理以避免 127.0.0.1 连接失败。"""
    req = Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=360) as response:
        return json.load(response)


def embed(text):
    """调用本地 BGE-M3 服务，将一段文本编码为 1024 维向量。"""
    url = os.getenv("DM_EMBED", "http://127.0.0.1:18068").rstrip("/")
    reply = post(url + "/v1/embeddings", {"input": text, "model": "bge-m3"})
    vector = reply["data"][0]["embedding"]
    if len(vector) != 1024:
        raise ValueError("请连接 1024 维 BGE-M3 嵌入服务")
    return vector


class ParagraphIndex:
    """在临时目录中构建 Milvus Lite 向量库，保存 49 个段落向量并提供 Top-10 余弦检索。"""

    def __init__(self):
        from pymilvus import MilvusClient

        # Milvus 主键使用整数下标 i，查询返回后再通过 self.keys[i] 映射回 "文献号:段落号"
        self.keys = list(body)
        self.directory = tempfile.TemporaryDirectory(prefix="dm4-index-")
        self.database = str(Path(self.directory.name) / "evidence.db")
        self.client = MilvusClient(self.database)
        try:
            self.client.create_collection(collection_name="paragraphs", dimension=1024, metric_type="COSINE")
            vectors = [{"id": i, "vector": embed(body[key])} for i, key in enumerate(self.keys)]
            self.client.insert(collection_name="paragraphs", data=vectors)
            self.client.flush("paragraphs")
            self.client.load_collection("paragraphs")
        except BaseException:
            self.close()
            raise

    def search(self, question):
        # data 每次只传 1 个问题向量，因此取返回结果的第 [0] 组；COSINE 度量下 hit["distance"] 即余弦相似度
        hits = self.client.search(collection_name="paragraphs", data=[embed(question)], limit=10)[0]
        return [(self.keys[int(hit["id"])], float(hit["distance"])) for hit in hits]

    def close(self):
        from milvus_lite.server_manager import server_manager_instance

        self.client.close()
        # Windows 下仅 close() 可能仍占用 .db 文件锁，需显式 release_server 后再删除临时目录
        server_manager_instance.release_server(self.database)
        self.directory.cleanup()


# ==================== 第 5 步：将 Top-3 段落发给本地大模型，生成带引用的回答 ====================
# 目标：分别把 A 组和 B 组排出的前 3 段交给 Qwen 回答；若资料不足以回答，提示模型明确输出 INSUFFICIENT。
# 核对：检查返回结果中的 citations，所有引用段落 ID 必须属于本次提供的 3 段。
def answer(question, supplied):
    """只基于 supplied 给出的 3 个段落回答问题，返回 {answer, citations}。"""
    excerpts = "\n".join(f"[{key}] {body[key]}" for key in supplied)
    prompt = ("Answer the research reading question briefly using only the three excerpts. "
              "If any requested fact is missing, answer exactly INSUFFICIENT. "
              "Cite only the paragraph IDs supporting your answer. Return JSON: answer (a short string), "
              "citations (list of IDs).\nQUESTION: " + question + "\nEXCERPTS:\n" + excerpts)
    formatted = "<|im_start|>user\n" + prompt + "\n/no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    # 用 JSON Schema 的 enum 把可引用 ID 严格限制在本次输入的 supplied（3 段）内，防止编造出处
    schema = {"type": "object", "required": ["answer", "citations"], "additionalProperties": False,
              "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "maxItems": 3,
                             "items": {"type": "string", "enum": supplied}}}}
    url = os.getenv("DM_LLM", "http://127.0.0.1:18067").rstrip("/")
    reply = post(url + "/completion", dict(prompt=formatted, json_schema=schema, temperature=0, seed=42,
                                           n_predict=400, stop=["<|im_end|>"]))
    if reply.get("stopped_limit") or reply.get("stop_type") == "limit":
        raise ValueError("回答达到长度上限")
    result = json.loads(reply["content"])
    if not set(result["citations"]) <= set(supplied):
        raise ValueError("模型引用了本次上下文以外的段落")
    return result


def compare(question, index):
    """对同一问题执行检索、A/B 重排，并分别生成两组回答。"""
    rankings = rank(question, index.search(question))
    a, b = top_three(rankings["A"]), top_three(rankings["B"])
    first = answer(question, a)
    # 如果 A 和 B 选出的前三段及其顺序完全一致，直接复用同一份回答，避免重复调用模型
    second = first if a == b else answer(question, b)
    return {"question": question, **rankings, "answer_A": first, "answer_B": second}


# ==================== 第 6 步：分别统计「证据是否进前三」与「最终是否答对」 ====================
# 目标：逐题保存输出与「逐题评测.csv」，同时统计检索证据组命中率、人工复核答对数、以及不可回答题的拒答率。
# 核对：回放现有 20 题时，A/B 证据组命中分别为 17/20 和 18/20，正确拒答与最终答对数也会在终端汇总。
def evaluate(index):
    reviews = {} if index else read(archive / "回答复核.json")
    rows = []
    for q in questions:
        result = compare(q["question"], index) if index else replay(q)
        save(output / "逐题输出" / (q["id"] + ".json"), result)
        for arm in ("A", "B"):
            top = top_three(result[arm])
            groups = q["evidence_groups"]
            # 每题可能有 1 个或多个必需的证据组；只要 Top-3 覆盖了某组内的任一等价段落，该组就算命中
            hits = sum(bool(set(top).intersection(group)) for group in groups)
            reply = result["answer_" + arm]
            if not set(reply["citations"]) <= set(top):
                raise ValueError("引用段落未进入该组上下文")
            rows.append(dict(id=q["id"], arm=arm, type=q["type"], question=q["question"], top3=" | ".join(top),
                             answer=reply["answer"], citations=" | ".join(reply["citations"]), reference=q["answer"],
                             hits=hits, groups=len(groups), correct=reviews.get(q["id"], {}).get(arm),
                             refused=reply["answer"].strip().upper().rstrip(".") == "INSUFFICIENT"))
            if q["id"] == "Q16":
                print("Q16", arm, "前三段", top, "证据命中", hits, "/", len(groups))
    with (output / "逐题评测.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for arm in ("A", "B"):
        one = [r for r in rows if r["arm"] == arm]
        # correct 为 True/False 表示已人工复核；现场模式新生成的回答暂无复核记录，为 None
        known = [r for r in one if r["correct"] is not None]
        reject = [r for r in one if r["type"] == "unanswerable"]
        stats = dict(group_hits=sum(r["hits"] for r in one), groups=sum(r["groups"] for r in one),
                     correct=sum(r["correct"] for r in known), reviewed=len(known), questions=len(one),
                     correct_refusals=sum(r["refused"] for r in reject), refusal_questions=len(reject))
        summary[arm] = stats
        print(arm, "证据组命中", stats["group_hits"], "/", stats["groups"], "正确拒答",
              stats["correct_refusals"], "/", len(reject), "正确/已复核", stats["correct"], "/", len(known))
    save(output / "metrics.json", {"source": "live" if index else "archived", "bonus": bonus, "arms": summary})


# ==================== 第 7 步：Streamlit 双栏对比界面 & 命令行入口 ====================
# 目标：在网页中左右并排展示 A/B 两组答案、引用出处、10 条候选的余弦分与加分详情，并支持原始文献外链。
# 核对：运行 `python -m streamlit run main.py -- --ui`，先选 Q16 观察两栏排序和回答差异。
def show_ui():
    import streamlit as st

    st.set_page_config(page_title="医学摘要问答", layout="wide")
    st.title("医学摘要问答")
    mode = st.radio("问题来源", ["已保存的题目", "输入新问题"], horizontal=True)
    if mode == "已保存的题目":
        q = st.selectbox("选择题目", questions, format_func=lambda item: item["id"] + " · " + item["question"])
        result = replay(q)
    else:
        with st.form("ask"):
            question = st.text_input("关于这批摘要，你想问什么？")
            submitted = st.form_submit_button("检索并回答")
        if not submitted or not question.strip():
            return
        with st.spinner("正在检索和生成回答"):
            # Streamlit 每次交互都会重跑脚本；用 cache_resource 缓存向量索引，避免重复请求 BGE-M3 重建库
            @st.cache_resource
            def get_index(project_path):
                import atexit
                index = ParagraphIndex()
                atexit.register(index.close)
                return index
            result = compare(question, get_index(str(project)))

    for arm, col in zip(("A", "B"), st.columns(2)):
        with col:
            st.subheader({"A": "A · 向量排序", "B": "B · 知识辅助排序"}[arm])
            reply = result["answer_" + arm]
            st.write(reply["answer"])
            st.caption("引用段落　" + (" · ".join(reply["citations"]) or "无"))
            for pos, row in enumerate(result[arm], 1):
                key = row["id"]
                with st.expander(f"{pos}. {key}"):
                    st.write(body[key])
                    st.caption(f"余弦 {row['cosine']:.3f}　加分 {row['adjusted'] - row['cosine'] if arm == 'B' else 0:.2f}　实体 {', '.join(row['matched']) or '无'}")
                    st.link_button("查看来源", docs[key.split(":")[0]]["url"], key=f"{arm}-{key}")


if args.ui:
    show_ui()
elif args.live or args.ask:
    print("现场模式，连接本地嵌入服务和语言模型")
    index = ParagraphIndex()
    try:
        if args.ask:
            result = compare(args.ask, index)
            save(output / "现场问答.json", result)
            for arm in ("A", "B"):
                print(arm, top_three(result[arm]), result["answer_" + arm])
        else:
            evaluate(index)
    finally:
        index.close()
    print("本轮目录", output)
else:
    print("读取已保存的召回分数和回答，本次重算排序与证据命中")
    evaluate(None)
    print("本轮目录", output)
