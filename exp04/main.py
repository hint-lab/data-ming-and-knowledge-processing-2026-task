from copy import deepcopy


def para_key(item):
    """段落的稳定编号。"""
    return item["doc_id"], item["para_id"]


def dual_track_retrieve(question, candidates, verified,
                        boost=0.25, context_k=3):
    """
    candidates：A、B 两路共同使用的 Top-10 候选。
    verified：实验 3 已核验的三元组及原文段落映射。
    """

    # A 路：只按向量相似度排序
    baseline = deepcopy(candidates)
    baseline.sort(key=lambda x: x["similarity"], reverse=True)

    for rank, para in enumerate(baseline, start=1):
        para["baseline_rank"] = rank
        para["rank"] = rank
        para["score"] = para["similarity"]
        para["hits"] = []

    # 从问题中识别已核验三元组涉及的实体
    entity_names = {
        name
        for triple in verified
        for name in (triple["head"], triple["tail"])
    }
    matched_entities = sorted(
        name for name in entity_names
        if name and name in question
    )

    # 没有实体命中时，B 路回退为 A 路排序
    if not matched_entities:
        return {
            "matched_entities": [],
            "fallback": True,
            "baseline": baseline[:context_k],
            "enhanced": deepcopy(baseline[:context_k])
        }

    # B 路：只在共同候选中给命中已核验知识的段落加分
    enhanced = deepcopy(baseline)

    for para in enhanced:
        hits = [
            triple for triple in verified
            if triple.get("verification") == "已核验"
            and para_key(triple) == para_key(para)
            and (
                triple["head"] in matched_entities
                or triple["tail"] in matched_entities
            )
        ]

        para["hits"] = hits

        # 同一段落命中多条知识也只加一次，避免无限叠加
        para["score"] = (
            para["similarity"] + boost
            if hits else para["similarity"]
        )

    # 综合分优先；同分时保持原来的相似度顺序
    enhanced.sort(
        key=lambda x: (
            x["score"],
            x["similarity"],
            -x["baseline_rank"]
        ),
        reverse=True
    )

    for rank, para in enumerate(enhanced, start=1):
        para["rank"] = rank

    return {
        "matched_entities": matched_entities,
        "fallback": False,
        "baseline": baseline[:context_k],
        "enhanced": enhanced[:context_k],
        "reranked_candidates": enhanced
    }


Recall@3: 两路共享同一个Top-10,A只看相似度,B只增加知识命中分
def evidence_recall_at_3(question, top3):
    """计算一道可回答题的证据 Recall@3。"""
    required = {
        (p["doc_id"], p["para_id"])
        for p in question["relevant"]
    }

    if not required:
        return None  

    retrieved = {
        (p["doc_id"], p["para_id"])
        for p in top3
    }

    return len(required & retrieved) / len(required)


。









