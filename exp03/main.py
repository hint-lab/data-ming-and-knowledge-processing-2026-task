1.Schema:模型输出时必须遵守的固定填写模板,规定有哪些字段实体和关系能填哪些值,实验3实体类型只能是疾病、药物、基因,关系限治疗、抑制、诱发、突变。

RELATIONS = frozenset({"治疗", "抑制", "诱发", "突变"}
ENTITY_TYPES = frozenset({"疾病", "药物", "基因"})


2.根据黄金集和预测集计算TP, precision,recall和F1
def counts(predicted, gold):
    tp = len(predicted & gold)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": len(predicted - gold),
        "fn": len(gold - predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    
3.Prompt B额外要求逐条引用证据原句、无证据则放弃输出,这是和Prompt A有所区分的关键
def evidence_issue(row, paragraphs):
    quote = row.get("evidence")
    text = paragraphs.get(location(row))
    if not is_text(quote):
        return "缺少证据"
    if text is None:
        return "原文位置无效"
    if quote not in text:
        return "证据没有逐字出现在指定段落"
    if any(not is_text(row.get(role)) or row[role] not in quote for role in ("head", "tail")):
        return "证据没有同时包含头尾实体"
    return None




