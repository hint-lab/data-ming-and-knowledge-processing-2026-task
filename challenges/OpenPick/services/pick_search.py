"""Provide a limited Chinese search fallback for Pick's description index."""

from dataclasses import replace

from services import recommendation


# Specific phrases only. Generic words such as “平台” and “查询” give too
# little information to pick a technical area.
SEARCH_HINTS = (
    (("快递驿站", "快递网点", "包裹自提点", "站点查询", "网点查询", "地理空间"), "geospatial"),
    (("数据分析", "数据探索"), "data analysis"),
    (("数据可视化", "交互式图表"), "data visualization"),
    (("网页应用", "网站框架", "网站后端", "网页后端"), "web framework"),
    (("机器学习", "模型训练"), "machine learning"),
    (("时间序列", "时序预测"), "time series forecasting"),
)


def recommend_for_pick(request: recommendation.RecommendationRequest):
    result = recommendation.recommend(request)
    if result.status != "no_candidates" or request.search_description.strip():
        return result, ()

    text = " ".join((request.original, request.goal, *request.required_features))
    hints = []
    for phrases, search in SEARCH_HINTS:
        match = next((phrase for phrase in phrases if phrase in text), None)
        if match:
            hints.append((match, search))
    if not hints:
        return result, ()

    fallback = replace(request, search_description=" ".join(search for _, search in hints))
    return recommendation.recommend(fallback), tuple(hints)
