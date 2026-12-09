"""Repository dependency graph and per-edge declaration evidence."""

from collections import defaultdict
from html import escape

import plotly.graph_objects as go
import streamlit as st
from packaging.utils import canonicalize_name

from algorithms.dependency_engine import Applicability, DeclarationStatus, Scenario
from algorithms.dependency_graph import DependencyGraph


GRAPH_LIMIT = 8
STATUSES = {
    Applicability.APPLICABLE: "适用",
    Applicability.NOT_APPLICABLE: "不适用",
    Applicability.UNCONFIRMED: "待确认",
}


def _decision(edge, platform):
    if edge["status"] != DeclarationStatus.RESOLVED:
        return "待确认 · 声明原文或包身份未确认"
    status = edge["applicability_status"]
    if status == Applicability.APPLICABLE and platform is None:
        return "待确认 · 目标平台未指定"
    return f"{STATUSES[status]} · {edge['evaluation_reason']}"


def _plot(repository_id, targets, labels):
    count = len(targets)
    center = (count - 1) / 2
    figure = go.Figure(go.Scatter(
        x=[0, *([1] * count)], y=[center, *reversed(range(count))],
        mode="markers+text", marker={"size": 11, "color": ["#137b75", *(["#5474ad"] * count)]},
        text=[f"仓库 #{repository_id}", *(escape(labels[key][:28]) for key in targets)],
        textposition=["middle left", *(["middle right"] * count)],
        customdata=[f"repository:{repository_id}", *(escape(labels[key]) for key in targets)],
        hovertemplate="%{customdata}<extra></extra>",
    ))
    for y in range(count):
        figure.add_annotation(x=0.98, y=y, ax=0.02, ay=center, axref="x", ayref="y",
                              showarrow=True, arrowhead=2, arrowcolor="#8997ab")
    figure.update_layout(
        xaxis={"visible": False, "range": [-0.38, 2.05], "fixedrange": True},
        yaxis={"visible": False, "range": [-0.65, count - 0.35], "fixedrange": True},
        margin={"l": 10, "r": 10, "t": 8, "b": 8}, height=max(160, 38 * count + 24),
        showlegend=False,
    )
    st.plotly_chart(figure, config={"displayModeBar": False})


def render_graph(repository_id, name, declarations, render_declaration):
    st.subheader("直接依赖图")
    st.caption("来源 repo_dependencies · 每条图边指向此仓库声明的包。当前覆盖仓库到包的记录，"
               "包间依赖和传递路径暂无独立证据。")
    if declarations is None:
        st.error("直接依赖证据读取失败。仓库基本信息仍可查看。")
        return
    if not declarations:
        st.info("本快照没有该仓库的直接依赖声明记录。")
        return

    platform = st.selectbox("目标平台", [None, "Windows", "Linux", "macOS"],
                            format_func=lambda value: value or "未指定")
    st.caption(f"静态适用性 · Production（生产） · 平台 {platform or '未指定'} · "
               "Python、架构、解释器未指定 · 未启用可选组 · 安装状态未经验证")
    graph = DependencyGraph([{"repository_id": repository_id, "full_name": name}], declarations,
                            Scenario.PRODUCTION, target_platform=platform)
    packages = defaultdict(list)
    without_identity = []
    for edge in graph.direct_dependencies(repository_id):
        if edge["normalized_package_name"]:
            packages[edge["target"]].append(edge)
        else:
            without_identity.append(edge)
    st.caption(f"{len(declarations)} 条原声明 · {len(packages)} 条归并图边 · {len(packages)} 个包节点")
    if without_identity:
        with st.expander(f"{len(without_identity)} 条声明缺少规范化身份"):
            for edge in without_identity:
                st.text(f"记录包名 {edge['stored_package_name']} · 生态 {edge['ecosystem'] or '未记录'}")
                render_declaration(graph.declaration(edge["dependency_id"]), _decision(edge, platform),
                                   edge["optional_group"])
    if not packages:
        return

    query = canonicalize_name(st.text_input("筛选包名").strip())
    scopes = sorted({row.dependency_scope for row in declarations if row.dependency_scope})
    scope = st.selectbox("筛选声明范围", [None, *scopes], format_func=lambda option: option or "全部范围")
    labels = {key: f"{rows[0]['normalized_package_name']} · {rows[0]['ecosystem']}"
              for key, rows in packages.items()}
    matches = sorted(
        (key for key, rows in packages.items() if query in rows[0]["normalized_package_name"]
         and (scope is None or any(row["dependency_scope"] == scope for row in rows))),
        key=labels.__getitem__,
    )
    if not matches:
        st.info("没有符合当前条件的图边。请调整包名或声明范围。")
        return
    visible = matches[:GRAPH_LIMIT]
    st.caption(f"图中显示筛选结果的前 {len(visible)} / {len(matches)} 条边。"
               "下方表格和选择器覆盖全部匹配边，边详情包含该包的所有原声明。")
    _plot(repository_id, visible, labels)
    st.dataframe([{
        "声明包": labels[key],
        "声明范围": "、".join(sorted({row["dependency_scope"] or "未记录" for row in packages[key]})),
        "原声明数": len(packages[key]),
        "声明 ID": "、".join(str(row["dependency_id"]) for row in packages[key]),
    } for key in matches], hide_index=True)
    target = st.selectbox("查看边的原声明", matches, format_func=labels.__getitem__)
    for edge in packages[target]:
        render_declaration(graph.declaration(edge["dependency_id"]), _decision(edge, platform),
                           edge["optional_group"])
