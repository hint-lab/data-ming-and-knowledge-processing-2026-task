"""Snapshot counts and the verified global Runtime summary."""

from html import escape
import sqlite3
from pathlib import Path

import streamlit as st

from database.explore_repository import open_snapshot, read_dashboard
from ui.explore_evidence_page import load_archive, render_runtime_summary


METRICS = (
    ("repositories", "收录项目"),
    ("technologies", "技术记录"),
    ("repo_dependencies", "依赖声明"),
    ("repo_technologies", "仓库技术关联"),
)


def _distribution(results, key, title, description, label, denominator):
    st.subheader(title)
    rows, error = results[key]
    totals, _ = results[denominator]
    total = str(totals[0][0]) if totals is not None else "不可用"
    st.caption(f"{description} · 分母 {total}")
    if error:
        st.warning(error)
    elif not rows:
        st.info("当前快照没有分布记录（0 个分组）。")
    else:
        maximum = max(count for _, count in rows) or 1
        bars = "".join(
            f'<li><span>{escape(str(name))}</span><span class="op-bar-track" aria-hidden="true">'
            f'<span style="width:{100 * count / maximum:.2f}%"></span></span><strong>{count:,}</strong></li>'
            for name, count in rows
        )
        st.html(f'<ul class="op-bars" aria-label="{escape(label)}">{bars}</ul>')
        with st.expander("查看分布数据"):
            st.dataframe([{label: name, "计数": count} for name, count in rows], hide_index=True)


def render_dashboard(database):
    st.header("数据看板")
    st.caption("全量只读快照 · 指标卡下方标明来源表 · 浏览筛选不改变看板口径")
    try:
        with open_snapshot(database) as db:
            results = read_dashboard(db)
    except FileNotFoundError:
        st.warning("缺少 SQLite 快照文件。")
    except (OSError, sqlite3.Error):
        st.warning("SQLite 快照读取失败。" if Path(database).is_file() else "缺少 SQLite 快照文件。")
    else:
        for column, (key, label) in zip(st.columns(4), METRICS):
            rows, error = results[key]
            column.metric(label, "不可用" if error else f"{rows[0][0]:,}")
            column.caption(f"{key} · {error or '全表行数'}")
        rows, error = results["technology_relations"]
        st.caption(f"V4 技术关系 · technology_relations 全表行数 {error or rows[0][0]}。"
                   "仓库技术关联记录的是仓库与技术标签的对应关系，两项各自计数。")
        domains, scopes = st.columns([7, 5], gap="medium")
        with domains, st.container(border=True):
            _distribution(results, "domains", "显式技术领域分布",
                          "来源 repositories → repo_technologies → technologies，标签名等于类别且非空。"
                          "每领域按不同仓库计数，仓库可有多个领域。分母为快照全部仓库数",
                          "领域", "repositories")
        with scopes, st.container(border=True):
            _distribution(results, "scopes", "依赖声明范围分布",
                          "来源 repo_dependencies，按原声明逐行计数。分母为全快照声明行数",
                          "声明范围", "repo_dependencies")
    st.subheader("全局 Runtime 共现摘要")
    st.caption("规则计数来自已校验的文件归档。项目筛选不改变归档范围及事务分母。")
    archive = load_archive(database, "Runtime 共现")
    if archive is not None:
        render_runtime_summary(archive)
