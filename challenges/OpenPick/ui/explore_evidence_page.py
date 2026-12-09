"""Explore controls for browsing archived clusters and Runtime rules."""

import sqlite3
from pathlib import Path

import streamlit as st
from packaging.utils import canonicalize_name

from database.explore_repository import source_label
from services import explore_evidence as evidence
from services.technology_plan import PlanSources


RULE_PAGE_SIZE = 12
ARCHIVE_ERRORS = (OSError, sqlite3.Error, ValueError, KeyError, TypeError)


def _save(key):
    st.session_state[key] = st.session_state[f"_{key}"]


def select(label, key, options, *, radio=False, **kwargs):
    value = st.session_state.get(key)
    st.session_state[f"_{key}"] = value if value in options else options[0]
    widget = st.radio if radio else st.selectbox
    return widget(label, options, key=f"_{key}", on_change=_save, args=(key,), **kwargs)


def _profiles(archive, open_project):
    st.header("技术画像")
    st.caption("K-means · Text Only 欧氏 K=4 · 按项目文本相似性分组")
    st.caption("技术领域来自项目的显式标签。同簇仅表示文本相似性，依赖和适用性需查阅各自证据。")
    st.caption(f"模型 {archive['version']} · 特征 {archive['feature']} · 数据快照 {archive['dataset']}")
    with st.expander("画像来源"):
        for path in archive["sources"]:
            st.text(source_label(path))
    profiles = archive["profiles"]
    cluster = select("项目画像", "explore_cluster", sorted(profiles),
                     format_func=lambda value: _profile_label(profiles[value]))
    profile = profiles[cluster]
    if profile["error"]:
        st.warning(profile["error"])
        return
    st.subheader(profile["name"])
    st.write(profile["description"])
    projects = {pid: (name, domains) for pid, name, domains in profile["members"]}
    pid = select("画像成员", f"explore_cluster_{cluster}_member", list(projects),
                 format_func=lambda pid: f"{projects[pid][0]} · #{pid}")
    st.caption("显式技术领域 · " + ("、".join(projects[pid][1]) or "未记录"))
    st.button("查看画像成员详情", on_click=open_project, args=(pid,))


def _profile_label(profile):
    count = "暂不可用" if profile["error"] else f"{len(profile['members'])} 个项目"
    return f"{profile['name']} · {count}"


def _save_query():
    _save("explore_rule_query")
    st.session_state["explore_rule_page"] = 1


def _rule_page(number):
    st.session_state["explore_rule_page"] = number


def _rule_label(rule):
    return f"{' + '.join(rule['antecedents'])} → {' + '.join(rule['consequents'])}"


def render_runtime_summary(archive):
    st.caption("当前样本中的共现观察 · 包身份未验证。支持仓库共同声明相关包，包之间的直接依赖需查阅独立证据。静态兼容诊断和实际安装各有独立验证条件。")
    st.caption(f"{archive['filter']} 包名按 PyPI 规范转小写并合并连续的点、下划线和连字符。"
               f"包至少出现在 {archive['minimum_occurrences']} 个仓库。")
    count = archive["transaction_count"]
    st.write(f"**{archive['rule_count']} 条归档规则 · {count} 个有效事务**")
    st.caption(f"数据快照 {archive['dataset']} · 事务数据版本 {archive['dataset_version']}")
    with st.expander("共现来源与事务筛选"):
        st.write("只纳入主语言为 Python、生态为 PyPI、范围为 Runtime 的声明。无扫描报告时允许 legacy；"
                 "扫描原因为 FETCH_FAILED、PARSE_FAILED 或 NESTED_MANIFEST 且仓库没有非 legacy 声明时允许回退。")
        st.text(f"{source_label(archive['source'])}\n{source_label(archive['snapshot_source'])}")
    if params := archive["parameters"]:
        st.caption(f"最低 Support {params['min_support']} · 最低 Confidence {params['min_confidence']} · "
                   f"最低 Lift {params['min_lift']} · 最大项集长度 {params['max_len']}")


def _rules(archive, database, open_project):
    st.header("样本共现")
    render_runtime_summary(archive)
    count = archive["transaction_count"]
    st.session_state["_explore_rule_query"] = st.session_state.get("explore_rule_query", "")
    query = st.text_input("查找规则（规范化包名）", key="_explore_rule_query", on_change=_save_query).strip()
    package = canonicalize_name(query)
    matches = [row for row in archive["rules"] if not package or package in row["antecedents"] + row["consequents"]]
    if not matches:
        st.info("未找到匹配的归档规则。" if query else "本归档没有规则记录。")
        return
    last = (len(matches) + RULE_PAGE_SIZE - 1) // RULE_PAGE_SIZE
    page = min(st.session_state.get("explore_rule_page", 1), last)
    st.caption(f"匹配 {len(matches)} 条 · 第 {page} / {last} 页 · 统计分母仍为 {count} 个有效事务")
    if last > 1:
        prev, next_ = st.columns(2)
        prev.button("上一页规则", disabled=page == 1, on_click=_rule_page, args=(page - 1,))
        next_.button("下一页规则", disabled=page == last, on_click=_rule_page, args=(page + 1,))
    visible = {row["rule_key"]: row for row in matches[(page - 1)*RULE_PAGE_SIZE:page*RULE_PAGE_SIZE]}
    key = select("共现规则", "explore_rule", list(visible), format_func=lambda key: _rule_label(visible[key]))
    _rule_detail(database, visible[key], open_project)


def _rule_detail(database, rule, open_project):
    st.subheader("规则详情")
    st.text(f"前件  {' + '.join(rule['antecedents'])}\n后件  {' + '.join(rule['consequents'])}")
    st.write(f"Support {rule['support']} · Confidence {rule['confidence']} · Lift {rule['lift']}")
    st.caption(f"共同出现 {rule['support_count']} / {rule['transaction_count']} 个有效事务")
    st.text(f"规则标识 {rule['rule_key']}")
    projects = {row["repository_id"]: row for row in rule.get("projects", [])}
    if len(projects) != rule["support_count"]:
        st.warning("支持仓库证据缺失或不完整。")
    if not projects:
        return
    pid = select("支持仓库", "explore_rule_support", list(projects),
                 format_func=lambda pid: f"{projects[pid]['repository_full_name']} · #{pid}")
    items = set(rule["antecedents"] + rule["consequents"])
    try:
        verified, declarations, incomplete = evidence.verified_support(database, projects[pid], items)
    except ARCHIVE_ERRORS:
        st.warning("支持仓库或声明证据无法回查。")
        return
    if incomplete:
        st.warning("所选支持仓库的原声明证据缺失或未通过回查。")
    if verified:
        st.button("查看支持仓库详情", on_click=open_project, args=(pid,))
    if declarations:
        st.dataframe([{
            "声明主键": entry["dependency_id"], "规范化包名": entry["canonical_name"],
            "来源文件": entry["source_file"] or "未记录", "原声明": raw or "未记录",
        } for entry, raw in declarations], hide_index=True)


def load_archive(database, section):
    sources = PlanSources(database=Path(database))
    profiles = section == "技术画像"
    try:
        return evidence.read_profiles(sources) if profiles else evidence.read_runtime(sources)
    except FileNotFoundError as error:
        st.warning(f"{section}归档不可用，缺少文件 {source_label(error.filename)}。")
        return
    except ValueError as error:
        st.warning(f"{section}归档不可用。{error}")
        return
    except ARCHIVE_ERRORS:
        st.warning(f"{section}归档不可用，无法读取所需归档或快照字段。")
        return


def render_evidence(database, section, open_project):
    archive = load_archive(database, section)
    if archive is None:
        return
    if section == "技术画像":
        _profiles(archive, open_project)
    else:
        _rules(archive, database, open_project)
