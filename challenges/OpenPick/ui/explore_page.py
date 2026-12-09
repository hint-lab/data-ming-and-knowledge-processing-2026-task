"""Browse the repository snapshot without a Pick or model session."""

import sqlite3
from collections import defaultdict
from pathlib import Path

import streamlit as st

from algorithms.dependency_engine import Applicability, DeclarationStatus, Scenario, analyze_scenario, load_declarations
from algorithms.feature_engineering import BASELINE_VERSION
from database.db_manager import DB_PATH
from database.explore_repository import open_snapshot, read_catalog, read_project, source_label


PAGE_SIZE = 12
SORT_ORDERS = ("Stars", "最近更新时间")
MISSING = "未记录"
FIELD_LABELS = {"domain": "技术领域", "language": "编程语言", "order": "排序"}


def _save_filter(field):
    st.session_state[f"explore_{field}"] = st.session_state[f"_explore_{field}"]
    st.session_state["explore_page"] = 1


def _select(field, options, all_label=None):
    key = f"explore_{field}"
    value = st.session_state.get(key, options[0])
    widget_key = f"_{key}"
    st.session_state[widget_key] = value if value in options else options[0]
    return st.selectbox(
        FIELD_LABELS[field], options, key=widget_key,
        format_func=lambda value: value or all_label,
        placeholder=all_label or "选择排序",
        on_change=_save_filter, args=(field,),
    )


def _clear_filters():
    st.session_state.update(explore_domain=None, explore_language=None, explore_query="", explore_page=1)


def _open_project(repository_id):
    st.session_state["explore_repository_id"] = repository_id
    _show_graph(False)


def open_project(repository_id, source=None):
    _open_project(repository_id)
    st.session_state["explore_source"] = source
    st.session_state["openpick_navigation"] = "技术探索 Explore"


def _return_to_source(source):
    _open_project(None)
    st.session_state.pop("explore_source", None)
    st.session_state["openpick_navigation"] = source


def open_dashboard():
    _open_project(None)
    st.session_state["explore_section"] = "数据看板"
    st.session_state["openpick_navigation"] = "技术探索 Explore"


def _show_graph(show):
    st.session_state["explore_show_graph"] = show


def _page(number):
    st.session_state["explore_page"] = number


def _stored_text(value):
    return value.strip() if value and value.strip() else None


def _project_name(project):
    return _stored_text(project["full_name"]) or project["name"]


def _stats(project):
    stars = project["known_stars"]
    updated = project["updated_at"] if project["updated_sort"] is not None else MISSING
    return " · ".join((
        f"语言 {_stored_text(project['language']) or MISSING}",
        f"Stars {stars:,}" if stars is not None else f"Stars {MISSING}",
        f"仓库更新 {updated}",
    ))


def _source(database):
    label = f"GitHub 仓库采集快照 · {source_label(database)}"
    if Path(database).resolve() == DB_PATH:
        label += f" · {BASELINE_VERSION}"
    st.caption(label)


def _browse(database):
    st.session_state["_explore_query"] = st.session_state.get("explore_query", "")
    st.text_input("搜索开源项目", key="_explore_query", placeholder="仓库名称或项目简介",
                  on_change=_save_filter, args=("query",))
    query = st.session_state.get("explore_query", "").strip().casefold()
    options = st.columns(3)
    with options[2]:
        order = _select("order", SORT_ORDERS)
    try:
        with open_snapshot(database) as db:
            projects, domains = read_catalog(db, order)
    except (OSError, sqlite3.Error):
        st.error("项目数据源暂不可用，无法读取项目列表。")
        st.button("重试读取项目列表", key="explore_retry_list")
        return

    times = sorted({project["collected_at"] for project in projects if project["collected_at"]})
    if times:
        period = times[0] if len(times) == 1 else f"{times[0]} 至 {times[-1]}"
        st.caption(f"仓库元数据采集时间 {period} · Stars 和更新时间来自这次 GitHub 采集")
    else:
        st.caption(f"仓库元数据采集时间 {MISSING}")

    domain_values = sorted({tag for tags in domains.values() for tag in tags})
    language_values = sorted({lang for project in projects if (lang := _stored_text(project["language"]))})
    with options[0]:
        domain = _select("domain", [None, *domain_values], "全部领域")
    with options[1]:
        language = _select("language", [None, *language_values], "全部语言")
    matches = [project for project in projects
               if (not query or query in (_project_name(project) + " " + (project["description"] or "")).casefold())
               and (domain is None or domain in domains[project["id"]])
               and (language is None or language == _stored_text(project["language"]))]
    st.markdown(f"**{len(matches)} 个结果** · 快照共 {len(projects)} 个项目")
    if query or domain is not None or language is not None:
        st.button("清除筛选", on_click=_clear_filters)
    if not matches:
        st.info("没有符合当前条件的项目。请调整条件或清除筛选。" if projects else "当前快照没有项目记录。")
        return

    last = (len(matches) + PAGE_SIZE - 1) // PAGE_SIZE
    current = min(st.session_state.get("explore_page", 1), last)
    if last > 1:
        previous, position, following = st.columns([1, 2, 1])
        previous.button("上一页", disabled=current == 1, on_click=_page, args=(current - 1,))
        position.caption(f"第 {current} / {last} 页")
        following.button("下一页", disabled=current == last, on_click=_page, args=(current + 1,))
    for project in matches[(current - 1) * PAGE_SIZE:current * PAGE_SIZE]:
        repo_id = project["id"]
        with st.container(border=True):
            st.subheader(_project_name(project))
            st.caption(_stats(project))
            st.caption(f"领域 {'、'.join(domains[repo_id]) or MISSING}")
            description = _stored_text(project["description"]) or MISSING
            st.text(description if len(description) <= 200 else f"{description[:199]}…")
            st.button("查看项目详情", key=f"explore_open_{repo_id}", help=_project_name(project),
                      on_click=_open_project, args=(repo_id,))


def _applicability(result):
    if result.declaration.status != DeclarationStatus.RESOLVED:
        return "待确认 · 声明原文缺失或包身份无法确认"
    if result.applicability_status == Applicability.NOT_APPLICABLE:
        return "不适用 · 生产场景仅纳入运行依赖"
    if result.applicability_status == Applicability.UNCONFIRMED:
        return "待确认 · 缺少目标环境或现有条件无法判定"
    # The engine can match an unconditional declaration with an empty target.
    # Explore has no installation target, so it does not confirm applicability.
    return "待确认 · 未指定目标环境"


def _dependencies(declarations):
    if not declarations:
        st.info("本快照没有该仓库的直接依赖声明记录。")
        return
    packages = defaultdict(list)
    for result in analyze_scenario(declarations, Scenario.PRODUCTION):
        row = result.declaration
        packages[(row.stored_package_name, row.ecosystem or MISSING)].append(result)
    unresolved = sum(row.status != DeclarationStatus.RESOLVED for row in declarations)
    st.caption(f"{len(declarations)} 条仓库声明 · {len(packages)} 个声明包 · {unresolved} 条声明证据待确认")
    st.caption("证据表 repo_dependencies")
    st.caption("静态适用性 · 场景 Production（生产） · 目标 Python、平台、架构和解释器均未指定 · 未启用可选组")
    st.caption("适用需核对目标环境。不在生产范围的声明显示不适用，证据或环境不足时显示待确认。")
    st.caption("这里展示仓库到声明包的记录。安装状态和仓库间依赖关系均未验证。")
    package = st.selectbox("声明包", sorted(packages), format_func=lambda key: f"{key[0]} · {key[1]}",
                           key=f"explore_package_{declarations[0].repository_id}")
    for result in packages[package]:
        render_declaration(result.declaration, _applicability(result), result.declaration_optional_group)


def render_declaration(row, status, optional_group):
    with st.container(border=True):
        st.markdown(f"**声明 #{row.dependency_id}**")
        st.caption(status)
        st.text(f"依赖范围 {row.dependency_scope} · 来源文件 {_stored_text(row.source_file) or MISSING}")
        st.text(f"版本约束字段 {_stored_text(row.version_constraint) or '未记录约束'}")
        st.text(f"声明类型 {_stored_text(row.source_type) or MISSING}")
        if optional_group:
            st.text(f"声明可选组 {optional_group}")
        st.text(f"Python 条件 {_stored_text(row.python_condition) or MISSING}")
        st.text(f"环境标记 {_stored_text(row.environment_marker) or MISSING}")
        st.caption("原始声明")
        st.code(row.raw_declaration if _stored_text(row.raw_declaration) else MISSING,
                language=None, wrap_lines=True)


def _detail(database, repository_id):
    section = st.session_state.get("explore_section", "项目列表")
    show_graph = st.session_state.get("explore_show_graph", False)
    if show_graph:
        package_key = f"explore_package_{repository_id}"
        if package_key in st.session_state:
            st.session_state[package_key] = st.session_state[package_key]
        st.button("返回项目详情", on_click=_show_graph, args=(False,))
    elif source := st.session_state.get("explore_source"):
        st.button(f"返回 {source}", on_click=_return_to_source, args=(source,))
    else:
        st.button(f"返回{section}", on_click=_open_project, args=(None,))
    try:
        with open_snapshot(database) as db:
            detail = read_project(db, repository_id)
            if detail is None:
                st.warning("该仓库主键无效，或当前快照中没有此项目。")
                return
            try:
                declarations = load_declarations(db, repository_id=repository_id)
            except sqlite3.Error:
                declarations = None
    except (OSError, sqlite3.Error):
        st.error("项目数据源暂不可用，无法读取该项目。")
        st.button("重试读取项目详情", key="explore_retry_detail")
        return

    project, tags = detail
    st.header(_project_name(project))
    st.caption(f"仓库 #{repository_id} · {_stats(project)}")
    url = _stored_text(project["html_url"])
    if url and url.startswith("https://github.com/"):
        st.link_button("在 GitHub 打开", url)
    else:
        st.caption(f"GitHub 链接 {url or MISSING}")
    st.text(_stored_text(project["description"]) or "简介未记录")
    license_name = _stored_text(project["license"])
    st.text(f"许可证 {'未确认（NOASSERTION）' if license_name == 'NOASSERTION' else license_name or MISSING}")
    st.caption(f"仓库元数据采集时间 {_stored_text(project['collected_at']) or MISSING} · 来源表 repositories")
    st.subheader("技术标签")
    if tags:
        st.caption("领域 " + ("、".join(tag["name"] for tag in tags
                                      if tag["name"] and tag["name"] == tag["category"]) or MISSING))
        st.text("、".join(tag["name"] for tag in tags))
        st.caption("标签来源 repo_technologies → technologies")
    else:
        st.caption("技术标签和领域未记录")

    if show_graph:
        from ui.explore_graph_page import render_graph

        render_graph(repository_id, _project_name(project), declarations, render_declaration)
        return
    from ui.learn_page import project_knowledge
    from ui.project_activity_ui import toggle

    from ui.my_projects_page import open_activity

    if toggle("repository", [repository_id], _project_name(project), "收藏项目", "取消项目收藏"):
        st.button("查看已收藏项目", on_click=open_activity, args=("repository", repository_id))

    def reference_for_pick():
        st.session_state["pick_reference"] = _project_name(project)
        st.session_state.setdefault("pick_draft", {})["search_description"] = _project_name(project)
        st.session_state["openpick_navigation"] = "智能选型 Pick"

    st.button("作为 Pick 选型参考", on_click=reference_for_pick)
    project_knowledge(repository_id, "技术探索 Explore", f"explore_knowledge_{repository_id}")
    st.button("查看直接依赖图", on_click=_show_graph, args=(True,))
    st.subheader("直接依赖声明")
    st.caption("暂无传递依赖数据。下方列出可追溯的直接声明。")
    if declarations is None:
        st.error("直接依赖证据读取失败。仓库基本信息仍可查看。")
    else:
        _dependencies(declarations)


def render_explore(database=DB_PATH):
    st.title("技术探索 Explore")
    _source(database)
    repository_id = st.session_state.get("explore_repository_id")
    if repository_id is not None:
        _detail(database, repository_id)
        return
    from ui.explore_evidence_page import render_evidence, select

    with st.container(key="explore_subnav"):
        section = select("浏览区", "explore_section", ["项目列表", "技术画像", "样本共现", "数据看板"],
                         radio=True, horizontal=True, label_visibility="collapsed")
    if section == "项目列表":
        _browse(database)
    elif section == "数据看板":
        from ui.explore_dashboard_page import render_dashboard

        render_dashboard(database)
    else:
        render_evidence(database, section, _open_project)
