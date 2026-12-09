"""Streamlit interaction and evidence display for Pick."""

from dataclasses import replace
import logging
from pathlib import Path, PurePosixPath
import sqlite3

import streamlit as st

from ui.explore_page import open_project
from ui.project_context import project_heading, start_project
from database.pick_repository import load_repository_tags
from services import recommendation, requirement_analysis, technology_plan
from services.pick_search import recommend_for_pick


LOGGER = logging.getLogger(__name__)
BUILD_GUIDE_KEY = "build_personalized_guide"
BUILD_REPAIR_KEY = "build_continue_with_gaps"
EVIDENCE_STATUS = {
    "unavailable": "暂不可用",
    "insufficient_evidence": "证据不足",
    "no_match": "暂无匹配规则",
    "not_requested": "未请求",
}
CLASSIFICATION_STATUS = {
    "accepted": "已通过归档门槛",
    "low_confidence": "拒判 · 置信度门槛未通过",
    "needs_human_review": "拒判 · 需要人工复核",
    "insufficient_evidence": "拒判 · 文本证据不足",
    "out_of_scope": "拒判 · 超出分类范围",
}
APPLICABILITY = {"applicable": "适用", "not_applicable": "不适用", "unconfirmed": "待确认"}
CONSTRAINT_STATUS = {"compatible": "静态约束有交集", "conflict": "冲突", "unconfirmed": "待确认"}
ROLE_STATUS = {
    "supported": "有依据支持", "pending": "功能待确认",
    "uncovered": "无覆盖", "unavailable": "召回或证据不可用",
}


def _clear_plans():
    for key in ("pick_plan_result", "pick_plan_selection", "pick_plan_view", "pick_plan_evidence_view",
                BUILD_GUIDE_KEY, BUILD_REPAIR_KEY, "pick_restored_selection", "project_step_focus"):
        st.session_state.pop(key, None)


def _current_plan_result():
    state = st.session_state
    result = state.get("pick_plan_result")
    confirmed = state.get("pick_confirmed_analysis")
    if result is not None and (
        state.get("requirement", "") != state.get("pick_home_requirement", "")
        or confirmed != (result.request, tuple(role.role for role in result.roles))
        or result.snapshot != technology_plan.snapshot_stamp()
    ):
        _clear_plans()
        return None
    return result


def read_build_selection():
    """Use the same confirmed request and snapshot checks as the comparison."""
    result = _current_plan_result()
    state = st.session_state
    restored = state.get("pick_restored_selection")
    if restored:
        selection, requirement = restored
        if (state.get("requirement", "") == requirement
                and selection[0].snapshot == technology_plan.snapshot_stamp()):
            return selection
        _clear_plans()
    analysis = state.get("pick_analysis")
    return result, st.session_state.get("pick_plan_selection"), analysis[1].questions if analysis else ()


def reset_project_selection():
    from ui.learn_page import reset_navigation

    _clear_plans()
    reset_navigation()
    for key in ("pick_analysis", "pick_confirmed_analysis", "pick_analysis_error", "pick_result",
                "pick_selected_repository", "pick_reference", "pick_search_hints", "pick_role_focus",
                "pick_review_arriving", "pick_build_repair", "pick_retry_plans",
                "project_step_arriving", "project_saved_notice",
                "pick_draft", "pick_home_requirement", "pick_task_view"):
        st.session_state.pop(key, None)


def install_restored_selection(selection):
    reset_project_selection()
    state = st.session_state
    request = selection[0].request
    start_project(request.goal, selection[1])
    state.update(requirement=request.goal, pick_home_requirement=request.goal,
                 pick_draft={"original": request.goal}, project_name=request.goal)
    state["pick_restored_selection"] = (selection, request.goal)
    if selection[1] is None or any(match is None for plan in selection[0].plans
                                  if plan.plan_id == selection[1] for match in plan.assignments):
        state[BUILD_REPAIR_KEY] = (request.request_id, selection[1])


def _terms(value):
    return tuple(part.strip() for part in value.replace("，", ",").split(",") if part.strip())


def _show_form(use_analysis):
    state = st.session_state
    home_requirement = state.get("requirement", "")
    if home_requirement != state.get("pick_home_requirement", ""):
        state["pick_home_requirement"] = home_requirement
        state["pick_draft"] = {"original": home_requirement}
        state.pop("pick_reference", None)
        state.pop("pick_result", None)
        state.pop("pick_selected_repository", None)
        state.pop("pick_analysis", None)
        state.pop("pick_confirmed_analysis", None)
        state.pop("pick_analysis_error", None)
        _clear_plans()
    previous = state.get("pick_draft", {})

    def keep_draft(field, widget):
        state.setdefault("pick_draft", {})[field] = state[widget]

    if reference := state.get("pick_reference"):
        st.info(f"选型参考 · {reference}。可编辑检索文字，再确认检索或填写技术角色。")
        st.button("移除项目参考", on_click=lambda: state.pop("pick_reference", None))

    with st.container(key="pick_request"):
        original = st.text_area(
            "描述你的开发需求", value=previous.get("original", home_requirement),
            placeholder="例如：我想开发数据分析网站，需要数据清洗和交互式可视化。",
            height=128, key="pick_original", on_change=keep_draft, args=("original", "pick_original"),
        )
        search = ""
        if not use_analysis:
            search = st.text_input(
                "检索文字（可调整）", value=previous.get("search_description", ""),
                placeholder="例如：data analysis visualization",
                help="可以留空。直接匹配无结果时，会尝试从已识别的中文词语查找相关技术。填写后使用你指定的文字。",
                key="pick_search", on_change=keep_draft, args=("search_description", "pick_search"),
            )
        with st.expander("结构化约束（选填）"):
            goal = st.text_input("项目类型", value=previous.get("goal", ""), key="pick_goal",
                                  on_change=keep_draft, args=("goal", "pick_goal"))
            features = st.text_input("主要功能", value=previous.get("features", ""),
                                     help="多项用逗号分隔。", key="pick_features",
                                  on_change=keep_draft, args=("features", "pick_features"))
            language = st.text_input("开发语言", value=previous.get("language", ""), key="pick_language",
                                  on_change=keep_draft, args=("language", "pick_language"))
            difficulty = st.text_input("技术难度", value=previous.get("difficulty", ""), key="pick_difficulty",
                                  on_change=keep_draft, args=("difficulty", "pick_difficulty"))
            scale = st.text_input("项目规模", value=previous.get("scale", ""), key="pick_scale",
                                  on_change=keep_draft, args=("scale", "pick_scale"))
            constraints = st.text_input("其他特殊要求", value=previous.get("constraints", ""), key="pick_constraints",
                                  on_change=keep_draft, args=("constraints", "pick_constraints"))
            st.caption("语言、难度、规模与其他要求随请求记录。当前候选顺序按描述匹配生成。")
        if not use_analysis or state.get("current_project"):
            role_count = st.selectbox("手动组合的角色数", range(1, technology_plan.ROLE_LIMIT + 1), index=1)
        if use_analysis:
            st.caption("分析时会将需求和约束发送给模型 API。")
        submitted = st.button("分析需求" if use_analysis else "确认并获取推荐", type="primary", key="pick_submit_request")
        manual = (not use_analysis or state.get("current_project")) and st.button("手动确认技术角色")

    if submitted or manual:
        request = recommendation.RecommendationRequest(
            original=original,
            search_description=search,
            goal=goal.strip(),
            required_features=_terms(features),
            technology_preferences=_terms(language),
            technical_constraints=tuple(
                f"{label}：{value.strip()}" for label, value in
                (("技术难度", difficulty), ("项目规模", scale), ("其他特殊要求", constraints))
                if value.strip()
            ),
        )
        state["pick_draft"] = dict(original=original, search_description=search, goal=goal, features=features,
                                   language=language, difficulty=difficulty, scale=scale, constraints=constraints)
        if manual:
            message = _invalid_text(request)
            if message:
                st.warning(message)
            else:
                _clear_plans()
                state.pop("pick_confirmed_analysis", None)
                state.pop("pick_analysis_error", None)
                state["pick_analysis"] = (
                    request, requirement_analysis.RequirementAnalysis(
                        "手动填写", request.goal or request.original, tuple(
                            requirement_analysis.TechnicalRole("", "", "") for _ in range(role_count)), (), ()),
                )
            return None
        return request
    return None


def _invalid_text(request):
    if not request.original.strip():
        return "请先描述你的开发需求。"
    if "\x00" in request.original + request.search_description or not any(
            character.isalnum() for character in request.original):
        return "请用文字或数字描述具体的开发需求。"
    return ""


def _analyze(request):
    state = st.session_state
    state.pop("pick_analysis_error", None)
    message = _invalid_text(request)
    if message:
        state["pick_analysis_error"] = message
        return
    project = state.get("current_project")
    with st.spinner("模型 API 正在整理项目路线…", show_time=True):
        try:
            analysis = requirement_analysis.analyze_requirement(request)
        except requirement_analysis.AnalysisError as error:
            if state.get("current_project") == project:
                state["pick_analysis_error"] = str(error)
        else:
            if state.get("current_project") == project:
                _clear_plans()
                for key in ("pick_confirmed_analysis", "pick_result", "pick_selected_repository"):
                    state.pop(key, None)
                state["pick_analysis"] = (request, analysis)


def _review_analysis():
    state = st.session_state
    if state.get("pick_analysis_error"):
        st.warning(state["pick_analysis_error"])
        if state.get("current_project"):
            st.caption("需求已保留。可再次分析，或选择「手动确认技术角色」继续。")
    if not state.get("pick_analysis"):
        return None
    request, analysis = state["pick_analysis"]
    key = f"pick_review_{request.request_id}"
    prior = state.get("pick_confirmed_analysis")
    initial_request, initial_roles = prior or (request, analysis.roles)
    repair_id, missing = state.get("pick_build_repair", (None, ()))
    repairing = repair_id == initial_request.request_id
    initial_constraints = initial_request.technical_constraints if prior else tuple(dict.fromkeys(
        (*request.technical_constraints, *analysis.constraints)))
    st.header("确认项目路线", anchor="pick-role-review")
    initial_tasks = requirement_analysis.role_tasks(initial_roles,
                    initial_request.project_route if prior else analysis.route)
    if state.pop("pick_review_arriving", False):
        st.info("从 Build 返回。Pick 会自动查找替代工具，你可以直接使用下方的推荐路线。")
        st.html("""<script>
            requestAnimationFrame(() => requestAnimationFrame(() => {
                document.getElementById("pick-plan-combinations")?.scrollIntoView({block: "start"});
            }));
            </script>""", unsafe_allow_javascript=True)
    if repairing:
        st.caption("Build 待补角色 · " + "、".join(initial_roles[i].feature for i in missing))
    st.text(f"需求原文 · {request.original}")
    st.caption(f"需求拆解来源 · {analysis.model}。确认后按技术类别查看本地样本中的候选。")
    if analysis.implementation_tasks:
        st.markdown("**需要自行实现或对接的业务功能**")
        for task in analysis.implementation_tasks:
            st.text(f"• {task}")
    if analysis.questions:
        st.text("待确认事项\n" + "\n".join(f"• {question}" for question in analysis.questions))
    with st.form(key):
        goal = st.text_input("项目目标", value=initial_request.goal if prior else analysis.goal, key=f"{key}_goal")
        constraints = st.text_area(
            "约束（每行一项）",
            value="\n".join(initial_constraints),
            key=f"{key}_constraints",
        )
        roles = []
        tasks = []
        for index, (role, task) in enumerate(zip(initial_roles, initial_tasks), 1):
            with st.container(border=True):
                if state.get("current_project"):
                    st.markdown(f"**任务 {index}**")
                    phase = st.selectbox(f"阶段 {index}", ("准备", "实现", "验收"),
                                         index=("准备", "实现", "验收").index(task.phase),
                                         key=f"{key}_{index}_phase")
                    title = st.text_input(f"任务名称 {index}", value=task.title, key=f"{key}_{index}_title")
                    output = st.text_input(f"预期产出 {index}", value=task.output if task.title else "",
                                           key=f"{key}_{index}_output")
                    tasks.append(replace(task, phase=phase, title=title.strip(), output=output.strip()))
                feature = st.text_input(f"功能 {index}", value=role.feature, key=f"{key}_{index}_feature")
                category = st.text_input(f"技术类别 {index}", value=role.category, key=f"{key}_{index}_category")
                search = st.text_input(f"检索词 {index}", value=role.search_text, key=f"{key}_{index}_search")
            roles.append(requirement_analysis.TechnicalRole(feature.strip(), category.strip(), search.strip()))
        with st.expander("依赖场景与目标环境"):
            scenarios = list(recommendation.Scenario)
            scenario = st.radio("依赖场景", scenarios, index=scenarios.index(initial_request.scenario),
                                horizontal=True, key=f"{key}_scenario")
            environment = initial_request.environment
            optional = st.text_input("可选功能组（Optional Feature 场景填写）",
                                     value=", ".join(initial_request.optional_groups), key=f"{key}_optional")
            python = st.text_input("目标 Python 版本", value=environment.target_python_version or "",
                                   placeholder="3.11.8", key=f"{key}_python")
            platform = st.text_input("目标平台", value=environment.target_platform or "",
                                     placeholder="linux / windows / macos", key=f"{key}_platform")
            machine = st.text_input("目标架构", value=environment.platform_machine or "",
                                    placeholder="x86_64", key=f"{key}_machine")
            implementation = st.text_input("Python 实现", value=environment.implementation_name or "",
                                           placeholder="cpython", key=f"{key}_implementation")
        confirmed = st.form_submit_button("确认修改并重新生成方案" if repairing else "确认并获取推荐",
                                         type="primary")
    if confirmed:
        if not goal.strip() or any(not role.feature or not role.category or not role.search_text for role in roles):
            st.warning("请填写项目目标以及每项功能、技术类别和检索词。")
            return None
        confirmed_request = replace(
            request, goal=goal.strip(), required_features=tuple(role.feature for role in roles),
            technical_constraints=tuple(line.strip() for line in constraints.splitlines() if line.strip()),
            scenario=scenario, optional_groups=_terms(optional),
            project_route=tuple(replace(task, title=task.title or role.feature,
                                        output=task.output or f"完成{role.feature}的最小可验证交付")
                                for task, role in zip(tasks, roles)),
            implementation_tasks=analysis.implementation_tasks,
            environment=recommendation.TargetEnvironment(
                python.strip() or None, platform.strip() or None, machine.strip() or None, implementation.strip() or None),
        )
        message = recommendation.validate(confirmed_request)
        if message:
            st.warning(message)
            return None
        confirmation = (confirmed_request, tuple(roles))
        if confirmation != state.get("pick_confirmed_analysis"):
            _clear_plans()
        state["pick_confirmed_analysis"] = confirmation
        if repairing:
            state["pick_retry_plans"] = True
    if not state.get("pick_confirmed_analysis"):
        return None
    confirmed_request, confirmed_roles = state["pick_confirmed_analysis"]
    task_widget = f"{key}_role"
    remembered_request, remembered_index = state.get("pick_task_view", (None, 0))

    def remember_task():
        state["pick_task_view"] = (confirmed_request.request_id, state[task_widget])

    selected = st.selectbox(
        "按项目任务查看候选" if confirmed_request.project_route else "按技术需求查看候选",
        range(len(confirmed_roles)), key=task_widget, on_change=remember_task,
        index=remembered_index if (remembered_request == confirmed_request.request_id
                                   and remembered_index < len(confirmed_roles)) else 0,
        format_func=lambda i: f"{confirmed_roles[i].category} · {confirmed_roles[i].feature}",
    )
    if confirmed_request.project_route:
        task = confirmed_request.project_route[selected]
        st.info(f"当前任务 · {task.phase} / {task.title}。预期产出 · {task.output}")
    return replace(confirmed_request, search_description=confirmed_roles[selected].search_text,
                   project_task_id=confirmed_request.project_route[selected].id
                   if confirmed_request.project_route else "")


def _submit(request):
    state = st.session_state
    previous = state.get("pick_result")
    previous_request = state.get("pick_submitted_request")
    if (previous and previous.status in {"ok", "no_candidates"}
            and previous_request and replace(request, request_id=previous_request.request_id) == previous_request):
        return

    state.pop("pick_result", None)
    state.pop("pick_selected_repository", None)
    message = _invalid_text(request)
    if message:
        state["pick_result"] = recommendation.RecommendationResult(
            request, "invalid_request", message=message)
        return

    # Streamlit runs the form submission synchronously in this session.
    state["pick_active_request"] = request.request_id
    try:
        with st.spinner("正在匹配项目并读取证据…", show_time=True):
            try:
                result, hints = recommend_for_pick(request)
            except Exception:
                LOGGER.exception("Pick request failed request_id=%s", request.request_id)
                result = recommendation.RecommendationResult(request, "retrieval_unavailable")
                hints = ()
            if state.get("pick_active_request") == request.request_id:
                state["pick_result"] = result
                state["pick_submitted_request"] = request
                state["pick_search_hints"] = hints
    finally:
        if state.get("pick_active_request") == request.request_id:
            state.pop("pick_active_request", None)


def _source(label, value):
    if value:
        path = Path(value)
        st.caption(f"{label} · {path.parent.name}/{path.name}" if path.parent.name else f"{label} · {path.name}")


def _classification(evidence):
    status = evidence["status"]
    if not evidence.get("model"):
        st.write(EVIDENCE_STATUS.get(status, status))
        return
    st.write(CLASSIFICATION_STATUS.get(status, status))
    if status == "low_confidence":
        st.write("归档评估没有可用的分差门槛。" if evidence["threshold"] is None
                 else "模型分差低于归档门槛。")
    elif status == "needs_human_review":
        st.write("归档门控要求复核，通常涉及多用途或不同特征的判断不一致。")
    elif status == "insufficient_evidence":
        st.write("归档评估缺少可用于分类的项目描述特征。")
    if evidence["purpose"]:
        st.text(f"辅助用途 · {evidence['purpose']}")
    if evidence["margin"] is not None:
        threshold = evidence["threshold"]
        threshold_text = f"{threshold:.4f}" if threshold is not None else "暂无"
        st.caption(f"Linear SVM 决策分差 {evidence['margin']:.4f} · 归档门槛 {threshold_text}")
    st.caption(evidence["scope"])
    st.caption(f"归档门控 · {evidence['gate']} ｜ 请求门控 · {evidence['request_gate']} ｜ 标签版本 · {evidence['labels']}")
    _source("分类来源", evidence["source"])


def _associations(evidence, key):
    if evidence.get("identities_mapped"):
        st.caption("经验规则反映样本内的共同出现情况。工程依赖请查阅直接声明。")
    else:
        st.caption("经验规则反映样本内的共同出现情况。规则项与方案技术的映射仍待验证。")
    if evidence["status"] != "available":
        st.write(EVIDENCE_STATUS.get(evidence["status"], evidence["status"]))
        if evidence.get("scope"):
            st.caption(evidence["scope"])
        _source("规则来源", evidence.get("source"))
        return
    rules = evidence["rules"]
    rule_index = st.selectbox(
        "选择关联规则", range(len(rules)), key=f"{key}_rule",
        format_func=lambda i: f"{' + '.join(rules[i]['antecedents'])} → {' + '.join(rules[i]['consequents'])}",
    )
    rule = rules[rule_index]
    st.text(f"{' + '.join(rule['antecedents'])} → {' + '.join(rule['consequents'])}")
    st.write(f"支持度 {rule['support']:.2%} · 置信度 {rule['confidence']:.2%} · 提升度 {rule['lift']:.3g}")
    st.caption(f"{evidence['scope']} · 共同出现 {rule['support_count']} / {rule['transaction_count']} 个有效事务")
    params = rule["parameters"]
    domain = params.get("domain") or "全局"
    st.caption(
        f"{domain} · {params['dataset_mode']} · 最低支持度 {params['min_support']:.2%} · "
        f"最低置信度 {params['min_confidence']:.2%} · 最低提升度 {params['min_lift']} · 最大项集长度 {params['max_len']}"
    )
    st.text(f"数据版本 · {rule['dataset_version']}\n规则标识 · {rule['rule_key']}")
    _source("规则来源", evidence["source"])
    projects = rule["projects"]
    index = st.selectbox(
        "选择支持项目，查看声明来源", range(len(projects)), key=f"{key}_rule_{rule_index}_project",
        format_func=lambda i: f"{projects[i]['repository_full_name']} · #{projects[i]['repository_id']}",
    )
    project = projects[index]
    st.link_button("打开支持项目 GitHub", project["github_url"])
    st.dataframe([
        {"声明 ID": row["dependency_id"], "包": row["original_name"],
         "范围": row["dependency_scope"], "来源文件": row["source_file"]}
        for row in project["declarations"]
    ], hide_index=True)
    return rule


def _dependencies(evidence):
    st.caption("直接声明的静态诊断。实际安装结果和传递依赖仍待验证。")
    if evidence["status"] != "available":
        st.write(EVIDENCE_STATUS.get(evidence["status"], evidence["status"]))
        return
    environment = evidence["environment"]
    target = " / ".join(environment[field] or "未指定" for field in (
        "target_python_version", "target_platform", "platform_machine", "implementation_name"))
    st.caption(f"场景 {evidence['scenario']} · Python / 平台 / 架构 / 实现 · {target} · 来源 {evidence['source']}")
    groups = evidence["version_intersections"]
    if groups:
        st.markdown("**版本约束诊断**")
        st.dataframe([
            {"包": row["package_name"], "安装目录": row["installation_root"],
             "诊断": CONSTRAINT_STATUS.get(row["status"], row["status"]),
             "约束": " / ".join(value or "未声明" for value in row["original_constraints"]),
             "依据": row["reason"], "建议": row["recommendation"],
             "声明 ID": ", ".join(map(str, row["declaration_ids"])),
             "冲突声明 ID": ", ".join(map(str, row["conflict_declaration_ids"]))}
            for row in groups
        ], hide_index=True)
    else:
        st.write("当前场景没有可供版本求交的声明。")
    st.markdown("**直接依赖声明**")
    st.dataframe([
        {"声明 ID": row["dependency_id"], "包": declaration["stored_package_name"],
         "生态": declaration["ecosystem"], "来源类型": declaration["source_type"],
         "约束": declaration["version_constraint"], "范围": declaration["dependency_scope"],
         "适用性": APPLICABILITY[row["applicability_status"]], "判定依据": row["evaluation_reason"],
         "可选组": row["declaration_optional_group"], "来源文件": declaration["source_file"],
         "安装目录": str(PurePosixPath(declaration["source_file"].replace("\\", "/")).parent)
         if declaration["source_file"] else "未知",
         "声明原文": declaration["raw_declaration"], "Python 条件": declaration["python_condition"],
         "环境标记": declaration["environment_marker"], "记录状态": declaration["status"],
         "记录状态原因": declaration["status_reason"]}
        for row in evidence["declarations"] for declaration in (row["declaration"],)
    ], hide_index=True)


def _show_detail(candidate, key):
    from ui.learn_page import project_knowledge

    project_knowledge(candidate.repository_id, "智能选型 Pick", f"{key}_knowledge")
    st.markdown("**项目资料**")
    try:
        tags = load_repository_tags(candidate.repository_id, candidate.data_provenance["database"])
    except (OSError, sqlite3.Error, KeyError, TypeError):
        LOGGER.exception("Pick tags failed repository_id=%s", candidate.repository_id)
        st.write("技术标签暂不可用。")
    else:
        st.text(" · ".join(f"{name} ({category})" if category else name for name, category in tags)
                if tags else "数据库暂无关联技术标签。")
    metadata = candidate.repository_metadata
    st.text(f"采集时间 · {metadata.get('collected_at') or '未记录'} ｜ 来源 · GitHub 仓库快照")
    st.text(f"仓库 ID · {candidate.repository_id}")

    with st.expander("文本匹配依据", expanded=True):
        st.write(candidate.explanation["retrieval"])
        st.text("匹配词 · " + ("、".join(candidate.matched_terms) or "暂无"))
        st.caption(f"描述余弦相似度 · {candidate.semantic_score:.4f} · 功能适配仍待核实")
        _source("描述特征清单", candidate.data_provenance.get("feature_manifest"))
    with st.expander("项目群画像（K-means）"):
        evidence = candidate.cluster_evidence
        if evidence["status"] == "available":
            st.text(f"簇 {evidence['cluster_id']} · {evidence['name']}\n{evidence['profile']}")
            st.text("代表依赖 · " + ("、".join(evidence["representative_features"]) or "暂无"))
            st.caption("画像概括项目群的共同特征，单个项目的实际功能仍需核实。")
            st.caption(f"画像版本 · {evidence['version']}")
            _source("分簇来源", evidence.get("source"))
            _source("画像来源", evidence.get("profile_source"))
            _source("人工复核来源", evidence.get("review_source"))
        else:
            st.write(EVIDENCE_STATUS.get(evidence["status"], evidence["status"]))
    with st.expander("分类辅助判断"):
        _classification(candidate.classification_evidence)
    with st.expander("样本关联（Apriori）"):
        _associations(candidate.association_evidence, key)
    with st.expander("直接依赖与版本约束"):
        _dependencies(candidate.dependency_evidence)
    with st.expander("证据边界"):
        for note in candidate.uncertainty:
            if ": " not in note:
                st.write(note)
        st.caption("相关学习内容暂无已验证的项目映射。")


def _toggle_detail(repository_id):
    state = st.session_state
    selected = state.get("pick_selected_repository")
    state["pick_selected_repository"] = None if selected == repository_id else repository_id


def _show_candidate(candidate, request_id, task=None):
    key = f"pick_{request_id}_{candidate.repository_id}"
    selected = st.session_state.get("pick_selected_repository") == candidate.repository_id
    with st.container(border=True, key=key):
        st.subheader(f"{candidate.retrieval_rank}. {candidate.full_name}")
        if task:
            st.caption(f"适用任务 · {task.title} ｜ 待确认 · 能否满足「{task.output}」")
        st.text(candidate.description or "数据库暂无项目简介。")
        metadata = candidate.repository_metadata
        stars = metadata.get("stars")
        star_text = f"{stars:,}" if stars is not None else "未记录"
        st.text(f"{metadata.get('language') or '语言未记录'} · Stars {star_text} · "
                f"许可证 {metadata.get('license') or '未记录'} · 更新 {metadata.get('updated_at') or '未记录'}")
        st.text("匹配词 · " + ("、".join(candidate.matched_terms) or "暂无"))
        classification = candidate.classification_evidence
        status = classification["status"]
        st.caption("分类辅助 · " + (CLASSIFICATION_STATUS if classification.get("model") else EVIDENCE_STATUS)
                   .get(status, status))
        dependency = candidate.dependency_evidence
        if dependency["status"] != "available":
            st.caption(f"直接依赖 · {EVIDENCE_STATUS.get(dependency['status'], dependency['status'])}")
        else:
            statuses = [group["status"] for group in dependency["version_intersections"]]
            st.caption(f"直接依赖 · {len(dependency['declarations'])} 条声明 · "
                       f"{statuses.count('conflict')} 组冲突 · {statuses.count('unconfirmed')} 组待确认")
        with st.container(horizontal=True):
            if candidate.html_url:
                st.link_button("GitHub", candidate.html_url)
            st.button("收起项目详情" if selected else "查看项目详情", key=f"{key}_detail",
                      on_click=_toggle_detail, args=(candidate.repository_id,))


def _role_evidence(match):
    candidate = match.candidate
    st.text(f"{candidate.full_name} · 仓库 #{candidate.repository_id} · 召回第 {candidate.retrieval_rank} 位")
    st.text(match.project["description"] or "仓库简介暂无")
    st.caption(candidate.explanation["retrieval"] + " 匹配词 · " + "、".join(candidate.matched_terms))
    if match.function_phrase:
        st.text(f"功能依据 · 简介包含「{match.function_phrase}」")
    if match.tags:
        st.text("关联标签 · " + "、".join(f"{tag['name']} (#{tag['technology_id']})" for tag in match.tags))
    for item in match.deployment:
        sources = (["简介"] if item["description"] else []) + (
            [f"标签 #{item['tag']['technology_id']}"] if item["tag"] else [])
        st.text(f"部署线索 · {item['label']} · {', '.join(sources)}")
    cluster = candidate.cluster_evidence
    if cluster["status"] == "available":
        st.caption(f"K-means · 簇 {cluster['cluster_id']} · {cluster['name']} · {cluster['profile']}")
        _source("聚类来源", cluster["source"])
    else:
        st.caption("K-means · " + EVIDENCE_STATUS.get(cluster["status"], cluster["status"]))
    _classification(candidate.classification_evidence)


def _plan_dependencies(plan):
    st.caption("方向为仓库 → 声明包。安装目录相同的字符串无法确认跨仓库的共同安装环境。")
    evidence = plan.dependency
    if evidence["mapped_package_edges"]:
        for edge in evidence["mapped_package_edges"]:
            identity, row = edge["identity"], edge["declaration"]
            st.text(f"仓库 #{edge['source_repository']} → PyPI {edge['package']} · "
                    f"已映射仓库 #{edge['target_repository']} · 声明 #{row['dependency_id']} · "
                    f"{APPLICABILITY[row['applicability_status']]}")
            st.text(f"技术 #{identity['technology_id']} · GitHub 标识 #{identity['github_identifier_id']} "
                    f"({identity['github_source']}) · PyPI 标识 #{identity['pypi_identifier_id']} "
                    f"({identity['pypi_source']})")
    else:
        st.caption("跨仓库包身份映射暂无依据。")
    if evidence["shared_packages"]:
        st.dataframe([
            {"同名包": row["package"], "静态诊断": CONSTRAINT_STATUS[row["status"]],
             "依据": row["reason"], "共同安装来源": row["context"] or "待确认",
             "仓库 / 声明 / 目录": "、".join(f"#{pid} / #{did} / {root or '未知'}"
                                       for pid, did, root in row["references"]),
             "冲突声明 ID": ", ".join(map(str, row["conflicts"]))}
            for row in evidence["shared_packages"]
        ], hide_index=True)
    else:
        st.caption("当前场景没有可比较的跨仓库共享包声明。")
    for pid, direct in evidence["by_repository"].items():
        st.markdown(f"**仓库 #{pid} 的直接声明**")
        _dependencies(direct)


def _plan_associations(plan, archive, key):
    association = plan.association
    st.caption(archive["filter"])
    if association["status"] == "unavailable":
        st.info("版本匹配的 Runtime 留档暂不可用。")
        return
    st.caption(f"全局 Runtime · {archive['transaction_count']} 个有效事务 · "
               f"最低出现次数 {archive['minimum_occurrences']} · 归档含 {archive['rule_count']} 条规则")
    if parameters := archive["parameters"]:
        st.caption(f"最低支持度 {parameters['min_support']:.2%} · 最低置信度 {parameters['min_confidence']:.2%} · "
                   f"最低提升度 {parameters['min_lift']} · 最大项集长度 {parameters['max_len']}")
    st.text(f"事务数据版本 · {archive['dataset_version']}")
    _source("事务来源", archive["snapshot_source"])
    if association["status"] == "identity_unavailable":
        st.info("包身份来源暂不可用。仍可查看归档中的支持事务及声明。")
    elif association["unidentified"]:
        st.caption("PyPI 身份待确认的仓库 · " + "、".join(f"#{pid}" for pid in association["unidentified"]))
    if association["rules"]:
        rule = _associations({"status": "available", "scope": "完整项集已与所选仓库映射的样本共现",
                              "source": archive["source"], "rules": association["rules"],
                              "identities_mapped": True}, f"{key}_matched")
        st.text("规则项映射 · " + "、".join(
            f"{item['package']} → 仓库 #{item['repository_id']} / 技术 #{item['technology_id']} / "
            f"PyPI 标识 #{item['pypi_identifier_id']}"
            for item in rule["mapped_technologies"]))
    else:
        st.info("暂无与所选仓库的技术身份完整匹配的共现规则。")
    if association["support_only"]:
        st.markdown("**所选仓库参与支持的归档规则**")
        st.caption("支持仓库提供事务中的声明证据，规则未建立与本方案的完整技术映射。")
        _associations({"status": "available", "scope": "归档规则的支持事务",
                       "source": archive["source"], "rules": association["support_only"]}, f"{key}_support")


def _comparison(result, open_build):
    st.subheader("方案比较")
    for i, plan in enumerate(result.plans, 1):
        with st.container(border=True):
            covered = sum(match is not None for match in plan.assignments)
            label = "角色均有依据" if covered == len(result.roles) else "部分方案"
            st.markdown(f"**方案 {i} · {label} · {covered}/{len(result.roles)} 个角色**")
            for role, match in zip(result.roles, plan.assignments):
                item = f"{match.candidate.full_name} · #{match.candidate.repository_id}" if match else ROLE_STATUS[role.status]
                st.text(f"{role.role.category} · {role.role.feature} → {item}")
            st.text("取舍和适用线索 · " + "、".join(plan.tradeoffs))
            st.text(plan.cooperation)
            if plan.risks:
                st.text("局限 · " + "、".join(plan.risks))
            direct = tuple(plan.dependency["by_repository"].values())
            groups = [row for evidence in direct for row in evidence.get("version_intersections", ())]
            groups.extend(plan.dependency["shared_packages"])
            count = sum(len(evidence.get("declarations", ())) for evidence in direct)
            st.caption(f"直接依赖 · {count} 条声明 · 静态诊断 "
                       f"{sum(row['status'] == 'conflict' for row in groups)} 组冲突、"
                       f"{sum(row['status'] == 'unconfirmed' for row in groups)} 组待确认")
            if any(evidence["status"] != "available" for evidence in direct):
                st.caption("部分项目的直接依赖证据不足或暂不可用。")
            if any(group["status"] == "conflict" for group in groups):
                st.warning("存在静态版本冲突，展开直接依赖查看约束与声明。")
            association = plan.association
            st.caption("样本共现 · " + (
                f"{len(association['rules'])} 条完整映射规则" if association["rules"]
                else "留档暂不可用" if association["status"] == "unavailable"
                else "包身份来源暂不可用" if association["status"] == "identity_unavailable"
                else "暂无完整映射规则"))

    state = st.session_state
    by_id = {plan.plan_id: (i, plan) for i, plan in enumerate(result.plans, 1)}
    def remember_view():
        state["pick_plan_evidence_view"] = state["pick_plan_view"]

    remembered = state.get("pick_plan_evidence_view")
    if "pick_plan_view" not in state and remembered in by_id:
        state["pick_plan_view"] = remembered
    view = st.selectbox("查看方案证据", tuple(by_id), key="pick_plan_view", on_change=remember_view,
                        format_func=lambda plan_id: f"方案 {by_id[plan_id][0]}")
    i, plan = by_id[view]
    if st.button(f"确定技术方案 {i}" if state.get("current_project") else f"选择方案 {i}", key="pick_select_plan", type="primary" if state.get("pick_plan_selection") != view else "secondary"):
        if view != state.get("pick_plan_selection"):
            state.pop(BUILD_GUIDE_KEY, None)
            state.pop(BUILD_REPAIR_KEY, None)
        state.pop("project_step_focus", None)
        state["pick_plan_selection"] = view
    selected = state.get("pick_plan_selection")
    if selected in by_id:
        st.success(f"当前会话已选择方案 {by_id[selected][0]}")
        from ui.my_projects_page import render_save

        analysis = state.get("pick_analysis")
        st.button("进入 Build 查看实践指南", key="pick_open_build", type="primary", on_click=open_build)
        st.caption("进入 Build 后，当前方案会自动加入「我的项目」。")
        render_save(result, by_id[selected][1], analysis[1].questions if analysis else ())
    with st.expander(f"方案 {i} · 角色依据", expanded=state.get("pick_role_focus") == view):
        for index, (role, match) in enumerate(zip(result.roles, plan.assignments)):
            st.text(f"{role.role.category} · {role.role.feature}")
            if match:
                def explore_role(repository_id):
                    state["pick_role_focus"] = view
                    open_project(repository_id, "智能选型 Pick")

                st.button("在 Explore 查看项目", key=f"plan_explore_{view}_{index}",
                          on_click=explore_role, args=(match.candidate.repository_id,))
                _role_evidence(match)
                from ui.learn_page import project_knowledge

                project_knowledge(match.candidate.repository_id, "智能选型 Pick",
                                  f"plan_{plan.plan_id}_{index}")
            else:
                st.write(role.reason)
    with st.expander(f"方案 {i} · 直接依赖和静态风险"):
        _plan_dependencies(plan)
    with st.expander(f"方案 {i} · 共现证据"):
        _plan_associations(plan, result.runtime_archive, f"plan_{plan.plan_id}")


def _show_plans(confirmed, open_build):
    request, roles = confirmed
    state = st.session_state
    st.header("技术方案组合", anchor="pick-plan-combinations")
    had_result = state.get("pick_plan_result") is not None
    result = _current_plan_result()
    if had_result and result is None:
        st.info("已确认输入或数据快照有变化，请重新生成。")
    repair_id, missing = state.get("pick_build_repair", (None, ()))
    repair_roles = missing if repair_id == request.request_id else ()
    retry = state.pop("pick_retry_plans", False) and bool(repair_roles)
    generate = st.button("生成技术方案", key="pick_generate_plans",
                         type="secondary" if repair_roles or (result and result.plans) else "primary")
    if generate or retry:
        with st.spinner("正在逐角色召回并核对证据…", show_time=True):
            try:
                revised = technology_plan.generate_plans(request, roles, repair_roles=repair_roles)
            except Exception:
                LOGGER.exception("Pick plan generation failed request_id=%s", request.request_id)
                st.error("技术方案暂时无法生成，可再次点击生成重试。")
            else:
                _clear_plans()
                result = revised
                state["pick_plan_result"] = result
    if result is None:
        return

    st.text(f"已确认目标 · {request.goal}")
    if result.provenance:
        st.caption(f"数据版本 · {result.provenance['dataset_version']} · 特征 {result.provenance['feature_version']} · "
                   f"{result.provenance['repository_count']} 个项目")
    target = " / ".join(value or "未指定" for value in vars(request.environment).values())
    st.caption(f"依赖场景 {request.scenario} · Python / 平台 / 架构 / 实现 · {target}"
               + (f" · 可选组 {', '.join(request.optional_groups)}" if request.optional_groups else ""))
    constraints = (*request.technical_constraints, *request.technology_preferences)
    if constraints:
        st.text("待核实的用户约束及技术偏好 · " + "、".join(constraints))
    gaps = [role for role in result.roles if role.status != "supported"]
    if repair_roles:
        recommended = max(result.plans, key=lambda plan: sum(match is not None for match in plan.assignments),
                          default=None)
        chosen_id = recommended.plan_id if recommended else None
        complete = recommended is not None and all(match is not None for match in recommended.assignments)

        def continue_in_build():
            state["pick_plan_selection"] = chosen_id
            state.pop(BUILD_GUIDE_KEY, None)
            state.pop("project_step_focus", None)
            if complete:
                state.pop(BUILD_REPAIR_KEY, None)
            else:
                state[BUILD_REPAIR_KEY] = (request.request_id, chosen_id)
            open_build()

        if complete:
            st.success("已找到覆盖全部功能的方案。")
        else:
            st.info("有些功能仍需单独实现或接入。继续后，Build 会保留已找到的工具，并为剩余功能列出实现和验收步骤。")
        st.button("使用完整方案并继续" if complete else "生成补齐步骤并继续",
                  key="pick_apply_repair", type="primary", on_click=continue_in_build)
    if gaps:
        st.markdown("**还缺哪些组件**")
        for gap in gaps:
            st.text(f"{gap.role.feature} · {gap.reason}")
            if repair_roles:
                for warning in gap.warnings:
                    st.caption(warning)
                if gap.status == "unavailable":
                    st.write("重新生成可重试证据读取。")
                else:
                    if gap.matches:
                        st.write("待验证候选 · " + "、".join(m.candidate.full_name for m in gap.matches[:3]))
                    st.write(f"为「{gap.role.feature}」单独定义输入、输出和一个验收样例。"
                             "可核实候选文档中的对应接口，或将该功能作为独立的自实现任务。"
                             "若已有明确的库名或英文术语，填写到该角色的检索词后重新生成。")
        st.caption("可在上方修改技术角色并重新确认。复合功能可拆成独立组件，业务逻辑可留在项目目标中。")
    with st.expander("查看逐角色召回与证据"):
        for role in result.roles:
            st.text(f"{role.role.category} · {role.role.feature} · {ROLE_STATUS[role.status]}")
            st.caption(f"检索词 · {role.role.search_text} · {role.reason}")
            for warning in role.warnings:
                st.caption(warning)
            for match in role.matches:
                st.text(f"召回 {match.candidate.retrieval_rank} · {match.candidate.full_name} · "
                        f"#{match.candidate.repository_id} · "
                        + ("具备功能依据" if match.function_phrase else "功能待确认"))
    if result.status == "unavailable" or any(role.status == "unavailable" for role in result.roles):
        st.warning("部分召回或证据不可用。可以重新生成。")
    if result.plans:
        _comparison(result, open_build)
    else:
        st.info(result.message)
        st.caption("可回到需求确认区修改角色和检索词，再生成方案。")


def render_pick(open_build, *, open_settings=None):
    with st.container(key="pick_page"):
        st.markdown("""
        <style>
        .st-key-pick_page [data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
        .st-key-pick_page :is(h3, [data-testid="stCaptionContainer"]) {overflow-wrap: anywhere;}
        .st-key-pick_page [data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
        </style>
        """, unsafe_allow_html=True)
        st.title("智能选型")
        st.html('<ol class="op-flow"><li>描述需求</li><li>确认路线与角色</li><li>按任务选工具</li><li>查看组合方案</li></ol>')
        if open_settings:
            st.button("模型 API 设置", key="pick_open_settings", icon=":material/tune:", on_click=open_settings)
        project_heading("项目路线与工具选型")
        use_analysis = requirement_analysis.analysis_enabled()
        st.caption("分析后可编辑任务、产出和技术角色。" if use_analysis else
                   "模型 API 未配置，可直接检索候选或手动确认角色。")
        request = _show_form(use_analysis)
        if use_analysis:
            if request is not None:
                _analyze(request)
            request = _review_analysis()
            if request is None:
                return
        elif request is not None and st.session_state.get("pick_analysis"):
            for key in ("pick_analysis", "pick_confirmed_analysis", "pick_analysis_error"):
                st.session_state.pop(key, None)
            _clear_plans()
        if not use_analysis:
            state = st.session_state
            if state.get("pick_analysis"):
                request = _review_analysis()
        if request is not None:
            _submit(request)
        if confirmed := st.session_state.get("pick_confirmed_analysis"):
            _show_plans(confirmed, open_build)
        result = st.session_state.get("pick_result")
        if result is None:
            return
        if result.status == "invalid_request":
            st.warning(result.message)
            return
        if result.status not in {"ok", "no_candidates"}:
            st.error("暂时无法获取推荐。请稍后再次提交。")
            st.caption(f"请求 ID · {result.request.request_id}")
            return

        hints = st.session_state.get("pick_search_hints", ())
        if not result.candidates:
            st.header("当前样本暂无匹配项目")
        else:
            st.header("相关技术候选" if hints else "推荐结果")
        st.text(f"本次需求 · {result.request.original}")
        if hints:
            st.text("中文检索提示 · " + "、".join(f"{phrase} → {search}" for phrase, search in hints))
            if result.candidates:
                st.info("原需求没有直接匹配。以下工具匹配的是提示中的技术关键词，可作为实现相关功能的参考。")
        if result.structured.get("retrieval_text"):
            st.text(f"实际检索文字 · {result.structured['retrieval_text']}")
        terms = result.structured.get("inferred", {}).get("retrieval_terms")
        if terms:
            st.text("识别到的描述词 · " + "、".join(terms))
        st.caption(f"请求 ID · {result.request.request_id} ｜ 快照 · "
                   f"{result.data_provenance['dataset_version']} ｜ 样本 · "
                   f"{result.data_provenance['repository_count']} 个项目")
        if result.status == "no_candidates":
            st.info(result.message)
            st.caption("可在上方修改检索文字，例如使用英文技术类别或库名，再次获取推荐。")
            return
        task = next((item for item in result.request.project_route
                     if item.id == result.request.project_task_id), None)
        candidates, evidence = st.columns([7, 5], gap="medium")
        with candidates:
            for candidate in result.candidates:
                _show_candidate(candidate, result.request.request_id, task)
        with evidence, st.container(border=True, key="pick_evidence_panel"):
            st.markdown("### 候选依据")
            selected = next((candidate for candidate in result.candidates
                             if candidate.repository_id == st.session_state.get("pick_selected_repository")), None)
            if selected:
                st.markdown("#### " + selected.full_name)
                key = f"pick_{result.request.request_id}_{selected.repository_id}"
                st.button("在 Explore 查看项目", key=f"{key}_explore", on_click=open_project,
                          args=(selected.repository_id, "智能选型 Pick"))
                _show_detail(selected, key)
            else:
                st.caption("选择「查看项目详情」以查看候选的匹配原因、来源和依赖风险。")
