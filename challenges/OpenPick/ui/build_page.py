"""Display the practice guide for the current Pick selection."""

from contextlib import nullcontext
import json
from dataclasses import dataclass, replace
from time import perf_counter

import streamlit as st

from ui.pick_page import BUILD_GUIDE_KEY, BUILD_REPAIR_KEY, read_build_selection
from ui.project_context import project_heading
from services import deepseek, learn_catalog, personalized_guide, sop_guide
from services.technology_plan import PlanResult


@dataclass(frozen=True)
class _GuideAttempt:
    result: PlanResult
    plan_id: str
    questions: tuple[str, ...]
    template: dict | None
    guide: personalized_guide.PersonalizedGuide | None = None
    error: str = ""
    elapsed_seconds: float | None = None

    def matches(self, result, plan_id, questions):
        return self.result is result and self.plan_id == plan_id and self.questions == questions


@dataclass(frozen=True)
class StepLocation:
    selection: tuple
    lesson_id: str
    practice: learn_catalog.Practice
    step_id: str
    attempt: _GuideAttempt | None = None

    def available(self, selection, template, lesson):
        if self.selection[0] is not selection[0] or self.selection[1:] != selection[1:]:
            return False
        if (not lesson or not lesson.practice
                or not self.practice.matches(template, lesson.practice.step["id"])
                or lesson.practice.template != template):
            return False
        if self.attempt is None:
            return self.step_id == self.practice.step["id"]
        return (st.session_state.get(BUILD_GUIDE_KEY) is self.attempt
                and self.attempt.matches(*selection) and self.attempt.template == template
                and any(step["id"] == self.step_id
                        and _example_step_id(self.attempt.guide, step, template) == self.practice.step["id"]
                        for step in self.attempt.guide.steps))


def _example_step_id(guide, step, template):
    key = step["example_ref"]
    if not key or not key.startswith("example:") or not template:
        return None
    evidence = guide.evidence.get(key, {})
    step_id = key.split(":", 1)[1]
    if (evidence.get("kind"), evidence.get("template"), evidence.get("version"),
            evidence.get("reference_id")) == ("sop_example", template["id"], template["version"],
                                              f"reference:{step_id}") and any(
            item["id"] == step_id and "example" in item for item in template["steps"]):
        return step_id
    return None


def _knowledge_buttons(lessons, step_id, selection, open_knowledge, *, attempt=None, guide_step_id=None):
    mapped = [lesson for lesson in lessons if lesson.practice.step["id"] == step_id]
    if not mapped:
        st.caption("这个步骤暂无已核对的知识点。可先查看步骤的资料和完成标准。")
    for lesson in mapped:
        st.caption(f"现在学习 · {lesson.practice.purpose}")
        location = StepLocation(selection, lesson.id, lesson.practice, guide_step_id or step_id, attempt)
        st.button("查看相关知识", key=f"build_knowledge_{'personal' if attempt else 'reference'}_"
                  f"{location.step_id}_{lesson.id}", help=lesson.content["title"],
                  on_click=open_knowledge, args=(location,))


def _summary(result, plan, questions):
    request = result.request
    environment = request.environment
    if plan:
        number = result.plans.index(plan) + 1
        st.subheader(f"已选方案 {number}")
        st.caption(f"方案标识 · {plan.plan_id}")
    else:
        st.subheader("当前需求与覆盖情况")
    if request.original:
        st.text(f"需求原文 · {request.original}")
    st.text(f"已确认目标 · {request.goal}")
    if result.provenance:
        st.caption(f"数据版本 · {result.provenance['dataset_version']} · "
                   f"特征 {result.provenance['feature_version']} · {result.provenance['repository_count']} 个项目")
    with st.container(border=True):
        st.text(f"依赖场景 · {request.scenario}")
        for name, value in (("Python", environment.target_python_version), ("平台", environment.target_platform),
                            ("架构", environment.platform_machine), ("实现", environment.implementation_name)):
            st.text(f"目标{name} · {value or '未指定'}")
        if request.optional_groups:
            st.text("可选功能组 · " + "、".join(request.optional_groups))
        for index, role in enumerate(result.roles):
            match = plan.assignments[index] if plan else None
            st.text(f"{role.role.category} · {role.role.feature}")
            st.text(f"{match.project['full_name']} · 仓库 #{match.candidate.repository_id}"
                    if match else role.reason)
    if pending := tuple(dict.fromkeys((*questions, *request.technical_constraints, *request.technology_preferences))):
        st.markdown("**待确认事项与用户约束**")
        for item in pending:
            st.text(f"• {item}")
    if plan:
        st.text(plan.cooperation)
        for item in plan.risks:
            st.text(f"• {item}")
        if unidentified := plan.association.get("unidentified"):
            st.text("发行包身份待确认 · " + "、".join(f"仓库 #{pid}" for pid in unidentified))
        if result.status == "restored":
            st.caption("已恢复保存时的方案与风险。静态依赖和共现证据可在 Pick 重新核对。")
            return
        dependency = plan.dependency
        direct = dependency["by_repository"].values()
        groups = [item for evidence in direct for item in evidence.get("version_intersections", ())]
        groups.extend(dependency["shared_packages"])
        conflicts = sum(group["status"] == "conflict" for group in groups)
        pending = sum(group["status"] == "unconfirmed" for group in groups)
        st.caption(f"静态版本约束 · {conflicts} 组冲突 · {pending} 组待确认。实际安装结果需在目标环境中验证。")
        if conflicts:
            st.warning("已发现静态版本约束冲突。可返回 Pick 查看相关声明。")
        if any(evidence["status"] != "available" for evidence in direct):
            st.warning("部分仓库的直接依赖声明证据不足。安装前请核对仓库清单和目标环境。")


def _guide(template, selection, lessons, open_knowledge, focus):
    st.header(template["title"])
    st.caption(f"参考 SOP 来源 · 模板 {template['id']} · 版本 {template['version']} · "
               f"{template['review_status']} · {template['reviewed_on']}")
    st.caption("当前方案匹配此参考模板。")
    for condition in template["conditions"]:
        st.write(f"- {condition}")
    if run := template.get("sample_run"):
        st.markdown("**参考样例实测记录**")
        for field in ("environment", "releases", "result", "scope"):
            st.caption(run[field])
        try:
            bundle = sop_guide.sample_reproduction_bundle(template)
        except OSError:
            st.warning("样例复验包暂不可用。仍可查看以下步骤与示例。")
        else:
            st.download_button("下载样例复验包", data=bundle,
                               file_name=f"{template['id']}-{template['version']}.zip", mime="application/zip")
    from ui.my_projects_page import READ_ERRORS, directory
    from ui.project_activity_ui import toggle
    from services import saved_projects

    result, plan_id, questions = selection
    target = directory()
    record_id = None
    if target:
        plan = next(item for item in result.plans if item.plan_id == plan_id)
        record_id = plan_id if result.status == "restored" else saved_projects.record_key(
            saved_projects.payload(result, plan, questions))
        try:
            record = saved_projects.read(target, record_id)
            if record["version"] != saved_projects.VERSION or saved_projects.record_key(record["plan"]) != record_id:
                raise ValueError("方案版本或校验无效")
        except READ_ERRORS:
            record_id = None
    if not record_id:
        from ui.my_projects_page import render_save

        st.caption("保存当前方案后，可手动记录参考 SOP 步骤进度。")
        if result.status != "restored":
            plan = next(item for item in result.plans if item.plan_id == plan_id)
            render_save(result, plan, questions, key="build_save_plan")
    project_focus = st.session_state.get("project_step_focus")
    scope = [record_id, template["id"], template["version"]]
    if project_focus and (project_focus[:3] != scope or not any(
            step["id"] == project_focus[3] for step in template["steps"])):
        st.warning("记录的步骤不适用于当前模板，可继续查看当前参考 SOP。")
    if record_id:
        from services import project_activity

        pending = []
        completed = 0
        for step in template["steps"]:
            identity = [*scope, step["id"]]
            try:
                project_activity.read(project_activity.path_for(target, "practice", identity))
            except FileNotFoundError:
                pending.append(identity)
            except READ_ERRORS:
                continue
            else:
                completed += 1
        if completed and pending:
            def resume_step():
                st.session_state.pop("learn_build_focus", None)
                st.session_state["project_step_focus"] = pending[0]
                st.session_state["project_step_arriving"] = True

            st.button("打开下一未完成步骤", on_click=resume_step, type="primary")
    titles = {step["id"]: step["title"] for step in template["steps"]}
    directory_column, reader = st.columns([3, 8], gap="medium")
    directory_key = f"build_directory_{template['id']}"

    def choose_step(step_id):
        st.session_state[directory_key] = step_id
        st.session_state.pop("project_step_focus", None)
        st.session_state.pop("learn_build_focus", None)

    with directory_column, st.container(border=True, key="build_step_directory"):
        st.markdown("#### 实践步骤")
        for step in template["steps"]:
            st.button(step["title"], key=f"directory_{step['id']}", width="stretch",
                      on_click=choose_step, args=(step["id"],))
    directory_choice = st.session_state.get(directory_key)
    with reader, st.container(key="build_step_reader"):
        for number, step in enumerate(template["steps"], 1):
            focused = focus is not None and focus.attempt is None and focus.step_id == step["id"]
            focused = focused or project_focus == [*scope, step["id"]]
            in_directory = directory_choice == step["id"]
            focus_key = "build_project_target" if project_focus == [*scope, step["id"]] else "build_learn_target"
            with (st.container(key=focus_key) if focused else nullcontext()):
                panel = st.expander(f"{number}. {step['title']}", expanded=focused or in_directory or (directory_choice is None and number == 1))
            with panel:
                if focused:
                    st.caption("已定位到关联实践步骤。")
                st.markdown("**目标**")
                st.write(step["goal"])
                st.caption("所需技术 · " + "、".join(step["tools"]))
                if step["after"]:
                    st.caption("前置步骤 · " + "、".join(titles[key] for key in step["after"]))
                st.caption("适用条件 · " + step["applicability"])
                st.markdown("**操作**")
                st.markdown("\n".join(f"{index}. {item}" for index, item in enumerate(step["operations"], 1)))
                if example := step.get("example"):
                    st.markdown(f"**示例 · {example['file']}**")
                    st.caption(example["validation"])
                    st.code(example["code"], language=example["language"], wrap_lines=True)
                st.markdown("**预期结果**")
                st.write(step["expected"])
                st.markdown("**完成标准**")
                st.markdown("\n".join(f"- {item}" for item in step["acceptance"]))
                for note in step.get("notes", ()):
                    st.info(note)
                for key in step["sources"]:
                    source = template["sources"][key]
                    st.markdown(f"[{source['title']} · {source['version']}]({source['url']})")
                _knowledge_buttons(lessons, step["id"], selection, open_knowledge)
                if record_id:
                    toggle("practice", [*scope, step["id"]], step["title"], "标记步骤完成", "取消步骤完成")
                with st.container(horizontal=True):
                    if number > 1:
                        st.button("上一步", key=f"build_previous_{step['id']}", on_click=choose_step,
                                  args=(template["steps"][number - 2]["id"],))
                    if number < len(template["steps"]):
                        st.button("下一步", key=f"build_next_{step['id']}", on_click=choose_step,
                                  args=(template["steps"][number]["id"],))
    if not lessons:
        st.caption("当前模板暂无可用的 Learn 映射。各步骤附有可直接查阅的资料。")


def _cited_evidence(guide, step, template_steps, sources):
    source_ids = set()
    for key in step["evidence_ids"]:
        row = guide.evidence[key]
        st.text(f"{key} · {row['title']}")
        if row["kind"] in {"sop_reference", "sop_example"}:
            source_ids.update(template_steps[key.split(":", 1)[1]]["sources"])
        if row["kind"] in {"sample_mapped", "sample_support_only"}:
            st.text(f"{row['filter']} · {row['support_count']}/{row['transaction_count']} 个有效事务"
                    f" · 事务版本 {row['dataset_version']}")
            if row["kind"] == "sample_support_only":
                st.caption("归档规则的支持事务。与方案的完整技术映射待确认。")
    for key, source in sources.items():
        if key in source_ids:
            st.link_button(f"{source['title']} · {source['version']}", source["url"])


def _personalized(attempt, plan, lessons, open_knowledge, focus):
    guide = attempt.guide
    template = attempt.template or {}
    template_steps = {step["id"]: step for step in template.get("steps", ())}
    sources = template.get("sources", {})
    names = {match.candidate.repository_id: match.project["full_name"] for match in plan.assignments}
    titles = {step["id"]: step["title"] for step in guide.steps}

    st.header("个性化实践指南")
    st.text(f"模型 API · {guide.model or '服务未返回模型标识'}")
    st.caption("模型生成的操作、预期结果和完成标准待执行与验证。")
    st.subheader("项目目标")
    st.text(guide.objective)
    st.subheader("技术分工")
    for role, match in zip(attempt.result.roles, plan.assignments):
        pid = match.candidate.repository_id
        st.text(f"{role.role.feature} · {role.role.category} · {names[pid]} · 仓库 #{pid}")
    phases = {"preflight": "前置核查", "implementation": "实施步骤", "final": "最终验收"}
    current_phase = None
    for number, step in enumerate(guide.steps, 1):
        if step["phase"] != current_phase:
            current_phase = step["phase"]
            st.subheader(phases[current_phase])
            if current_phase == "preflight":
                st.info("请先核对发行物身份、可用版本、目标平台及依赖。"
                        "如需共同安装，请另行核实共同安装条件。图像、服务及其他运行结果由最终验收记录。")
        focused = focus is not None and focus.attempt is attempt and focus.step_id == step["id"]
        with (st.container(key="build_learn_target") if focused else nullcontext()):
            panel = st.expander(f"{number}. {step['title']}", expanded=focused or number == 1)
        with panel:
            if focused:
                st.caption("已定位到关联实践步骤。")
            st.markdown("**目标**")
            st.text(step["goal"])
            route = attempt.result.request.project_route
            for task in route:
                role_ref = task.role_id.replace("role-", "role:", 1)
                if role_ref in step["evidence_ids"]:
                    st.caption(f"项目路线 · {task.phase} / {task.title}")
            st.text("所需技术 · " + "、".join(f"{names[pid]} (#{pid})" for pid in step["repository_ids"]))
            if step["after"]:
                st.text("前置步骤 · " + "、".join(titles[key] for key in step["after"]))
            st.markdown("**操作**")
            st.text("\n".join(f"{index}. {item}" for index, item in enumerate(step["operations"], 1)))
            if example_step := _example_step_id(guide, step, template):
                reference = template_steps[example_step]
                example = reference["example"]
                st.markdown("**参考模板示例**")
                st.text(f"{example['file']} · {template['id']} / {template['version']}")
                st.text("适用条件 · " + reference["applicability"])
                st.text("模板验证状态 · " + example["validation"])
                st.code(example["code"], language=example["language"], wrap_lines=True)
                if (run := template.get("sample_run")) and reference["id"] in run["examples"]:
                    st.caption("仅此版本的引用样例已实测 · " + run["environment"] + " · " + run["releases"])
                    st.caption("完整操作、验收记录及下载入口见下方同版本参考 SOP。")
                _knowledge_buttons(lessons, example_step,
                                   (attempt.result, attempt.plan_id, attempt.questions), open_knowledge,
                                   attempt=attempt, guide_step_id=step["id"])
            else:
                st.caption("此步骤暂无可回查的知识映射，可先核对本步所列依据。")
            st.markdown("**预期结果**")
            st.text(step["expected"])
            st.markdown("**完成标准**")
            st.text("\n".join(f"• {item}" for item in step["acceptance"]))
            st.markdown("**依据**")
            _cited_evidence(guide, step, template_steps, sources)


def _local_environment(result, plan):
    st.write("核对运行环境和共享依赖，确认待处理的版本约束。")
    environment = result.request.environment
    configured = [value for value in (environment.target_python_version, environment.target_platform,
                                      environment.platform_machine, environment.implementation_name) if value]
    st.text("目标环境 · " + (" / ".join(configured) if configured else "待确认"))
    for package in plan.dependency.get("shared_packages", ()):
        if package["status"] != "compatible":
            st.text(f"共享依赖 · {package['package']} · {package['reason']}")


def _local_tool(plan, match):
    st.write("在目标环境中安装该工具，运行一个最小示例并检查输出。")
    pid = match.candidate.repository_id
    direct = plan.dependency["by_repository"].get(pid, {})
    st.caption(f"仓库 #{pid}")
    if match.function_phrase:
        st.caption(f"匹配依据 · 仓库简介包含「{match.function_phrase}」")
    if direct.get("status") == "available":
        rows = direct.get("declarations", ())
        st.caption(f"直接声明 · {len(rows)} 条")
        examples = [row for row in rows if row.get("applicability_status") != "not_applicable"][:3]
        if examples:
            with st.expander(f"查看 {match.project['full_name']} 的声明示例"):
                for row in examples:
                    declaration = row["declaration"]
                    st.text(" · ".join(str(value) for value in (
                        declaration.get("stored_package_name") or "包名待确认",
                        declaration.get("version_constraint") or "未声明版本约束",
                        declaration.get("source_file") or "来源文件未记录",
                        f"声明 #{row['dependency_id']}",
                    )))
        for group in direct.get("version_intersections", ()):
            if group["status"] != "compatible":
                st.text(f"{group['package_name']} · {group['reason']}")
    else:
        st.caption("直接声明证据不足，先核对仓库清单和安装说明。")


def _local_acceptance(result, plan):
    st.text(plan.cooperation)
    for task in result.request.project_route:
        st.text(f"{task.phase} · {task.title} · 预期产出 {task.output}")
    st.caption("先跑通每个角色的最小输入输出，再串联工具，记录实际版本和验证结果。")


def _local_sop_progress(steps, completed):
    from ui.my_projects_page import render_sop_progress

    total = sum(len(items) for _, _, _, items in steps)
    done = len(completed)
    render_sop_progress(done, total)
    return done == total


def _sop_item(label, step, index, completed):
    item = (step, index)
    key = f"build_sop_item_{step}_{index}"

    def update_completion():
        if st.session_state[key]:
            completed.add(item)
        else:
            completed.discard(item)

    return st.checkbox(label, value=item in completed, key=key, on_change=update_completion)


@st.dialog("实施 SOP", width="large", on_dismiss="rerun")
def _local_sop_dialog(result, steps, progress):
    current = progress["current"]
    completed = progress["completed"]
    total = len(steps)
    project_done = _local_sop_progress(steps, completed)
    if dataset := result.provenance.get("dataset_version"):
        st.caption(f"数据快照 · {dataset}")

    title, render, args, items = steps[current]
    st.caption(f"第 {current + 1} 步，共 {total} 步")
    st.subheader(title)
    render(*args)

    st.markdown("**本阶段自查**")
    stage_done = sum(_sop_item(label, current, index, completed) for index, label in enumerate(items))
    st.caption(f"本阶段已完成 {stage_done}/{len(items)} 项")

    if project_done:
        st.success("所有项目实施自查项已完成。")

    previous, next_step, close = st.columns(3)
    if previous.button("上一步", disabled=current == 0):
        progress["current"] -= 1
        st.rerun(scope="fragment")
    if next_step.button("下一步", disabled=current == total - 1 or stage_done < len(items), type="primary"):
        progress["current"] += 1
        st.rerun(scope="fragment")
    if close.button("关闭清单"):
        st.rerun()


def _dependency_graph(result, plan, open_stage):
    tools = {match.candidate.repository_id: match for match in plan.assignments if match is not None}
    if not tools:
        return
    names = {pid: match.project["full_name"] for pid, match in tools.items()}
    stages = [(role.role.feature, match.candidate.repository_id)
              for role, match in zip(result.roles, plan.assignments) if match is not None]
    with st.expander("工具与依赖关系图"):
        st.caption("箭头表示本地快照中的直接依赖声明。共享包名和版本诊断以当前方案的分析为准。")
        selected = st.selectbox("聚焦工具", tuple(tools), format_func=names.__getitem__, key="build_dependency_tool")
        lines = ["digraph {", "rankdir=LR;", 'node [fontname="sans-serif"];']
        for pid, name in names.items():
            fill = "#ded6ff" if pid == selected else "#f4f1ff"
            lines.append(f'r{pid} [label={json.dumps(name, ensure_ascii=False)}, shape=box, style=filled, fillcolor="{fill}"];')
        for edge in plan.dependency.get("mapped_package_edges", ()):
            source, target = edge["source_repository"], edge["target_repository"]
            lines.append(f'r{source} -> r{target} [label={json.dumps(edge["package"], ensure_ascii=False)}];')

        direct = plan.dependency.get("by_repository", {}).get(selected, {})
        packages = {}
        for row in direct.get("declarations", ()):
            if row.get("applicability_status") == "not_applicable":
                continue
            declaration = row["declaration"]
            name = declaration.get("canonical_package_name") or declaration.get("stored_package_name")
            if name:
                packages.setdefault(name, []).append(row)
        shared = {}
        for entry in plan.dependency.get("shared_packages", ()):
            if any(pid == selected for pid, _, _ in entry["references"]):
                shared.setdefault(entry["package"], []).append(entry)
        if packages:
            package = st.selectbox("查看直接依赖", tuple(sorted(packages)), key="build_dependency_package")
            diagnostics = shared.get(package, ())
            pending = any(entry["status"] != "compatible" for entry in diagnostics)
            color = "#ffe9bf" if pending else "#e8edf7"
            label = package + (" · 待核对" if pending else "")
            lines.append(f'p [label={json.dumps(label, ensure_ascii=False)}, style=filled, fillcolor="{color}"];')
            owners = {pid for entry in diagnostics for pid, _, _ in entry["references"]}
            for pid in sorted((owners & names.keys()) | {selected}):
                lines.append(f"r{pid} -> p;")
        st.graphviz_chart("\n".join([*lines, "}"]), width="stretch")
        if packages:
            for row in packages[package]:
                declaration = row["declaration"]
                version = declaration.get("version_constraint") or "未声明版本约束"
                source = declaration.get("source_file") or "来源文件未记录"
                st.text(f"{version} · {source} · 声明 #{row['dependency_id']}")
            for entry in diagnostics:
                st.text(f"共享依赖 · {entry['reason']}")
        else:
            st.caption("当前工具暂无适用的直接依赖声明可展示。")
        for index, (feature, pid) in enumerate(stages, 1):
            if pid == selected:
                st.button(f"打开验证步骤 · {feature}", key=f"build_graph_stage_{index}",
                          on_click=open_stage, args=(index,))


def _local_checklist(result, plan, missing=()):
    from ui.my_projects_page import project_sop_progress, render_sop_route, sop_progress_key

    environment_checks = (
        "记录目标操作系统、架构和运行时版本",
        "准备独立环境，确认包管理器和安装权限",
        "核对依赖版本约束及适用的环境条件",
        "确认共享依赖的冲突已处理，待确认项已有结论",
    )
    tool_checks = (
        "核对仓库安装说明并选定要使用的版本",
        "在目标环境安装工具并记录实际版本",
        "准备最小输入和对应的预期输出",
        "运行最小示例并核对输出",
        "记录验证命令、结果及问题处理方式",
    )
    acceptance_checks = (
        "串联工具，确认接口参数和数据格式一致",
        "跑通一条代表性的端到端业务流程",
        "验证空输入、异常输入或依赖失败时的行为",
        "保存复现步骤、实际版本和验收结果",
    )
    steps = [("核对环境和依赖", _local_environment, (result, plan), environment_checks)]
    steps.extend(
        (f"验证 {role.role.feature} · {match.project['full_name']}", _local_tool, (plan, match), tool_checks)
        for role, match in zip(result.roles, plan.assignments) if match is not None
    )
    for index in missing:
        feature = result.roles[index].role.feature
        steps.append((f"补齐 {feature}", _render_gap_tasks, (result, (index,)), (
            "准备示例输入并写下预期产出",
            "独立实现功能并用示例数据验证",
            "接入项目流程，检查异常行为和所需访问条件",
        )))
    route_checks = tuple(
        f"核对「{task.title}」的预期产出 · {task.output}"
        for task in result.request.project_route if task.output
    )
    steps.append(("联调并按预期产出验收", _local_acceptance, (result, plan),
                  acceptance_checks[:3] + route_checks + acceptance_checks[3:]))
    labels = tuple((title, items) for title, _, _, items in steps)

    project_key = sop_progress_key(result, plan.plan_id)
    progress = project_sop_progress(project_key)
    if progress is None or progress["labels"] != labels:
        progress = {
            "labels": labels, "current": 0, "completed": set(),
            "total": sum(len(items) for _, items in labels),
        }
        st.session_state["build_sop_projects"][project_key] = progress

    with st.container(border=True, key="build_local_checklist"):
        st.subheader("实施 SOP")
        project_done = _local_sop_progress(steps, progress["completed"])
        label = "查看实施 SOP" if project_done else (
            "继续实施 SOP" if progress["completed"] else "开始实施 SOP"
        )
        def open_stage(index):
            st.session_state["build_sop_open_stage"] = (project_key, index)

        st.button(label, key="build_open_local_sop", icon=":material/checklist:",
                  on_click=open_stage, args=(progress["current"],))
        render_sop_route(progress, "build", open_stage)
        _dependency_graph(result, plan, open_stage)
        requested = st.session_state.pop("build_sop_open_stage", None)
        if requested and requested[0] == project_key and 0 <= requested[1] < len(steps):
            progress["current"] = requested[1]
            _local_sop_dialog(result, steps, progress)


def _render_gap_tasks(result, missing):
    st.subheader("补齐步骤")
    st.caption("可以先用示例数据开发。需要真实数据或第三方服务的功能，在取得授权和访问权限后再验收。")
    route = result.request.project_route
    for index in missing:
        role = result.roles[index].role
        task = route[index] if index < len(route) else None
        feature = role.feature
        with st.container(border=True):
            st.markdown(f"**{feature}**")
            if task and task.output:
                st.write(f"交付目标 · {task.output}")
            if "驿站" in feature and "接入" in feature:
                steps = (
                    "准备一份两家快递公司的示例网点表，包含公司、网点编号、名称和地址。",
                    "把两份数据读成统一格式，用公司和网点编号去重。上线前向数据提供方确认访问权限和更新方式。",
                    "搜索一个已知网点，核对名称和地址。再用重复记录验证结果只出现一次。",
                )
            elif "地理编码" in feature:
                steps = (
                    "先用一份示例地址和对应经纬度跑通流程。",
                    "实现一个接收地址并返回经纬度的接口。接入真实服务前确认访问权限，并处理查不到的地址。",
                    "验证一个已知地址返回预期坐标，并验证无法识别的地址会提示用户修改输入。",
                )
            else:
                steps = (
                    f"为「{feature}」准备一条代表性的示例输入和预期结果。",
                    f"先把「{feature}」做成一个独立函数或接口，用示例数据跑通，再接到项目流程。",
                    "验证正常输入能得到预期结果，并检查空输入或服务失败时页面能给出提示。",
                )
            for number, step in enumerate(steps, 1):
                st.write(f"{number}. {step}")


def _generate_for_selection(result, plan, questions, template, lessons, open_knowledge, focus):
    state = st.session_state
    attempt = state.get(BUILD_GUIDE_KEY)
    if attempt and (not attempt.matches(result, plan.plan_id, questions) or attempt.template != template):
        state.pop(BUILD_GUIDE_KEY, None)
        attempt = None
    retry = bool(attempt and not attempt.guide)
    if attempt and attempt.elapsed_seconds is not None:
        st.caption(f"上次生成与校验耗时 {attempt.elapsed_seconds:.1f} 秒")
    if retry:
        st.error(attempt.error or "上次生成已中断，可点击重试。")
    if attempt and attempt.guide:
        _personalized(attempt, plan, lessons, open_knowledge, focus)
    else:
        if not deepseek.is_configured():
            st.caption("生成个性化指南前，请先在侧栏的模型 API 设置中配置服务。")
        else:
            st.caption("发起生成时，需求描述、已确认条件和所选方案的必要证据将发送给模型 API。")
        if st.button("重试生成实践指南" if retry else "生成实践指南", key="build_generate_guide", type="secondary" if template else "primary"):
            pending = _GuideAttempt(result, plan.plan_id, questions, template)
            state[BUILD_GUIDE_KEY] = pending
            started = perf_counter()
            with st.spinner("模型 API 正在生成实践指南…", show_time=True):
                try:
                    generated = personalized_guide.generate(result, plan, questions, template)
                    finished = replace(pending, guide=generated)
                except personalized_guide.GuideError as error:
                    finished = replace(pending, error=str(error))
            finished = replace(finished, elapsed_seconds=perf_counter() - started)
            # Recheck Pick after the network call, including its snapshot fingerprint.
            if pending.matches(*read_build_selection()) and state.get(BUILD_GUIDE_KEY) is pending:
                state[BUILD_GUIDE_KEY] = finished
            st.rerun()


def render_build(result, plan_id, questions, *, back_to_pick, open_knowledge, open_project_knowledge, open_settings=None):
    from ui.my_projects_page import autosave_build

    with st.container(key="build_page"):
        st.markdown("""
        <style>
        .st-key-build_page [data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
        .st-key-build_page [data-testid="stCaptionContainer"] {overflow-wrap: anywhere;}
        </style>
        """, unsafe_allow_html=True)
        st.title("实践指南")
        if open_settings:
            st.button("模型 API 设置", key="build_open_settings", icon=":material/tune:", on_click=open_settings)
        project_heading("实践指南")
        guide = sop_guide.generate_guide(result, plan_id)
        missing = ()
        if guide.status == "coverage_gap":
            missing = tuple(i for i, role in enumerate(result.roles)
                            if (guide.plan.assignments[i] is None if guide.plan else role.status != "supported"))
        repair = (result.request.request_id, missing) if missing else None
        st.button("返回 Pick", key="build_back_to_pick", on_click=back_to_pick, args=(repair,))
        selection = (result, plan_id, questions)
        lessons, diagnostics = learn_catalog.load_catalog() if guide.template else ({}, ())
        focus = st.session_state.get("learn_build_focus")
        arriving = st.session_state.pop("learn_build_arriving", False)
        if focus and not focus.available(selection, guide.template, lessons.get(focus.lesson_id)):
            st.warning("原实践步骤已不可用。可查看当前 Build 或返回 Pick。")
            st.session_state.pop("learn_build_focus", None)
            focus = None
        if guide.status in {"no_selection", "coverage_gap"}:
            st.session_state.pop(BUILD_GUIDE_KEY, None)
        if guide.status == "no_selection":
            st.info("当前没有有效的已选方案。请返回 Pick 生成并选择技术方案。")
            return
        if guide.status == "coverage_gap":
            if st.session_state.get(BUILD_REPAIR_KEY) == (result.request.request_id, plan_id):
                autosave_build(result, guide.plan, questions, repair=True)
                st.info("已生成实施路线。按补齐步骤完成剩余功能，再和已有工具一起验证。")
                if guide.plan:
                    _summary(result, guide.plan, questions)
                _render_gap_tasks(result, missing)
                if guide.plan:
                    _local_checklist(result, guide.plan, missing)
                st.button("打开当前项目的知识", on_click=open_project_knowledge)
                return
            st.warning("当前方案存在覆盖缺口，补齐下列角色后即可继续实践。")
            st.subheader("还缺哪些组件")
            for index in missing:
                role = result.roles[index]
                with st.container(border=True):
                    st.write(f"**{role.role.feature}** · {role.role.category}")
                    st.caption(f"当前检索词 · {role.role.search_text}")
                    if role.status == "supported":
                        st.write("这个角色已有候选，但当前方案没有为它分配项目。可先比较其他方案。")
                    else:
                        st.write(role.reason)
                    if role.matches:
                        names = [match.candidate.full_name for match in role.matches[:3]]
                        st.caption("已找到的候选 · " + "、".join(names))
            st.caption("Pick 会自动找替代工具。如果还有缺项，会为这些功能生成补齐步骤。")
            st.button("帮我补齐缺失功能", type="primary", on_click=back_to_pick, args=(repair,))
            with st.expander("查看当前方案与目标"):
                _summary(result, guide.plan, questions)
            return
        autosave_build(result, guide.plan, questions)
        _summary(result, guide.plan, questions)
        _local_checklist(result, guide.plan)
        st.button("打开当前项目的知识", on_click=open_project_knowledge)
        if result.status == "restored":
            st.caption("已恢复方案和可验证的参考步骤。可返回 Pick 重新确认路线，或在这里生成新的个性化指南。")
        if guide.status == "no_template":
            st.info("当前组合、角色或目标条件暂无适用的 SOP 模板。可以返回 Pick 比较其他组合，或在模型 API 可用时生成个性化指南。")
        elif guide.status == "template_error":
            st.error("实践指南模板加载失败。可重新进入 Build 重试。")
        mapped = tuple(lesson for lesson in lessons.values()
                       if lesson.practice and lesson.practice.template == guide.template)
        if diagnostics or any(lesson.gaps for lesson in lessons.values()):
            st.caption("部分 Learn 内容或映射暂不可用。可在 Learn 查看具体缺口。")
        if guide.template:
            def open_reference():
                st.session_state["build_reference_arriving"] = True

            st.button("查看参考指南", on_click=open_reference, type="primary")
        st.caption("进度绑定已保存方案的参考 SOP 步骤。")
        _generate_for_selection(result, guide.plan, questions, guide.template, mapped, open_knowledge, focus)
        if guide.template:
            with st.container(key="build_reference"):
                _guide(guide.template, selection, mapped, open_knowledge, focus)
        if st.session_state.pop("build_reference_arriving", False):
            st.html("""<script>
                requestAnimationFrame(() => requestAnimationFrame(() => {
                    document.querySelector(".st-key-build_reference")?.scrollIntoView({block: "start"});
                }));
                </script>""", unsafe_allow_javascript=True)
        project_arriving = st.session_state.pop("project_step_arriving", False)
        if (focus and arriving) or project_arriving:
            st.html("""<script>
                requestAnimationFrame(() => requestAnimationFrame(() => {
                    document.querySelector(".st-key-build_learn_target, .st-key-build_project_target")?.scrollIntoView({block: "start"});
                }));
                </script>""", unsafe_allow_javascript=True)
