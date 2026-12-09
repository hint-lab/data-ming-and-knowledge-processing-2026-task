"""Components for explicit plan saving and recovery."""

import sqlite3

import streamlit as st

from services import saved_projects


READ_ERRORS = (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError, sqlite3.Error)


def directory():
    return saved_projects.local_directory(st.get_option("server.address"))


def storage_caption():
    import os

    mode = "隔离验收存储" if os.environ.get("OPENPICK_ACCEPTANCE_PROJECTS") else "本地记录存储"
    st.caption(f"{mode} · 本机单用户")


def open_activity(kind, identity):
    st.session_state.pop("project_record_focus", None)
    st.session_state["project_activity_focus"] = (kind, identity)
    st.session_state["openpick_navigation"] = "我的项目 My Projects"


def open_record(record_id):
    st.session_state.pop("project_activity_focus", None)
    st.session_state["project_record_focus"] = record_id
    st.session_state["openpick_navigation"] = "我的项目 My Projects"


def autosave_build(result, plan, questions, *, repair=False):
    if result.status == "restored":
        return
    state = st.session_state
    plan_id = plan.plan_id if plan else None
    identity = (result.request.request_id, plan_id)
    target = directory()
    saved_identity, saved_target, saved_id = state.get("build_saved_project", (None, None, None))
    if (saved_identity, saved_target) == (identity, target):
        st.success("已保存到「我的项目」")
        st.button("在我的项目中查看", on_click=open_record, args=(saved_id,))
        return
    pending = state.setdefault("build_session_projects", {})
    pending[identity] = (result, plan_id, questions)
    if target is None or not result.provenance:
        st.caption("已加入「我的项目」，可在本次会话中重新打开。")
        return
    try:
        data = saved_projects.payload(result, plan, questions, repair=repair)
        record_id = saved_projects.save(target, data)
    except READ_ERRORS:
        st.warning("本机保存失败，方案仍可在本次会话的「我的项目」中打开。")
        return
    pending.pop(identity, None)
    state["build_saved_project"] = (identity, target, record_id)
    state["project_saved_notice"] = (target, record_id)
    if project := state.get("current_project"):
        state["project_saved_selection"] = (project.id, plan_id)
    st.success("已保存到「我的项目」")
    st.button("在我的项目中查看", on_click=open_record, args=(record_id,))


def sop_progress_key(result, plan_id):
    state = st.session_state
    identity = (result.request.request_id, plan_id)
    if restored := state.get("project_restored_sop"):
        if restored[0] is result and restored[1] == plan_id and restored[2] == directory():
            return restored[2], restored[3]
    saved_identity, target, record_id = state.get("build_saved_project", (None, None, None))
    if saved_identity == identity and target == directory():
        return target, record_id
    return None, identity


def project_sop_progress(key):
    state = st.session_state
    projects = state.setdefault("build_sop_projects", {})
    previous = state.get("build_sop_progress")
    if previous and key == sop_progress_key(previous["result"], previous["plan_id"]):
        projects.setdefault(key, {
            **previous, "total": sum(len(items) for _, items in previous["labels"]),
        })
        state.pop("build_sop_progress")
    return projects.get(key)


def render_sop_progress(done, total):
    fraction = done / total if total else 0
    detail = f"（{done}/{total} 项自查）" if total else "（待开始）"
    st.progress(fraction, text=f"项目实施总进度 · {fraction:.0%}{detail}")


def render_sop_route(progress, key, open_stage):
    with st.expander("项目路线图"):
        next_stage = next((index for index, (_, items) in enumerate(progress["labels"])
                           if any((index, item) not in progress["completed"] for item in range(len(items)))), None)
        if next_stage is not None:
            st.button("继续下一项", key=f"sop_route_next_{key}", type="primary",
                      on_click=open_stage, args=(next_stage,))
        for index, (title, items) in enumerate(progress["labels"]):
            done = sum((index, item) in progress["completed"] for item in range(len(items)))
            status = "已完成" if done == len(items) else "进行中" if done else "待开始"
            st.button(f"{index + 1}. {title} · {status} · {done}/{len(items)}",
                      key=f"sop_route_{key}_{index}", on_click=open_stage, args=(index,),
                      width="stretch")


def _project_sop_progress(key):
    progress = project_sop_progress(key)
    if progress:
        render_sop_progress(len(progress["completed"]), progress["total"])
    else:
        render_sop_progress(0, 0)


def _session_projects(install, navigate):
    for identity, selection in st.session_state.get("build_session_projects", {}).items():
        def reopen(selection=selection):
            install(selection)
            navigate("实践指南 Build")

        st.write(selection[0].request.goal)
        st.caption("本次会话")
        _project_sop_progress((None, identity))
        st.button("打开实施清单", key=f"session_project_{identity}", on_click=reopen)
        if progress := project_sop_progress((None, identity)):
            def open_stage(index, identity=identity, reopen=reopen):
                st.session_state["build_sop_open_stage"] = ((None, identity), index)
                reopen()

            render_sop_route(progress, identity, open_stage)


def render_save(result, plan, questions, *, key="pick_save_plan"):
    target = directory()
    if target is None:
        st.caption("启用本机记录存储后可以保存方案。")
        return
    if result.status == "restored" or not result.provenance or not result.roles:
        return
    if any(match is None for match in plan.assignments):
        st.caption("补齐所有方案角色后即可保存。")
        return
    storage_caption()
    payload = saved_projects.payload(result, plan, questions)
    record_id = saved_projects.record_key(payload)
    if st.button("保存方案", key=key):
        try:
            record_id = saved_projects.save(target, payload)
        except READ_ERRORS:
            st.error("方案保存失败。当前选择已保留，可重试。")
        else:
            st.session_state["project_saved_notice"] = (target, record_id)
            if project := st.session_state.get("current_project"):
                st.session_state["project_saved_selection"] = (project.id, plan.plan_id)
    if st.session_state.get("project_saved_notice") == (target, record_id):
        st.success(f"方案已保存 · {record_id}")
        st.button("查看已保存方案", key=f"{key}_view", on_click=open_record, args=(record_id,))


def _recover(target, record_id, install, navigate, focus=None, sop_stage=None):
    try:
        if target != directory():
            raise ValueError("存储已关闭。")
        selection = saved_projects.restore(saved_projects.read(target, record_id))
    except READ_ERRORS:
        st.session_state["project_restore_error"] = record_id
    else:
        st.session_state.pop("project_restore_error", None)
        install(selection)
        st.session_state["project_restored_sop"] = (selection[0], selection[1], target, record_id)
        if sop_stage is not None:
            st.session_state["build_sop_open_stage"] = ((target, record_id), sop_stage)
        st.session_state["project_step_focus"] = focus
        st.session_state["project_step_arriving"] = bool(focus)
        navigate("实践指南 Build")


def render_projects(install, has_selection, navigate):
    st.title("我的项目")
    target = directory()
    if target is None:
        st.info("当前可以在本次会话中查看项目。")
        st.button("前往 Pick", on_click=navigate, args=("智能选型 Pick",))
        plans_tab, *other_tabs = st.tabs(["已保存方案", "实践进度", "项目收藏", "知识收藏", "学习记录"])
        with plans_tab:
            _session_projects(install, navigate)
        for tab in other_tabs:
            with tab:
                st.caption("启用本地存储后可查看此类记录。")
        return
    storage_caption()
    st.caption("打开项目可以继续查看已保存的路线和实施清单。")
    focus = st.session_state.get("project_record_focus")
    try:
        paths = sorted(target.iterdir()) if target.exists() else []
        records = [path.stem for path in paths if path.suffix == ".json"]
    except OSError:
        st.error("无法读取方案目录。")
        _session_projects(install, navigate)
        return
    activity_labels = {"practice": "实践进度", "repository": "项目收藏",
                       "knowledge": "知识收藏", "learning": "学习记录"}
    activity_focus = st.session_state.get("project_activity_focus")
    default_tab = activity_labels.get(activity_focus[0], "已保存方案") if activity_focus else "已保存方案"
    plans_tab, practice_tab, repositories_tab, knowledge_tab, learning_tab = st.tabs(
        ["已保存方案", *activity_labels.values()], default=default_tab)
    with plans_tab:
        _session_projects(install, navigate)
        if not records and not st.session_state.get("build_session_projects"):
            st.info("暂无已保存方案。")
        if focus and focus not in records:
            st.warning("指定方案记录已不可用，可查看其他记录或重新选型。")
            st.button("前往 Pick", on_click=navigate, args=("智能选型 Pick",))
        for record_id in sorted(records, key=lambda record_id: record_id != focus):
            try:
                record = saved_projects.read(target, record_id)
            except READ_ERRORS:
                st.warning(f"有一条方案记录无法读取或归属无效 · {record_id}")
                continue
            value = record.get("plan")
            if not isinstance(value, dict):
                value = {}
            goal = value.get("goal")
            st.subheader(goal if isinstance(goal, str) and goal else "已保存方案")
            _project_sop_progress((target, record_id))
            for field in (value.get("summary"), record.get("saved_at")):
                if isinstance(field, str):
                    st.text(field)
            provenance = value.get("provenance")
            if isinstance(provenance, dict) and isinstance(provenance.get("dataset_version"), str):
                st.text(f"数据版本 · {provenance['dataset_version']}")
            rows = value.get("roles")
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        tool = f"{row.get('name', '')} · #{row['repository_id']}" if row.get("repository_id") else "待实施"
                        st.text(f"{row.get('category', '')} · {row.get('feature', '')} · {tool}")
            error = None
            try:
                saved_projects.restore(record)
            except ValueError as exc:
                error = str(exc) if str(exc).endswith("。") else "记录内容无法解释。"
            except READ_ERRORS:
                error = "记录内容或只读快照无法读取。"
            st.text(error or "可恢复")
            with st.expander("方案详情", expanded=record_id == focus):
                st.text(f"记录 ID · {record_id}")
                for label, key in (("已确认目标", "goal"), ("依赖场景", "scenario"),
                                   ("目标环境", "environment"), ("可选功能组", "optional_groups"),
                                   ("方案风险", "risks"), ("待确认事项", "questions"),
                                   ("用户约束", "constraints"), ("技术偏好", "preferences")):
                    if key in value:
                        st.text(f"{label} · {value[key]}")
                if st.session_state.get("project_restore_error") == record_id:
                    st.error("恢复失败。当前选择已保留。")
            if error:
                st.button("返回 Pick 重新选型", key=f"reselect_{record_id}",
                          on_click=navigate, args=("智能选型 Pick",))
                continue
            if progress := project_sop_progress((target, record_id)):
                def open_stage(index, record_id=record_id):
                    _recover(target, record_id, install, navigate, sop_stage=index)

                render_sop_route(progress, record_id, open_stage)
            if has_selection:
                st.caption("恢复会切换当前选择。")
            st.button("恢复并打开 Build", key=f"restore_{record_id}", type="primary",
                      on_click=_recover, args=(target, record_id, install, navigate))
    _activities(target, install, navigate, {"practice": practice_tab, "repository": repositories_tab,
                                            "knowledge": knowledge_tab, "learning": learning_tab})


def _activities(target, install, navigate, tabs):
    from database.explore_repository import open_snapshot, read_project
    from ui.explore_page import open_project
    from ui.learn_page import open_detail
    from services import learn_catalog, project_activity

    groups = {"repository": [], "knowledge": [], "learning": [], "practice": []}
    try:
        if not target.is_dir():
            raise OSError("存储目录不可用")
        for path in sorted((target / "activity").glob("*.json")):
            try:
                row = project_activity.read(path)
                groups[row["kind"]].append(row)
            except READ_ERRORS:
                st.warning(f"个人记录无法读取 · {path.stem}")
    except OSError:
        st.warning("个人记录目录不可用。")
    lessons = learn_catalog.load_catalog()[0] if groups["knowledge"] or groups["learning"] else {}
    focus = st.session_state.get("project_activity_focus")
    for kind, label in (("repository", "项目收藏"), ("knowledge", "知识收藏"),
                        ("learning", "学习记录"), ("practice", "实践进度")):
        with tabs[kind]:
            if not groups[kind]:
                st.caption(f"暂无{label}。")
            for row in sorted(groups[kind], key=lambda item: (bool(focus == (kind, item["identity"][0])), item["time"]), reverse=True):
                identity = row["identity"]
                key = project_activity.path_for(target, kind, identity).stem
                st.text(f"{row['title']} · {row['time']}")
                if focus == (kind, identity[0]):
                    st.caption("已定位到当前记录。")
                if kind == "practice":
                    record_id, template, version, step = identity
                    st.caption(f"已手动标记完成 · {template} / {version} / {step}")
                    st.text(f"方案记录 · {record_id}")
                    st.button("恢复方案并继续步骤", key=key,
                              on_click=_recover, args=(target, record_id, install, navigate, identity))
                    if st.session_state.get("project_restore_error") == record_id:
                        st.error("恢复失败。当前选择已保留。")
                        st.button("返回 Pick 重新选型", key=f"{key}_retry_pick", on_click=navigate,
                                  args=("智能选型 Pick",))
                elif kind == "repository":
                    repository_id = identity[0]
                    try:
                        with open_snapshot() as db:
                            detail = read_project(db, repository_id)
                    except READ_ERRORS:
                        detail = None
                    if detail:
                        st.button("打开 Explore 项目详情", key=key, on_click=open_project,
                                  args=(repository_id, "我的项目 My Projects"))
                    else:
                        st.warning(f"仓库 #{repository_id} 暂无法回查，收藏仍可查看。")
                        st.button("浏览 Explore", key=key, on_click=navigate, args=("技术探索 Explore",))
                elif identity[0] in lessons:
                    st.button("打开 Learn 知识详情", key=key, on_click=open_detail,
                              args=(identity[0], "我的项目 My Projects"))
                else:
                    st.warning(f"知识点 {identity[0]} 暂不可用，记录仍可查看。")
                    st.button("浏览 Learn", key=key, on_click=navigate, args=("知识学习 Learn",))
