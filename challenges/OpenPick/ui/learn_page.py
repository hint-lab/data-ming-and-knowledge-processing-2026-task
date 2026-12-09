"""Browse knowledge independently and navigate to the current practice steps."""

import streamlit as st

from ui.build_page import StepLocation, _example_step_id
from ui.project_context import project_heading
from ui.pick_page import BUILD_GUIDE_KEY, read_build_selection
from services import learn_catalog, sop_guide


def reset_navigation():
    for key in ("learn_detail", "learn_origin", "learn_source", "learn_build_focus", "learn_build_arriving"):
        st.session_state.pop(key, None)


def open_detail(lesson_id, source):
    reset_navigation()
    st.session_state["learn_detail"] = lesson_id
    st.session_state["learn_source"] = source
    st.session_state["openpick_navigation"] = "知识学习 Learn"


def project_knowledge(repository_id, source, key):
    lessons, _ = learn_catalog.load_catalog()
    matches = [lesson for lesson in lessons.values()
               if any(project["repository_id"] == repository_id for project in lesson.projects)]
    if not matches:
        st.caption("当前知识库暂无此仓库的已核对映射。")
    for lesson in matches:
        st.button(f"查看知识 · {lesson.content['title']}", key=f"{key}_{lesson.id}",
                  on_click=open_detail, args=(lesson.id, source))


def open_from_build(location):
    reset_navigation()
    st.session_state["learn_detail"] = location.lesson_id
    st.session_state["learn_origin"] = location


def _go_to_build(location, navigate):
    reset_navigation()
    st.session_state.pop("project_step_focus", None)
    st.session_state["learn_build_focus"] = location
    st.session_state["learn_build_arriving"] = True
    navigate("实践指南 Build")


def _leave(navigate, page):
    reset_navigation()
    navigate(page)


def _browse(lessons):
    revision = st.session_state.get("learn_filter_revision", 0)

    def clear_filters():
        # Replace the widgets so a later browser event cannot resubmit their old values.
        st.session_state["learn_filter_revision"] = revision + 1

    query = st.text_input("检索知识点", placeholder="输入标题、技术名或关键词", key=f"learn_query_{revision}")
    topic_field, level_field = st.columns(2)
    topics = sorted({lesson.content["topic"] for lesson in lessons.values()})
    levels = sorted({lesson.content["difficulty"] for lesson in lessons.values()})
    topic = topic_field.selectbox("主题", [None, *topics], format_func=lambda value: value or "全部主题",
                                  key=f"learn_topic_{revision}")
    level = level_field.selectbox("难度", [None, *levels], format_func=lambda value: value or "全部难度",
                                  key=f"learn_difficulty_{revision}")
    if query or topic or level:
        st.button("清除检索条件", on_click=clear_filters)
    matches = list(learn_catalog.search(lessons, query, topic, level))
    if not matches:
        st.info("没有符合当前检索条件的知识点。" if lessons else "当前没有可浏览的知识点。")
    for lesson in matches:
        row = lesson.content
        with st.container(border=True):
            st.subheader(row["title"])
            st.caption(" · ".join((row["topic"], row["difficulty"], *row["technologies"])))
            st.write(row["objectives"][0])
            st.button("查看详情", key=f"learn_detail_{lesson.id}", help=row["title"],
                      on_click=lambda lesson_id=lesson.id: st.session_state.update(learn_detail=lesson_id))


def _detail(lesson, guide, selection, origin, navigate):
    from ui.project_activity_ui import toggle

    row = lesson.content
    toggle("knowledge", [lesson.id], row["title"], "收藏知识点", "取消知识收藏")
    toggle("learning", [lesson.id], row["title"], "记录已学习", "撤销学习记录")
    st.header(row["title"])
    st.caption(" · ".join((row["topic"], row["difficulty"], *row["technologies"])))
    st.subheader("适用条件")
    st.write(row["conditions"])
    for field, title in learn_catalog.CONTENT_SECTIONS.items():
        st.subheader(title)
        for item in row[field]:
            st.markdown(f"- {item}")
        if field == "prerequisites":
            example = row["example"]
            st.subheader("可复核示例")
            st.write(example["description"])
            st.code(example["code"], language=example["language"])
            st.caption(example["expected"])
    st.subheader("相关项目")
    for project in lesson.projects:
        st.markdown(f"[{project['full_name']}]({project['html_url']}) · 仓库 #{project['repository_id']}")
    for gap in lesson.gaps:
        st.warning(gap)

    if practice := lesson.practice:
        st.subheader("关联实践步骤")
        st.write(practice.step["title"])
        st.caption(f"模板 {practice.template['id']} · 版本 {practice.template['version']} · 步骤 {practice.step['id']}")
        st.write(practice.purpose)
        st.write(practice.step["applicability"])
        for condition in practice.template["conditions"]:
            st.caption(condition)
        if origin is None:
            if practice.matches(guide.template, practice.step["id"]):
                location = StepLocation(selection, lesson.id, practice, practice.step["id"])
                st.button("打开 Build 对应步骤", on_click=_go_to_build, args=(location, navigate))
            else:
                st.info("当前没有匹配且有效的已选方案。可先查看此步骤说明，再前往 Pick 选型。")
                st.button("前往 Pick", on_click=_leave, args=(navigate, "智能选型 Pick"))

    st.subheader("进一步阅读")
    for source in row["sources"]:
        st.markdown(f"[{source['title']}]({source['url']}) · {source['version']} · 核对于 {source['checked_on']}")
        st.caption(source["purpose"])
    st.subheader("任务 6 案例观察")
    if not any(gap.startswith("案例来源缺口") for gap in lesson.gaps):
        st.write(row["case_observation"])
    for title, path in lesson.artifacts:
        try:
            data = path.read_bytes()
        except OSError:
            st.warning(f"案例来源缺口 · 无法读取 {path.name}。")
        else:
            st.download_button(f"下载留档 · {title}", data, file_name=path.name,
                               key=f"learn_artifact_{path.name}", on_click="ignore")
    st.caption(f"内容作者核对 · {row['author_checked_on']} ｜ 负责人签收 · {row['owner_signoff']}")


def _project_knowledge(lessons, navigate):
    selection = read_build_selection()
    guide = sop_guide.generate_guide(*selection[:2])
    project_heading("项目知识")
    if guide.status in {"no_selection", "coverage_gap"}:
        st.info("先在 Pick 确定技术方案，再按实践步骤查看项目知识。")
        st.button("前往 Pick", on_click=navigate, args=("智能选型 Pick",))
        return
    template = guide.template
    attempt = st.session_state.get(BUILD_GUIDE_KEY)
    personal = attempt and attempt.guide and attempt.matches(*selection) and attempt.template == template
    mapped = False
    for lesson in lessons.values():
        practice = lesson.practice
        if not practice or not practice.matches(template, practice.step["id"]):
            continue
        mapped = True
        step_id = practice.step["id"]
        st.subheader(lesson.content["title"])
        st.caption(practice.purpose)
        st.button("阅读知识", key=f"project_lesson_{lesson.id}", on_click=open_detail,
                  args=(lesson.id, "知识学习 Learn"))
        location = StepLocation(selection, lesson.id, practice, step_id)
        st.button(f"打开参考步骤 · {practice.step['title']}", key=f"project_step_{lesson.id}",
                  on_click=_go_to_build, args=(location, navigate))
        if personal:
            for step in attempt.guide.steps:
                if _example_step_id(attempt.guide, step, template) == step_id:
                    personal_location = StepLocation(selection, lesson.id, practice, step["id"], attempt)
                    st.button(f"打开个性化步骤 · {step['title']}", key=f"project_{lesson.id}_{step['id']}",
                              on_click=_go_to_build, args=(personal_location, navigate))
    if not mapped:
        st.info("当前方案暂无可验证的步骤与知识映射。可以独立检索知识，或回 Build 查看参考资料。")
        st.button("返回 Build", on_click=navigate, args=("实践指南 Build",))


def render_learn(navigate):
    st.title("知识学习 Learn")
    lessons, diagnostics = learn_catalog.load_catalog()
    for error in diagnostics:
        st.warning(error)
    detail = st.session_state.get("learn_detail")
    if detail is None:
        if st.session_state.get("current_project"):
            view = st.radio("学习范围", ("当前项目的知识", "独立浏览与检索"), horizontal=True,
                            key="learn_scope")
            if view == "当前项目的知识":
                _project_knowledge(lessons, navigate)
                return
        _browse(lessons)
        return

    st.button("返回知识列表", on_click=reset_navigation)
    if (source := st.session_state.get("learn_source")) and source != "知识学习 Learn":
        st.button(f"返回 {source}", on_click=_leave, args=(navigate, source))
    lesson = lessons.get(detail)
    origin = st.session_state.get("learn_origin")
    selection = read_build_selection()
    guide = sop_guide.generate_guide(*selection[:2])
    if origin:
        if origin.available(selection, guide.template, lesson):
            st.button("返回实践步骤", type="primary", on_click=_go_to_build, args=(origin, navigate))
        else:
            st.warning("原实践步骤已不可用。可查看当前 Build 或前往 Pick。")
            st.button("前往当前 Build", on_click=_leave, args=(navigate, "实践指南 Build"))
            st.button("前往 Pick", on_click=_leave, args=(navigate, "智能选型 Pick"))
    if lesson is None:
        st.warning(f"知识点暂不可用 · {detail}")
        return
    _detail(lesson, guide, selection, origin, navigate)
