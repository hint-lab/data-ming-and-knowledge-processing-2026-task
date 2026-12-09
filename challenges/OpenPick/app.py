
import streamlit as st

st.set_page_config(
    page_title="OpenPick - 智能技术选型平台",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

from pathlib import Path

from services import deepseek
from ui.onboarding import (
    apply_tutorial_navigation,
    open_tutorial,
    render_tutorial,
)

PAGES = ("首页 Home", "智能选型 Pick", "技术探索 Explore", "实践指南 Build",
         "知识学习 Learn", "我的项目 My Projects")
HOME, PICK, EXPLORE_PAGE, BUILD, LEARN, PROJECTS = PAGES
st.session_state.setdefault("openpick_navigation", HOME)

def navigate(page):
    st.session_state["openpick_navigation"] = page


def reset_learn_navigation():
    from ui.learn_page import reset_navigation

    reset_navigation()


def on_sidebar_navigation():
    state = st.session_state
    if EXPLORE_PAGE not in (state.get("openpick_last_page"), state["openpick_navigation"]):
        reset_learn_navigation()
    if state["openpick_navigation"] == EXPLORE_PAGE:
        state.pop("explore_repository_id", None)
        state.pop("explore_source", None)
        state.pop("explore_show_graph", None)
    if state["openpick_navigation"] == "我的项目 My Projects":
        state.pop("project_record_focus", None)
        state.pop("project_activity_focus", None)


def clear_model_config():
    for key in ("openpick_model_url", "openpick_model_id", "openpick_model_key", "openpick_model_config"):
        st.session_state.pop(key, None)


def fill_deepseek_config():
    st.session_state.update(openpick_model_url=deepseek.DEEPSEEK_URL, openpick_model_id=deepseek.DEFAULT_MODEL,
                            openpick_model_key="")


def go(page):
    navigate(page)
    on_sidebar_navigation()


def compact_navigation():
    st.session_state["openpick_compact"] = not st.session_state.get("openpick_compact", False)


@st.dialog("模型 API 设置")
def model_settings():
    current = st.session_state.get("openpick_model_config")
    if current:
        st.success("已应用本次会话配置 · " + current.model)
    elif deepseek.is_configured():
        st.info("配置来源 · 服务默认配置")
    else:
        st.info("配置来源 · 未配置")
    st.caption("分析需求或生成实践指南时才向当前模型服务发送任务上下文。")
    st.button("填入 DeepSeek 示例", on_click=fill_deepseek_config)
    with st.form("openpick_model_settings"):
        address = st.text_input("API 地址", key="openpick_model_url", placeholder="https://api.openai.com/v1",
                                help="支持兼容 OpenAI Chat Completions 的基础地址或完整请求地址。")
        model_id = st.text_input("模型 ID", key="openpick_model_id")
        api_key = st.text_input("API Key（按服务商要求填写）", type="password", key="openpick_model_key")
        if st.form_submit_button("应用 API 设置", type="primary"):
            try:
                st.session_state["openpick_model_config"] = deepseek.custom_config(address, model_id, api_key)
            except ValueError as error:
                st.error(str(error))
            else:
                st.success("配置已应用。实际请求结果将在 Pick 或 Build 中显示。")
    st.button("清除会话 API 设置", on_click=clear_model_config)
    if st.button("返回工作台"):
        st.rerun()


def open_settings():
    st.session_state["openpick_open_settings"] = True


@st.dialog("工作台导航")
def mobile_navigation(page):
    with st.container(key="openpick_mobile_drawer"):
        for destination in PAGES:
            if st.button(destination.split()[0], key="mobile_" + destination,
                         type="primary" if destination == page else "secondary", width="stretch"):
                go(destination)
                st.rerun()
        st.divider()
        if st.button("模型 API 设置", icon=":material/tune:", key="mobile_settings", width="stretch"):
            open_settings()
            st.rerun()
        if st.button("新手教程", icon=":material/help:", key="mobile_tutorial", width="stretch"):
            open_tutorial()
            st.rerun()


def open_pick(requirement, project_name="", level=""):
    if not requirement.strip():
        st.session_state["home_empty"] = True
        return
    from ui.project_context import start_project
    from ui.pick_page import reset_project_selection

    reset_project_selection()
    start_project(project_name)
    st.session_state.update(project_name=project_name, requirement=requirement, level=level,
                            pick_home_requirement=requirement, pick_draft={"original": requirement})
    st.session_state.pop("home_empty", None)
    navigate(PICK)


apply_tutorial_navigation(PAGES, navigate, open_pick)

page = st.session_state["openpick_navigation"]
compact = st.session_state.get("openpick_compact", False)
style = (Path(__file__).parent / "ui" / "openpick_ui.css").read_text(encoding="utf-8")
st.html(f"<style>{style}</style>")
st.html(f'<span class="openpick-layout product-layout{" compact-layout" if compact else ""}" '
        'aria-hidden="true"></span>')

with st.sidebar:
    st.html('<div class="op-brand"><span class="op-mark">O</span><strong>OpenPick</strong></div>')
    with st.container(key="openpick_nav"):
        st.radio("工作台导航", PAGES, key="openpick_navigation",
                 on_change=on_sidebar_navigation, label_visibility="collapsed")
    with st.container(key="openpick_sidebar_tools"):
        st.button("模型 API 设置", icon=":material/tune:", key="sidebar_settings", on_click=open_settings)
        st.button("新手教程", icon=":material/help:", key="sidebar_tutorial",
                  on_click=open_tutorial)
        st.button("展开导航" if compact else "折叠导航", icon=":material/side_navigation:",
                  on_click=compact_navigation)
with st.container(key="openpick_mobile_nav", horizontal=True, vertical_alignment="center"):
    st.html('<div class="op-brand"><span class="op-mark">O</span><strong>OpenPick</strong></div>')
    show_mobile_navigation = st.button("导航", icon=":material/menu:", key="openpick_open_mobile_nav")

model_config = st.session_state.get("openpick_model_config")
if st.session_state.pop("openpick_open_settings", False):
    model_settings()
elif show_mobile_navigation:
    mobile_navigation(page)
else:
    render_tutorial()

st.session_state["openpick_last_page"] = page

# =========================
# 4. 首页
# =========================

if page == "首页 Home":

    st.title("你想做什么项目？")

    def submit_home():
        state = st.session_state
        open_pick(state.home_requirement, state.home_name)

    if st.session_state.get("home_empty"):
        st.warning("请先描述你的项目需求。")

    with st.container(key="openpick_home_request"):
        with st.form("project_form", border=True):
            st.text_input("项目名称（选填）", key="home_name")
            st.text_area("项目需求", key="home_requirement", height=112,
                         placeholder="我想做一个网站，上传 CSV 后生成图表")
            st.form_submit_button("创建项目", type="primary", on_click=submit_home)
        if st.session_state.get("current_project"):
            st.caption("创建新项目会切换当前会话。")

    with st.container(horizontal=True):
        st.button("探索开源项目", icon=":material/explore:", on_click=go, args=(EXPLORE_PAGE,))
        st.button("浏览技术知识", icon=":material/menu_book:", on_click=go, args=(LEARN,))

    from database.explore_repository import open_snapshot, read_catalog
    from ui.explore_page import open_dashboard, open_project
    import sqlite3

    st.subheader("常见场景")
    for index, (column, (label, description)) in enumerate(zip(st.columns(2), (
        ("做一张地理点位地图", "需要 Python Web 服务以及地理数据可视化，展示已有地理数据"),
        ("搭一个数据分析网站", "需要一个网站，用于数据清洗和交互式可视化"),
    ))):
        with column, st.container(border=True, key=f"home_card_scene_{index}"):
            st.markdown("#### " + label)
            st.caption(description)
            st.button("使用这个场景", key=label, on_click=open_pick, args=(description,))

    st.subheader("代表性开源项目")
    try:
        with open_snapshot() as db:
            projects, _ = read_catalog(db, "Stars")
    except (OSError, sqlite3.Error):
        st.warning("热门项目暂不可用。")
    else:
        for column, project in zip(st.columns(3), projects[:3]):
            with column, st.container(border=True, key=f"home_card_repo_{project['id']}"):
                st.text(project["full_name"])
                description = " ".join((project["description"] or "").split())
                if description:
                    with st.container(key=f"home_repo_description_{project['id']}"):
                        st.caption(description)
                st.caption(project["language"] or "语言未记录")
                st.button("查看项目", key=f"home_repo_{project['id']}", on_click=open_project,
                          args=(project["id"], HOME))
    with st.container(border=True, key="home_card_ecosystem"):
        st.markdown("#### 技术生态")
        st.caption("固定 GitHub 数据快照 · 149 个项目 · 7,996 条依赖声明")
        st.button("查看技术生态看板", icon=":material/monitoring:", on_click=open_dashboard)

# =========================
# 5. 其他功能页面
# =========================

elif page == "智能选型 Pick":
    from ui.pick_page import render_pick

    with deepseek.session_credentials(model_config):
        render_pick(lambda: navigate(BUILD), open_settings=open_settings)

elif page == EXPLORE_PAGE:
    from ui.explore_page import render_explore

    render_explore()

elif page == "实践指南 Build":
    from ui.build_page import render_build
    from ui.learn_page import open_from_build, reset_navigation
    from ui.pick_page import read_build_selection

    def open_knowledge(location):
        open_from_build(location)
        navigate("知识学习 Learn")

    def back_to_pick(repair=None):
        reset_learn_navigation()
        if repair:
            st.session_state["pick_build_repair"] = repair
            st.session_state["pick_review_arriving"] = True
            st.session_state["pick_retry_plans"] = True
        navigate("智能选型 Pick")

    def open_project_knowledge():
        reset_navigation()
        st.session_state["learn_scope"] = "当前项目的知识"
        navigate("知识学习 Learn")

    with deepseek.session_credentials(model_config):
        render_build(*read_build_selection(), back_to_pick=back_to_pick, open_knowledge=open_knowledge,
                     open_project_knowledge=open_project_knowledge, open_settings=open_settings)

elif page == "知识学习 Learn":
    from ui.learn_page import render_learn

    render_learn(navigate)

elif page == "我的项目 My Projects":
    from ui.my_projects_page import render_projects
    from ui.pick_page import install_restored_selection

    state = st.session_state
    render_projects(install_restored_selection,
                    bool(state.get("pick_plan_selection") or state.get("pick_restored_selection")),
                    navigate)
