"""Guide a new user through the regular project creation form."""

import streamlit as st


EXAMPLE_NAME = "CSV 数据可视化网站"
EXAMPLE_REQUIREMENT = "我想做一个网站，上传 CSV 文件后预览数据，并按所选字段生成交互式图表。"
MODULES = (
    ("智能选型", "在这里分析项目需求或手动确认技术角色，再获取开源项目推荐。对比候选后，可以生成并选用技术方案。"),
    ("技术探索", "搜索或筛选开源项目，打开详情查看技术栈和依赖。也可以通过技术生态看板查看项目分布与关联。"),
    ("实践指南", "在智能选型中选用方案后，可以在这里查看实践步骤、记录进度，并打开与步骤关联的知识点。"),
    ("知识学习", "浏览技术知识点，或在已有实践内容时查看当前项目相关的知识。你可以收藏知识点并记录学习进度。"),
    ("我的项目", "在智能选型里保存方案后，可以在这里恢复方案并继续实践，也可以查看已保存的活动记录。"),
)


def open_tutorial():
    st.session_state["openpick_tutorial_seen"] = True
    st.session_state.pop("openpick_tutorial_created", None)
    select_step(0)


def select_step(index):
    st.session_state.update(openpick_tutorial_step=index, openpick_tutorial_destination=index)


def apply_tutorial_navigation(pages, navigate, create_project):
    index = st.session_state.pop("openpick_tutorial_destination", None)
    if st.session_state.pop("openpick_tutorial_create_example", False):
        create_project(EXAMPLE_REQUIREMENT, EXAMPLE_NAME)
        st.session_state["openpick_tutorial_created"] = True
    if index is not None:
        navigate(pages[index])


def close_tutorial():
    st.session_state["openpick_tutorial_seen"] = True
    st.session_state.pop("openpick_tutorial_step", None)
    st.session_state.pop("openpick_tutorial_created", None)


@st.dialog("欢迎使用 OpenPick", on_dismiss=close_tutorial)
def invite():
    st.write("用系统准备的示例创建第一个项目，然后跟着弹窗了解工作台的六个模块。")
    with st.container(horizontal=True):
        if st.button("带我创建第一个项目", type="primary"):
            open_tutorial()
            st.rerun()
        if st.button("暂时跳过"):
            close_tutorial()
            st.rerun()


@st.dialog("新手教程 · 首页", on_dismiss=close_tutorial)
def preview_example():
    total = len(MODULES) + 1
    st.progress(1 / total, text=f"第 1 步，共 {total} 步")
    st.write("在首页填写项目需求即可创建项目。用下面的示例体验一次，系统会自动带入项目名称和需求。")
    with st.container(border=True):
        st.markdown(f"**{EXAMPLE_NAME}**")
        st.write(EXAMPLE_REQUIREMENT)
    with st.container(horizontal=True):
        created = st.session_state.get("openpick_tutorial_created", False)
        if created:
            st.success("示例项目已创建。")
        if st.button("继续到智能选型" if created else "创建示例项目", type="primary"):
            if not created:
                st.session_state["openpick_tutorial_create_example"] = True
            select_step(1)
            st.rerun()
        if st.button("退出引导"):
            close_tutorial()
            st.rerun()


@st.dialog("新手教程", on_dismiss=close_tutorial)
def module_step(index):
    title, instruction = MODULES[index - 1]
    last_step = len(MODULES)
    st.progress((index + 1) / (last_step + 1), text=f"第 {index + 1} 步，共 {last_step + 1} 步")
    st.subheader(title)
    if index == 1:
        st.success("示例项目已创建，需求已带入当前工作台。")
    st.write(instruction)
    with st.container(horizontal=True):
        if st.button("上一步"):
            select_step(index - 1)
            st.rerun()
        if index == last_step:
            if st.button("完成教程，继续示例项目", type="primary"):
                close_tutorial()
                st.session_state["openpick_tutorial_destination"] = 1
                st.rerun()
        elif st.button("下一步", type="primary"):
            select_step(index + 1)
            st.rerun()
        if st.button("退出引导"):
            close_tutorial()
            st.rerun()


def render_tutorial():
    index = st.session_state.get("openpick_tutorial_step")
    if index == 0:
        preview_example()
    elif index is not None:
        module_step(index)
    elif not st.session_state.get("openpick_tutorial_seen"):
        invite()
