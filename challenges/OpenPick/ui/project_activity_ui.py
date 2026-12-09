"""Shared personal record controls."""

import streamlit as st

from services import project_activity
from ui.my_projects_page import READ_ERRORS, directory


def toggle(kind, identity, title, add, remove):
    target = directory()
    if target is None:
        st.caption("启用本机记录存储后可使用「" + add + "」。")
        return
    path = project_activity.path_for(target, kind, identity)
    try:
        if not target.is_dir():
            raise OSError("存储目录不可用")
        try:
            project_activity.read(path)
        except FileNotFoundError:
            active = False
        else:
            active = True
    except READ_ERRORS:
        st.warning("个人记录无法读取，请检查存储目录或备份。")
        return

    def update():
        try:
            project_activity.write(target, kind, identity, title, not active)
        except READ_ERRORS:
            st.session_state[f"activity_error_{path.stem}"] = True
        else:
            st.session_state.pop(f"activity_error_{path.stem}", None)

    st.button(remove if active else add, key=f"activity_{path.stem}", on_click=update)
    if st.session_state.get(f"activity_error_{path.stem}"):
        st.error("个人记录更新失败，可重试。")
    return active
