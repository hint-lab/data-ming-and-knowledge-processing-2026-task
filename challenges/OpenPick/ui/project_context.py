"""Current project identity and navigation status."""

from dataclasses import dataclass
from uuid import uuid4

import streamlit as st


@dataclass(frozen=True)
class ProjectContext:
    id: str
    name: str


def start_project(name, record_id=None):
    st.session_state["current_project"] = ProjectContext(
        record_id or uuid4().hex, name.strip())
    st.session_state.pop("project_saved_selection", None)


def project_heading(stage):
    state = st.session_state
    if project := state.get("current_project"):
        selection = state.get("pick_plan_selection")
        saved = state.get("project_saved_selection")
        status = ("已恢复方案" if state.get("pick_restored_selection")
                  else "当前方案已保存" if selection and saved == (project.id, selection)
                  else "当前方案未保存")
        st.caption(f"当前项目 · {project.name or '未命名项目'} ｜ {stage} ｜ {status}")
