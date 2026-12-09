"""Review the archived OpenPick K=4 partition without refitting."""
import csv
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

from algorithms.feature_engineering import _sha256
from algorithms.feature_engineering_final import load_project_features

ARCHIVE = ROOT / "data/experiments/kmeans/20261127T170332Z-7af4a431"
DIRECTORY = ARCHIVE.parent / "manual_review"
REPORT = ROOT / "OPENPICK_V4_KMEANS_MANUAL_REVIEW.md"
GROUP = "all_euclidean_k-means++_4_text"
SEED = 71
VERSION = f"{ARCHIVE.name}/{GROUP}/{SEED}"
NAMES = ("机器学习与模型开发", "Web框架与应用开发", "数据分析与可视化", "数据库与SQL工具")
GRADES = {"A": "符合", "B": "基本符合", "C": "不符合", "D": "无法判断"}
EXPLANATIONS = {"A": "项目与当前簇的用途定位一致", "B": "整体合理，但存在一定差异",
                "C": "项目明显不属于当前簇", "D": "现有信息不足以判断"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            stream.close()
            temporary.unlink()
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_csv(name):
    with (ARCHIVE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build_samples():
    manifest = read_json(ARCHIVE / "experiment_manifest.json")
    model_name = f"models/{GROUP}_{SEED}.json"
    names = ("cluster_assignments.csv", "cluster_profiles.csv", "cluster_keywords.csv",
             "stability_analysis.csv", "experiment_summary.json", model_name)
    for name in names:
        if _sha256(ARCHIVE / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Archive checksum mismatch: {name}")
    model = read_json(ARCHIVE / model_name)
    parameters = model["parameters"]
    expected = dict(k=4, random_state=SEED, n_init=3, geometry="euclidean",
                    blocks=["text"], init="k-means++", scope="all", max_iter=300)
    if parameters != expected:
        raise ValueError("Unexpected archived model parameters")
    summary = next(g for g in read_json(ARCHIVE / "experiment_summary.json")["groups"]
                   if g["group"] == GROUP)
    aris = [float(r["ari"]) for r in read_csv("stability_analysis.csv") if r["group"] == GROUP]
    if summary["profile_seed"] != SEED or len(aris) != 15 or not np.isclose(np.mean(aris), summary["ari_mean"]):
        raise ValueError("Archive profile seed or stability mismatch")
    source = ROOT / "data/features/final" / Path(manifest["feature_source"]).name
    if _sha256(source / "feature_manifest.json") != manifest["feature_manifest_sha256"]:
        raise ValueError("Feature source mismatch")
    features = load_project_features(source)
    provenance = read_json(source / "runtime_provenance.json")
    metadata = read_json(source / "metadata_raw.json")
    text = features.blocks["text"]
    costs = euclidean_distances(text, np.asarray(model["centers"]["text"]), squared=True)
    assignments = [r for r in read_csv("cluster_assignments.csv")
                   if r["group"] == GROUP and int(r["seed"]) == SEED]
    if len(assignments) != len(features.projects) or len(assignments) != len(model["assignments"]):
        raise ValueError("Archive assignment count mismatch")
    profiles = {int(r["cluster"]): r for r in read_csv("cluster_profiles.csv") if r["group"] == GROUP}
    keywords = read_csv("cluster_keywords.csv")
    labels = np.array([int(r["cluster"]) for r in assignments])
    if np.bincount(labels).tolist() != [32, 31, 47, 39]:
        raise ValueError("Unexpected cluster sizes")
    for i, (row, project, saved) in enumerate(zip(assignments, features.projects, model["assignments"])):
        if (int(row["repository_id"]) != project["repository_id"]
                or row["full_name"] != project["full_name"]
                or saved["repository_id"] != project["repository_id"]
                or saved["full_name"] != project["full_name"]
                or saved["cluster"] != labels[i]
                or not np.isclose(float(row["center_cost"]), costs[i, labels[i]])
                or not np.isclose(float(row["center_cost"]), saved["center_cost"])):
            raise ValueError("Project alignment or archived center cost mismatch")
    samples = []
    for cluster, title in enumerate(NAMES):
        members = np.flatnonzero(labels == cluster).tolist()
        valid = [i for i in members if text[i].nnz and features.projects[i]["original_description"].strip()]
        terms = [r["keyword"] for r in keywords if r["group"] == GROUP and int(r["cluster"]) == cluster][:5]
        affinity = np.asarray(text[:, [features.columns["text"].index(term) for term in terms]].sum(axis=1)).ravel()
        near = sorted(valid, key=lambda i: (costs[i, cluster], i))
        thematic = sorted(valid, key=lambda i: (-affinity[i], i))
        near_rank = {idx: rank for rank, idx in enumerate(near)}
        term_rank = {idx: rank for rank, idx in enumerate(thematic)}
        representatives = sorted(valid, key=lambda i: (7 * near_rank[i] + 3 * term_rank[i], i))[:2]
        selections = [(i, "代表", f"有效文本中中心距离第 {near_rank[i] + 1}、簇关键词权重第 "
                       f"{term_rank[i] + 1}；按 70% / 30% 的排名加权选取。") for i in representatives]
        def margin(i):
            return float(np.delete(costs[i], cluster).min() - costs[i, cluster])

        boundary = min(set(members) - set(representatives), key=lambda i: (margin(i), -costs[i, cluster], i))
        choices = [i for i in valid if i not in representatives and i != boundary]
        median = np.median([metadata[i]["stars"] for i in members if metadata[i]["stars"] is not None])
        anchors = representatives.copy()
        for step in range(2):
            eligible = [i for i in choices if metadata[i]["stars"] is not None
                        and metadata[i]["stars"] <= median] if step == 0 else choices
            pool = eligible or choices
            scores = cosine_distances(text[pool], text[anchors]).min(axis=1)
            index = int(np.argmax(scores))
            diverse = pool[index]
            selections.append((diverse, "簇内差异", f"与已选代表和差异样本的最小文本余弦距离"
                               f"最大（{scores[index]:.3f}）。"
                               + ("本条优先从 Stars 不高于本簇中位数的项目中筛选。" if step == 0 and eligible else "")))
            anchors.append(diverse)
            choices.remove(diverse)
        selections.append((boundary, "边界", f"排除代表后，最近其他簇与所属簇的平方中心距离差最小"
                           f"（{margin(boundary):.3f}）；差值越小，归属越不明确。"))
        for i, kind, reason in selections:
            project = features.projects[i]
            row = text[i]
            terms = [{"keyword": features.columns["text"][j], "tfidf": float(value)}
                     for j, value in sorted(zip(row.indices, row.data), key=lambda p: (-p[1], p[0]))[:8]]
            coverage = features.coverage[i]
            deps = provenance[str(project["repository_id"])]
            status = ("归档缺少 Description" if coverage["description_missing"] else
                      "筛选后文本向量为空" if not row.nnz else "有效文本")
            samples.append(dict(review_id=f"R{len(samples) + 1:02d}",
                                repository_id=project["repository_id"], full_name=project["full_name"],
                                cluster_id=cluster, cluster_name=title, cluster_profile=profiles[cluster]["description"],
                                description=project["original_description"], text_status=status,
                                sampling_type=kind, sampling_reason=reason, model_version=VERSION,
                                center_cost=float(costs[i, cluster]), center_margin=margin(i), tfidf=terms,
                                stars=metadata[i]["stars"], runtime_status=coverage["runtime_status"],
                                runtime_partial=coverage["runtime_missing"],
                                runtime_dependencies=sorted(deps, key=lambda key: (-len(deps[key]), key))[:10]))
    return dict(model_version=VERSION, parameters=parameters, dataset_version=manifest["dataset_version"],
                feature_manifest_sha256=manifest["feature_manifest_sha256"], mean_seed_ari=float(np.mean(aris)),
                samples=samples)


class ReviewStore:
    """Keep ratings and the resume cursor in one atomic source of truth."""

    def __init__(self, directory=DIRECTORY, report=REPORT):
        self.directory, self.report = directory, report
        directory.mkdir(parents=True, exist_ok=True)
        sample_path = directory / "review_samples.json"
        if not sample_path.exists():
            write_json(sample_path, build_samples())
        self.batch = read_json(sample_path)
        self.samples = self.batch["samples"]
        self.result_path = directory / "manual_review_results.json"
        if not self.result_path.exists():
            write_json(self.result_path, dict(model_version=VERSION, cursor=0, records={}))
        self.refresh()

    def state(self):
        state = read_json(self.result_path)
        if state["model_version"] != self.batch["model_version"]:
            raise ValueError("Review model version mismatch")
        return state

    def navigate(self, cursor, *, draft=None):
        state = self.state()
        state["cursor"] = max(0, min(cursor, len(self.samples) - 1))
        if draft is not None:
            review_id = self.samples[state["cursor"]]["review_id"]
            state.setdefault("drafts", {})[review_id] = draft
        write_json(self.result_path, state)
        self.refresh()

    def submit(self, review_id, grade, comment):
        if grade not in GRADES:
            raise ValueError("A valid review grade is required")
        index, sample = next((i, s) for i, s in enumerate(self.samples) if s["review_id"] == review_id)
        state = self.state()
        state.get("drafts", {}).pop(review_id, None)
        existing = state["records"].get(review_id)
        if existing is None or (existing["review_result"], existing["supplementary_comment"]) != (grade, comment):
            record = {key: sample[key] for key in ("review_id", "repository_id", "full_name", "cluster_id",
                                                   "sampling_type", "sampling_reason", "model_version")}
            record.update(review_result=grade, supplementary_comment=comment,
                          reviewed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"))
            state["records"][review_id] = record
        pending = [i for i in (*range(index + 1, len(self.samples)), *range(index))
                   if self.samples[i]["review_id"] not in state["records"]]
        state["cursor"] = pending[0] if pending else min(index + 1, len(self.samples) - 1)
        write_json(self.result_path, state)
        self.refresh()

    def refresh(self):
        state = self.state()
        records = list(state["records"].values())
        clusters = []
        for cluster, title in enumerate(NAMES):
            counts = Counter(r["review_result"] for r in records if r["cluster_id"] == cluster)
            reviewed = sum(counts.values())
            clusters.append(dict(cluster_id=cluster, name=title, sampled=5, reviewed=reviewed,
                                 counts={grade: counts[grade] for grade in GRADES},
                                 accepted=counts["A"] + counts["B"],
                                 rename_review=bool(counts["B"] or counts["C"])))
        complete = len(records) == len(self.samples)
        progress = dict(model_version=VERSION, cursor=state["cursor"], reviewed=len(records),
                        total=len(self.samples), completed=complete,
                        current_review_id=self.samples[state["cursor"]]["review_id"])
        write_json(self.directory / "manual_review_progress.json", progress)
        write_json(self.directory / "manual_review_summary.json", progress | {"clusters": clusters})
        if complete:
            self.write_report(clusters, records)

    def write_report(self, clusters, records):
        unresolved = sum(c["counts"]["C"] + c["counts"]["D"] for c in clusters)
        lines = ["# OpenPick V4 K-means 人工抽查报告", "", f"主方案为 {VERSION}。",
                 "分层定向抽查 20 个项目，覆盖代表、簇内差异及边界位置。统计仅描述本次样本。", "",
                 "| 簇 | 抽查 | 符合 | 基本符合 | 不符合 | 无法判断 | 人工认可 | 簇名称建议 |",
                 "|---|---:|---:|---:|---:|---:|---:|---|"]
        for c in clusters:
            rename = ("复核命名范围，结合差异项目与评语判断" if c["rename_review"] else
                      "待补足信息后复核" if c["counts"]["D"] else "保留现名")
            scores = " | ".join(str(c["counts"][grade]) for grade in GRADES)
            lines.append(f'| {c["cluster_id"]} {c["name"]} | {c["sampled"]} | {scores} | '
                         f'{c["accepted"]}/{c["reviewed"]} | {rename} |')
        lines += ["", "人工认可合计为 A 与 B，包含整个簇的五个抽查项目作为分母。", "", "## 主要问题与补充意见", ""]
        exceptions = [r for r in records if r["review_result"] != "A" or r["supplementary_comment"].strip()]
        for r in sorted(exceptions, key=lambda r: r["review_id"]):
            comment = " ".join(r["supplementary_comment"].split()) or "未填写补充意见"
            lines.append(f'- {r["review_id"]} {r["full_name"]} · {GRADES[r["review_result"]]} · {comment}')
        if not exceptions:
            lines.append("所有抽查项目均评为符合，未记录额外意见。")
        lines += ["", "## 对照方案", ""]
        lines.append("建议对 C、D 记录优先并排复核欧氏 K=4、球面 K=4 和欧氏 K=5 的既有分区。"
                     if unresolved else
                     "当前抽查未出现 C 或 D。可在人工选择最终模型时复核代表性与簇边界，保留球面 K=4 和欧氏 K=5 对照。")
        lines.append("对照方案的人工认可情况待独立评估。")
        atomic_write(self.report, "\n".join(lines) + "\n")


def main(directory=DIRECTORY, report=REPORT):
    import streamlit as st

    @st.cache_resource
    def review_lock():
        return Lock()

    st.set_page_config(page_title="OpenPick 聚类人工评估")
    lock = review_lock()
    with lock:
        store = ReviewStore(directory, report)
        state = store.state()
    if "cursor" not in st.session_state:
        st.session_state.cursor = state["cursor"]
    st.title("K-means 人工抽查")
    st.write(f'已评估 {len(state["records"])} / {len(store.samples)}')
    if len(state["records"]) == len(store.samples):
        st.success("20 条评估已完成，报告已生成。")
        st.download_button("下载人工评估报告", store.report.read_text(encoding="utf-8"), store.report.name)
        if not st.session_state.get("editing_complete") and not st.button("重新打开评估"):
            return
        st.session_state.editing_complete = True
    if st.session_state.get("paused"):
        if not st.button("继续评估"):
            st.info("已保存评估和当前位置。现在可以关闭页面。")
            return
        st.session_state.paused = False

    @st.dialog("项目用途评估", width="large", dismissible=False)
    def project_dialog():
        index = st.session_state.cursor
        sample = store.samples[index]
        rid = sample["review_id"]
        rated = state["records"].get(rid, {})
        draft = state.get("drafts", {}).get(rid, rated)
        grade = draft.get("review_result")
        st.caption(f'{rid}/{len(store.samples)} · Cluster {sample["cluster_id"]} · {sample["cluster_name"]}')
        st.link_button(sample["full_name"], f'https://github.com/{sample["full_name"]}')
        st.text(sample["description"] or "归档未提供 Description")
        st.write(sample["cluster_profile"])
        if sample["text_status"] != "有效文本":
            st.warning(sample["text_status"])
        st.write("TF-IDF · " + ("、".join(t["keyword"] for t in sample["tfidf"]) or "无有效关键词"))
        runtime = "、".join(sample["runtime_dependencies"]) or "无可列举的观测包"
        status = "扫描覆盖有限" if sample["runtime_partial"] else "严格覆盖"
        st.write(f"Runtime · {runtime}（{status}）")
        st.write(f'{sample["sampling_type"]} · {sample["sampling_reason"]}')
        with st.form(f"review_{rid}"):
            selected = st.radio("你认为这个项目是否符合当前簇的定位？", tuple(GRADES),
                                index=list(GRADES).index(grade) if grade in GRADES else None,
                                format_func=lambda key: f"{key}. {GRADES[key]} · {EXPLANATIONS[key]}")
            comment = st.text_area("补充意见", value=draft.get("supplementary_comment", ""))
            if st.form_submit_button("提交并进入下一项目", type="primary"):
                if selected is None:
                    st.error("请选择评价等级后提交。")
                else:
                    with lock:
                        store.submit(rid, selected, comment)
                        current = store.state()
                    st.session_state.cursor = current["cursor"]
                    if len(current["records"]) == len(store.samples):
                        st.session_state.editing_complete = False
                    st.rerun(scope="app")
            if st.form_submit_button("保存并退出"):
                with lock:
                    store.navigate(index, draft=dict(review_result=selected, supplementary_comment=comment))
                st.session_state.paused = True
                st.session_state.editing_complete = False
                st.rerun(scope="app")
        previous, following = st.columns(2)
        back = previous.button("上一条", disabled=index == 0)
        forward = following.button("下一条", disabled=index == len(store.samples) - 1)
        if back or forward:
            target = index - int(back) + int(forward)
            with lock:
                store.navigate(target)
            st.session_state.cursor = target
            st.rerun(scope="app")

    project_dialog()


if __name__ == "__main__":
    if "--init" in sys.argv:
        ReviewStore()
    else:
        main()
