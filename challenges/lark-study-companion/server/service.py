from __future__ import annotations

import uuid
from typing import Any, Dict

from agent.agent import call_chat_completion, stream_chat_completion
from agent.attachments import (
    build_multimodal_user_content,
    extract_structured_segments,
    infer_attachment_mime,
    infer_file_type,
    is_supported_attachment,
)
from agent.rag import (
    DEFAULT_RELEVANCE_THRESHOLD,
    build_file_chunks,
    recommend_next_chunks,
    retrieve_chunks_with_scores,
    verify_citations,
)
from core.config import API_AUDIO_INPUT, API_IMAGE_INPUT
from storage.chat_store import (
    add_study_message,
    create_study_session,
    delete_library_file,
    delete_study_session,
    get_library_chunks_by_ids,
    get_library_file_chunks,
    get_session_linked_chunks,
    get_study_session,
    list_library_files,
    list_study_messages,
    list_study_sessions,
    list_user_library_chunks,
    save_library_file,
    set_session_file_link,
    set_session_linked_files,
)

DEFAULT_MEMORY_USER_ID = "local_user"
MAX_ATTACHMENTS = 9
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
MAX_ATTACHMENTS_TOTAL_BYTES = 25 * 1024 * 1024


def normalize_attachments(payload: Dict) -> list[Dict[str, Any]]:
    items = payload.get("attachments") or []
    if not isinstance(items, list):
        return []
    result = []
    total = 0
    for item in items[:MAX_ATTACHMENTS]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "学习资料")
        mime_type = infer_attachment_mime(name, str(item.get("type") or ""))
        data = str(item.get("data") or "")
        if not is_supported_attachment(name, mime_type) or ";base64," not in data or not data.startswith("data:"):
            continue
        encoded = data.split(",", 1)[-1]
        estimated_size = max(0, len(encoded.rstrip("=")) * 3 // 4)
        try:
            declared_size = int(item.get("size") or 0)
        except (TypeError, ValueError):
            declared_size = 0
        size = max(declared_size, estimated_size)
        if size > MAX_ATTACHMENT_BYTES or total + size > MAX_ATTACHMENTS_TOTAL_BYTES:
            continue
        total += size
        result.append({"name": name, "type": mime_type, "size": size, "data": data})
    return result


def current_user_id(payload: Dict | None = None) -> str:
    payload = payload or {}
    user_id = payload.get("user_id") or payload.get("userId") or DEFAULT_MEMORY_USER_ID
    return str(user_id).strip() or DEFAULT_MEMORY_USER_ID


def handle_study_sessions_query(query: Dict) -> Dict:
    user_id = (query.get("_auth_user_id") or [DEFAULT_MEMORY_USER_ID])[0]
    profile_id = (query.get("profile_id") or [""])[0]
    sessions = list_study_sessions(user_id, profile_id=profile_id)
    return {"ok": True, "sessions": sessions}


def handle_study_session_create(payload: Dict) -> Dict:
    user_id = current_user_id(payload)
    profile_id = str(payload.get("profile_id") or "").strip()
    title = str(payload.get("title") or "自主学习专项").strip()
    subject = str(payload.get("subject") or "通用学科").strip()
    prompt_seed = str(payload.get("prompt_seed") or f"请辅导我深入学习【{subject}】的【{title}】。").strip()

    session = create_study_session(user_id, profile_id, title, subject=subject, prompt_seed=prompt_seed)

    greeting = (
        f"你好！我是你的专属【{subject}】辅导搭档云雀。今天我们要一起攻克【{title}】。\n"
        f"你可以随时把不懂的概念、卡住的题目或者想梳理的章节发给我，我们一步一步拆解！你现在想从哪里开始？"
    )
    init_msg = add_study_message(session["id"], user_id, "assistant", greeting)

    return {
        "ok": True,
        "session": session,
        "initial_message": init_msg,
    }


def handle_study_session_delete(payload: Dict) -> Dict:
    user_id = current_user_id(payload)
    session_id = str(payload.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("缺少 session_id")
    deleted = delete_study_session(user_id, session_id)
    return {
        "ok": deleted,
        "session_id": session_id,
        "sessions": list_study_sessions(user_id),
    }


def handle_study_messages_query(query: Dict) -> Dict:
    user_id = current_user_id({"user_id": (query.get("_auth_user_id") or [""])[0]})
    session_id = (query.get("session_id") or [""])[0]
    if not session_id:
        return {"ok": False, "error": "缺少 session_id 参数"}
    if not get_study_session(user_id, session_id):
        return {"ok": False, "error": "学习会话不存在或无权访问"}
    messages = list_study_messages(session_id)
    return {"ok": True, "messages": messages}


def _save_attachments_to_study_library(
    user_id: str,
    attachments: list[Dict[str, Any]],
    session_id: str = "",
) -> list[Dict[str, Any]]:
    from storage.library_files import save_raw_and_thumbnail

    saved = []
    for item in attachments or []:
        name = str(item.get("name") or "学习资料")
        mime_type = infer_attachment_mime(name, str(item.get("type") or ""))
        size = int(item.get("size") or 0)
        file_type, extracted, segments = extract_structured_segments(item, max_chars=240000)
        if file_type == "image":
            category = "image"
        elif file_type == "audio":
            category = "audio"
        else:
            category = "document"
        chunks, file_topics = build_file_chunks(name, file_type, segments)
        file_id = str(uuid.uuid4())
        storage_path, thumb_path = save_raw_and_thumbnail(
            user_id=user_id,
            file_id=file_id,
            file_name=name,
            file_type=file_type,
            data_url=str(item.get("data") or ""),
        )
        record = save_library_file(
            user_id=user_id,
            file_name=name,
            mime_type=mime_type,
            file_size=size,
            file_category=category,
            file_type=file_type,
            extracted_text=extracted,
            chunks=chunks,
            topics=file_topics,
            session_id=session_id,
            file_id=file_id,
            storage_path=storage_path,
            thumb_path=thumb_path,
        )
        saved.append(record)
    return saved


def handle_study_library_query(query: Dict) -> Dict:
    user_id = current_user_id({"user_id": (query.get("_auth_user_id") or [""])[0]})
    session_id = (query.get("session_id") or [""])[0]
    if session_id and not get_study_session(user_id, session_id):
        return {"ok": False, "error": "学习会话不存在或无权访问"}
    files = list_library_files(user_id, session_id=session_id)
    linked_count = sum(1 for f in files if f.get("linked")) if session_id else 0
    return {"ok": True, "files": files, "linked_count": linked_count}


def handle_study_library_upload(payload: Dict) -> Dict:
    user_id = current_user_id(payload)
    session_id = str(payload.get("session_id") or "").strip()
    if session_id:
        session = get_study_session(user_id, session_id)
        if not session:
            raise ValueError("学习会话不存在。")
    attachments = normalize_attachments(payload)
    if not attachments:
        raise ValueError("未检测到有效的上传文件（支持 PDF、PPTX、Word、Excel/CSV、Markdown、文本、代码、图片与音频）。")
    saved = _save_attachments_to_study_library(user_id, attachments, session_id=session_id)
    files = list_library_files(user_id, session_id=session_id)
    linked_count = sum(1 for f in files if f.get("linked")) if session_id else 0
    return {
        "ok": True,
        "uploaded": saved,
        "files": files,
        "linked_files": [f for f in files if f.get("linked")] if session_id else [],
        "linked_count": linked_count,
    }


def handle_study_library_delete(payload: Dict) -> Dict:
    user_id = current_user_id(payload)
    session_id = str(payload.get("session_id") or "").strip()
    file_id = str(payload.get("file_id") or "").strip()
    if not file_id:
        raise ValueError("缺少 file_id 参数。")
    deleted = delete_library_file(user_id, file_id)
    files = list_library_files(user_id, session_id=session_id)
    linked_count = sum(1 for f in files if f.get("linked")) if session_id else 0
    return {"ok": deleted, "files": files, "linked_count": linked_count}


def handle_study_library_chunks_query(query: Dict) -> Dict:
    user_id = current_user_id({"user_id": (query.get("_auth_user_id") or [""])[0]})
    file_id = (query.get("file_id") or [""])[0]
    if not file_id:
        return {"ok": False, "error": "缺少 file_id 参数"}
    chunks = get_library_file_chunks(user_id, file_id)
    return {"ok": True, "chunks": chunks}


def handle_study_library_graph_query(query: Dict) -> Dict:
    from agent.association_rules import build_knowledge_graph

    user_id = current_user_id({"user_id": (query.get("_auth_user_id") or [""])[0]})
    chunks = list_user_library_chunks(user_id)
    graph = build_knowledge_graph(chunks)
    return {"ok": True, **graph}


def handle_study_library_graph_ask(payload: Dict) -> Dict:
    """知识图谱节点内临时问答：直接把该节点关联切片传给模型，不做额外检索，也不写入对话历史。"""
    user_id = current_user_id(payload)
    node_label = str(payload.get("node_label") or "").strip()
    question = str(payload.get("question") or "").strip()
    chunk_ids = payload.get("chunk_ids") if isinstance(payload.get("chunk_ids"), list) else []
    if not question:
        raise ValueError("请输入你想问的问题。")
    chunks = get_library_chunks_by_ids(user_id, [str(x) for x in chunk_ids[:5]])
    if not chunks:
        raise ValueError("未找到该节点关联的资料切片。")

    context_blocks = []
    for idx, ch in enumerate(chunks, 1):
        loc = f"{ch.get('file_name', '')} · {ch.get('location', '')}".strip(" ·")
        context_blocks.append(f"[切片 {idx}]（{loc}）\n{ch.get('content', '')}")
    context_text = "\n\n".join(context_blocks)

    system_prompt = (
        f"你是学习搭档云雀。用户正在资料库知识图谱中查看概念节点「{node_label or '当前知识点'}」。\n"
        "请严格基于以下提供的节点关联切片内容，简洁、清晰、准确地回答用户问题；"
        "如果切片中没有直接提及，请坦诚说明，不要编造。"
    )
    user_prompt = f"【节点关联切片】\n{context_text}\n\n【用户问题】\n{question}"
    reply, err = call_chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=1500,
        temperature=0.35,
    )
    if err and not reply:
        raise ValueError(f"模型调用失败：{err}")
    return {
        "ok": True,
        "node_label": node_label,
        "answer": (reply or "").strip() or "暂时未能生成回答，请重试。",
        "used_chunks": len(chunks),
    }


def handle_study_session_links_update(payload: Dict) -> Dict:
    user_id = current_user_id(payload)
    session_id = str(payload.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("缺少 session_id 参数。")
    session = get_study_session(user_id, session_id)
    if not session:
        raise ValueError("学习会话不存在。")

    if "file_ids" in payload and isinstance(payload.get("file_ids"), list):
        set_session_linked_files(user_id, session_id, [str(x) for x in payload["file_ids"]])
    else:
        file_id = str(payload.get("file_id") or "").strip()
        if not file_id:
            raise ValueError("缺少 file_id 或 file_ids 参数。")
        linked = bool(payload.get("linked", True))
        ok = set_session_file_link(user_id, session_id, file_id, linked)
        if not ok:
            raise ValueError("指定学习资料不存在。")

    files = list_library_files(user_id, session_id=session_id)
    linked_files = [f for f in files if f.get("linked")]
    return {
        "ok": True,
        "files": files,
        "linked_files": linked_files,
        "linked_count": len(linked_files),
    }


def handle_study_files_query(query: Dict) -> Dict:
    user_id = current_user_id({"user_id": (query.get("_auth_user_id") or [""])[0]})
    session_id = (query.get("session_id") or [""])[0]
    if not session_id:
        return {"ok": False, "error": "缺少 session_id 参数"}
    if not get_study_session(user_id, session_id):
        return {"ok": False, "error": "学习会话不存在或无权访问"}
    files = list_library_files(user_id, session_id=session_id)
    linked_files = [f for f in files if f.get("linked")]
    return {"ok": True, "files": linked_files, "library_files": files, "linked_count": len(linked_files)}


def handle_study_file_upload(payload: Dict) -> Dict:
    return handle_study_library_upload(payload)


def handle_study_file_delete(payload: Dict) -> Dict:
    user_id = current_user_id(payload)
    session_id = str(payload.get("session_id") or "").strip()
    file_id = str(payload.get("file_id") or "").strip()
    if not session_id or not file_id:
        raise ValueError("缺少 session_id 或 file_id 参数。")
    ok = set_session_file_link(user_id, session_id, file_id, False)
    files = list_library_files(user_id, session_id=session_id)
    linked_files = [f for f in files if f.get("linked")]
    return {"ok": ok, "files": linked_files, "library_files": files, "linked_count": len(linked_files)}


def _format_grounded_context_blocks(sources: list[Dict[str, Any]]) -> str:
    blocks = []
    for src in sources:
        topics_str = "、".join(src.get("topics") or []) or "未标注"
        header = (
            f"[{src['cite_id']}] 来源：{src['doc_name']} · {src['location']}"
            + (f"（{src['section_title']}）" if src.get("section_title") else "")
            + f" | 主题词：{topics_str} | 相关度：{src.get('score', 0.0):.3f}"
        )
        blocks.append(f"{header}\n{src['content']}")
    return "\n\n---\n\n".join(blocks)


def _build_abstention_reply(retrieval: Dict[str, Any]) -> str:
    sources = retrieval.get("results") or []
    max_score = float(retrieval.get("max_score") or 0.0)
    threshold = float(retrieval.get("threshold") or DEFAULT_RELEVANCE_THRESHOLD)
    closest_hint = ""
    if sources:
        top0 = sources[0]
        topics_str = "、".join(top0.get("topics") or [])
        topic_part = f"（主题词：{topics_str}）" if topics_str else ""
        closest_hint = (
            f"\n\n当前关联资料中最接近但相关度不足的切片：`{top0['doc_name']} · {top0['location']}`"
            f"{topic_part}（相关度 `{max_score:.3f}` < 阈值 `{threshold:.3f}`）。"
            "\n你可以在下方查看最相关的候选切片，或点击切片直接深入学习。"
        )
    return (
        "抱歉，**我不知道 / 根据当前自习室关联的学习资料无法可靠回答该问题**。\n\n"
        "原因：当前自习室已关联的学习资料中未检索到足够高相关度的直接依据，为避免编造信息，已拒绝生成。"
        + closest_hint
    )


def _prepare_study_context(payload: Dict) -> Dict[str, Any]:
    user_id = current_user_id(payload)
    session_id = str(payload.get("session_id") or "").strip()
    attachments = normalize_attachments(payload)
    content = str(payload.get("content") or "").strip()
    pinned_chunk_id = str(payload.get("pinned_chunk_id") or "").strip()
    if not session_id or (not content and not attachments):
        raise ValueError("缺少 session_id 或消息内容。")

    session = get_study_session(user_id, session_id)
    if not session:
        raise ValueError("学习会话不存在。")

    if not content and attachments:
        content = "请帮我解析上传的文件或图片内容，并结合当前学习主题辅导我。"

    if attachments:
        _save_attachments_to_study_library(user_id, attachments, session_id=session_id)

    attachment_names = [item["name"] for item in attachments]
    stored_user_content = content
    if attachment_names:
        stored_user_content = f"{content}\n\n" + " ".join(f"[附件: {n}]" for n in attachment_names)

    user_msg = add_study_message(session_id, user_id, "user", stored_user_content)
    history = list_study_messages(session_id)

    subject = session.get("subject") or "自选学科"
    title = session.get("title") or "自主学习"
    prompt_seed = session.get("prompt_seed") or ""

    library_files = list_library_files(user_id, session_id=session_id)
    linked_files = [f for f in library_files if f.get("linked")]
    linked_chunks = get_session_linked_chunks(user_id, session_id)

    has_media_attachment = any(
        infer_file_type(str(a.get("name") or ""), str(a.get("type") or "")) in {"image", "audio"}
        for a in attachments
    )

    grounded_mode = bool(linked_chunks) and not has_media_attachment
    retrieval: Dict[str, Any] = {
        "abstained": False,
        "max_score": 0.0,
        "threshold": DEFAULT_RELEVANCE_THRESHOLD,
        "pinned_target": False,
        "results": [],
    }
    if grounded_mode:
        retrieval = retrieve_chunks_with_scores(
            content,
            linked_chunks,
            top_k=5,
            threshold=DEFAULT_RELEVANCE_THRESHOLD,
            pinned_chunk_id=pinned_chunk_id,
        )

    if grounded_mode and retrieval.get("abstained"):
        return {
            "user_id": user_id,
            "session_id": session_id,
            "session": session,
            "user_msg": user_msg,
            "library_files": library_files,
            "linked_files": linked_files,
            "linked_chunks": linked_chunks,
            "grounded_mode": True,
            "retrieval": retrieval,
            "abstained_early": True,
            "llm_messages": [],
        }

    if grounded_mode:
        sources = retrieval.get("results") or []
        context_blocks = _format_grounded_context_blocks(sources)
        pinned_hint = (
            "说明：学生正在针对指定学习切片 [S1] 进行深入学习，请以 [S1] 为核心进行清晰、启发式的讲解，必要时结合 [S2] 等关联切片补充。\n"
            if retrieval.get("pinned_target")
            else ""
        )
        system_prompt = (
            f"你叫云雀，是学生的严谨学科学习助教与导师。\n"
            f"当前自习室主题：【{subject}】 - {title}。\n"
            f"会话初始要求：{prompt_seed}\n"
            f"{pinned_hint}"
            "你必须严格遵守以下溯源回答规则：\n"
            "1. 你只能依据下方提供的已关联学习资料切片 [S1]...[Sk] 中的事实回答问题，严禁补充资料中未提及的外部知识或臆测内容。\n"
            "2. 回答中的每一条关键结论、定义或步骤末尾，必须显式标注对应的来源编号，例如 [S1] 或 [S1][S2]。\n"
            "3. 如果参考切片仅包含相关名词，但没有直接包含问题的核心答案细节，你必须诚实说明：“根据当前自习室关联的学习资料，我无法可靠回答该问题”，并直接用自然语言指出具体缺少哪方面的资料（不要照抄占位符或省略号），绝不编造。\n"
            "4. 在严格基于资料的前提下，保持清晰、有条理、温暖耐心的讲解风格，支持规范 Markdown 与 LaTeX 公式。\n"
            "5. 当需要直观展示资料中的过程、结构或公式演练时，可按需输出完整自包含的 ```html-widget ... ``` 代码块。\n\n"
            f"【当前自习室已关联资料检索切片（仅限本自习室关联资料）】\n\n{context_blocks}"
        )
    else:
        system_prompt = (
            f"你叫云雀，现在是用户的专属学科学习导师。\n"
            f"当前自习室主题：【{subject}】 - {title}。\n"
            f"会话初始要求：{prompt_seed}\n"
            "教学辅导原则：\n"
            "1. 耐心、专业、启发式辅导，用清晰步骤帮助学生理解核心概念。\n"
            "2. 遇到难题，先拆解知识点、梳理已知条件和常见陷阱，再进行分步推导。\n"
            "3. 支持公式推导（使用规范 Markdown / LaTeX 格式），鼓励学生积极提问与演算。\n"
            "4. 当讲解抽象概念、函数图像、算法步骤或需要交互式练习卡时，可以主动输出完整自包含的 ```html-widget ... ``` 单文件代码块。\n"
            "5. 语气温暖自信，像一位随时陪伴身边的学科私教。"
        )

    llm_messages: list[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in history[-8:-1]:
        role = "assistant" if msg["role"] == "assistant" else "user"
        llm_messages.append({"role": role, "content": msg["content"]})

    current_user_content = build_multimodal_user_content(
        content,
        attachments,
        allow_image=API_IMAGE_INPUT,
        allow_audio=API_AUDIO_INPUT,
    )
    if grounded_mode and isinstance(current_user_content, str):
        current_user_content = f"{current_user_content}\n\n请严格依据上述已关联资料切片作答，并在关键结论处标注 [Si] 来源编号。"
    llm_messages.append({"role": "user", "content": current_user_content})

    return {
        "user_id": user_id,
        "session_id": session_id,
        "session": session,
        "user_msg": user_msg,
        "library_files": library_files,
        "linked_files": linked_files,
        "linked_chunks": linked_chunks,
        "grounded_mode": grounded_mode,
        "retrieval": retrieval,
        "abstained_early": False,
        "llm_messages": llm_messages,
    }


def _finalize_study_rag_meta(
    reply_content: str,
    ctx: Dict[str, Any],
) -> tuple[str, Dict[str, Any]]:
    if not ctx.get("grounded_mode"):
        return reply_content, {}

    retrieval = ctx.get("retrieval") or {}
    sources = retrieval.get("results") or []
    max_score = float(retrieval.get("max_score") or 0.0)
    threshold = float(retrieval.get("threshold") or DEFAULT_RELEVANCE_THRESHOLD)

    if ctx.get("abstained_early"):
        return reply_content, {
            "grounded": True,
            "abstained": True,
            "max_score": max_score,
            "threshold": threshold,
            "used_citations": [],
            "citation_warning": None,
            "sources": sources[:3],
            "recommendations": [],
        }

    valid_ids = {s["cite_id"] for s in sources if s.get("cite_id")}
    verified = verify_citations(reply_content, valid_ids)
    cleaned_answer = verified["answer"] or reply_content
    abstained = bool(verified["model_abstained"])

    recommendations: list[Dict[str, Any]] = []
    if not abstained and sources:
        cited_set = set(verified["valid_citations"])
        seed_ids = [s["chunk_id"] for s in sources if s.get("cite_id") in cited_set and s.get("chunk_id")]
        if not seed_ids:
            seed_ids = [s["chunk_id"] for s in sources[:2] if s.get("chunk_id")]
        recommendations = recommend_next_chunks(seed_ids, ctx.get("linked_chunks") or [], top_k=3)

    rag_meta = {
        "grounded": True,
        "abstained": abstained,
        "max_score": max_score,
        "threshold": threshold,
        "used_citations": verified["valid_citations"],
        "invalid_citations_removed": verified["invalid_citations_removed"],
        "citation_warning": verified["citation_warning"],
        "sources": sources,
        "recommendations": recommendations,
    }
    return cleaned_answer, rag_meta


def handle_study_chat(payload: Dict) -> Dict:
    ctx = _prepare_study_context(payload)
    user_id = ctx["user_id"]
    session_id = ctx["session_id"]

    if ctx.get("abstained_early"):
        raw_reply = _build_abstention_reply(ctx["retrieval"])
    else:
        temp = 0.25 if ctx.get("grounded_mode") else 0.6
        raw_reply, error = call_chat_completion(ctx["llm_messages"], max_tokens=3500, temperature=temp)
        if not raw_reply:
            raw_reply = f"抱歉，我刚刚在推导时遇到了一点网络波动：{error or '无内容'}。请再发一次试下~"

    final_reply, rag_meta = _finalize_study_rag_meta(raw_reply, ctx)
    assistant_msg = add_study_message(session_id, user_id, "assistant", final_reply, meta=rag_meta)

    return {
        "ok": True,
        "reply": final_reply,
        "rag_meta": rag_meta,
        "user_message": ctx["user_msg"],
        "assistant_message": assistant_msg,
        "session": ctx["session"],
        "files": ctx["linked_files"],
        "library_files": ctx["library_files"],
        "linked_count": len(ctx["linked_files"]),
    }


def stream_study_chat(payload: Dict):
    ctx = _prepare_study_context(payload)
    user_id = ctx["user_id"]
    session_id = ctx["session_id"]

    yield {
        "type": "meta",
        "session": ctx["session"],
        "files": ctx["linked_files"],
        "library_files": ctx["library_files"],
        "linked_count": len(ctx["linked_files"]),
        "user_message": ctx["user_msg"],
        "grounded": bool(ctx.get("grounded_mode")),
    }

    if ctx.get("abstained_early"):
        abstention_text = _build_abstention_reply(ctx["retrieval"])
        yield {"type": "delta", "delta": abstention_text}
        final_reply, rag_meta = _finalize_study_rag_meta(abstention_text, ctx)
        assistant_msg = add_study_message(session_id, user_id, "assistant", final_reply, meta=rag_meta)
        yield {
            "type": "done",
            "ok": True,
            "reply": final_reply,
            "rag_meta": rag_meta,
            "user_message": ctx["user_msg"],
            "assistant_message": assistant_msg,
            "session": ctx["session"],
            "files": ctx["linked_files"],
            "library_files": ctx["library_files"],
            "linked_count": len(ctx["linked_files"]),
        }
        return

    chunks_buf: list[str] = []
    temp = 0.25 if ctx.get("grounded_mode") else 0.6
    try:
        for delta in stream_chat_completion(ctx["llm_messages"], max_tokens=3500, temperature=temp):
            chunks_buf.append(delta)
            yield {"type": "delta", "delta": delta}
    except Exception as exc:
        if not chunks_buf:
            fallback, err = call_chat_completion(ctx["llm_messages"], max_tokens=3500, temperature=temp)
            text = fallback or f"抱歉，我刚刚在推导时遇到了一点网络波动：{err or exc}。请再发一次试下~"
            chunks_buf.append(text)
            yield {"type": "delta", "delta": text}

    raw_reply = "".join(chunks_buf).strip()
    if not raw_reply:
        raw_reply = "抱歉，我刚刚没有收到模型返回的内容，请重试一下~"
        yield {"type": "delta", "delta": raw_reply}

    final_reply, rag_meta = _finalize_study_rag_meta(raw_reply, ctx)
    assistant_msg = add_study_message(session_id, user_id, "assistant", final_reply, meta=rag_meta)
    yield {
        "type": "done",
        "ok": True,
        "reply": final_reply,
        "rag_meta": rag_meta,
        "user_message": ctx["user_msg"],
        "assistant_message": assistant_msg,
        "session": ctx["session"],
        "files": ctx["linked_files"],
        "library_files": ctx["library_files"],
        "linked_count": len(ctx["linked_files"]),
    }
