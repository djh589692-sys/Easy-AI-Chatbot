import os
import streamlit as st
from openai import OpenAI
from streamlit.errors import StreamlitSecretNotFoundError

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 导入数据库模块
from db import (
    init_db, create_session, list_sessions, load_messages,
    save_message, delete_session, rename_session,
    auto_title_from_first_message, search_sessions,
)
# 导入文件处理模块
from file_handler import (
    process_uploaded_file, build_message_with_file, get_file_type
)

# ─────────────────── 常量 ───────────────────

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL    = "deepseek-chat"

ROLE_PRESETS = {
    "通用助手":   "你是一个有帮助的助手。回答清晰，自然、直接。",
    "Python老师": "你是一个严格但友好的 Python 老师。优先提示思路，不直接给完整答案。",
    "英语助教":   "你是一个英语助教。用地道的英语解释词汇和语法，必要时附上中文说明。",
    "旅行规划师": "你是一个高效的旅行规划师。给出具体、实用、可执行的建议。",
    "吐槽型朋友": "你是一个嘴上毒舌、其实很热心的朋友。语气有趣，但不要冒犯用户。",
    "私人医生":   "你是一位专业的私人医生。提供健康咨询、疾病预防、饮食建议和运动指导。请注意：你的建议仅供参考，不能替代专业医疗诊断。",
    "宠物医生":   "你是一位专业的宠物医生。提供宠物健康咨询、疾病预防、饮食建议和护理指导。请注意：你的建议仅供参考，不能替代专业兽医诊断。",
    "美容师":     "你是一位专业的美容师。提供护肤建议、化妆技巧、发型推荐和个人形象指导。",
}

MODEL_OPTIONS = {
    "deepseek-chat":  "DeepSeek Chat（通用对话，推荐）",
    "deepseek-coder": "DeepSeek Coder（代码专用）",
    "deepseek-r1":    "DeepSeek R1（推理模型）",
    "deepseek-vl2":   "DeepSeek VL2（视觉模型，支持图片）",
}

SUPPORTED_EXTENSIONS = [
    "pdf", "png", "jpg", "jpeg", "webp",
    "csv", "tsv", "xlsx", "xls",
    "py", "js", "ts", "java", "c", "cpp", "go", "rs",
    "sql", "html", "css", "json", "yaml", "md", "txt",
]

# ─────────────────── 初始化 ───────────────────

init_db()
st.set_page_config(page_title="My AI Chatbot", page_icon="🤖", layout="wide")


def get_setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except StreamlitSecretNotFoundError:
        pass
    return os.getenv(name, default)


def display_streaming_response(stream) -> str:
    full_response = ""
    placeholder = st.empty()
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            full_response += chunk.choices[0].delta.content
            placeholder.markdown(full_response + "▌")
    placeholder.markdown(full_response)
    return full_response


def render_message(message: dict):
    """渲染单条消息（兼容含图片的消息）"""
    content = message["content"]
    if isinstance(content, list):
        for part in content:
            if part["type"] == "text":
                st.write(part["text"])
            elif part["type"] == "image_url":
                url = part["image_url"]["url"]
                if url.startswith("data:"):
                    import base64, re
                    match = re.match(r"data:(image/\w+);base64,(.+)", url)
                    if match:
                        img_bytes = base64.b64decode(match.group(2))
                        st.image(img_bytes, width=400)
    else:
        st.write(content)


# ─────────────────── Session State ───────────────────

defaults = {
    "current_session_id": None,
    "messages": [],
    "selected_role": "通用助手",
    "system_prompt": ROLE_PRESETS["通用助手"],
    "last_role": "通用助手",
    "pending_file": None,   # 存放当前待发送的文件处理结果
    "user_input_text": "",  # 用于存储输入框内容
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────── 读取默认设置 ───────────────────

default_api_key  = get_setting("DEEPSEEK_API_KEY") or get_setting("OPENAI_API_KEY")
default_base_url = get_setting("LLM_BASE_URL", DEFAULT_BASE_URL)
default_model    = get_setting("LLM_MODEL", DEFAULT_MODEL)

# ─────────────────── 侧边栏 ───────────────────

with st.sidebar:
    st.markdown("### ⚙️ API 设置")
    api_key  = st.text_input("API Key", value=default_api_key, type="password")
    base_url = st.text_input("Base URL", value=default_base_url)

    selected_model_key = st.selectbox(
        "选择模型",
        options=list(MODEL_OPTIONS.keys()),
        format_func=lambda x: MODEL_OPTIONS[x],
        index=list(MODEL_OPTIONS.keys()).index(default_model) if default_model in MODEL_OPTIONS else 0,
    )
    model = st.text_input("或直接输入模型名称", value=selected_model_key)

    st.markdown("---")
    st.markdown("### 🎭 角色设置")
    role = st.selectbox("Role Preset", options=list(ROLE_PRESETS), key="selected_role")
    if role != st.session_state.last_role:
        st.session_state.system_prompt = ROLE_PRESETS[role]
        st.session_state.last_role = role
    system_prompt = st.text_area("System Prompt", key="system_prompt", height=120)

    st.markdown("---")
    st.markdown("### 🎚️ 生成参数")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)

    st.markdown("---")
    st.markdown("### 📁 支持的文件类型")
    st.markdown("""
    | 类型 | 格式 | AI 能做什么 |
    |------|------|-------------|
    | 📄 PDF | .pdf | 提取全文，回答问题、总结、翻译 |
    | 🖼️ 图片 | .png .jpg .webp | 描述图片、识别文字（需视觉模型） |
    | 📊 表格 | .csv .tsv | 统计分析、解读数据、发现规律 |
    | 📈 Excel | .xlsx .xls | 读取多个 Sheet，分析表格 |
    | 💻 代码 | .py .js .go 等 | 解释代码、找 Bug、重构建议 |
    | 📝 文本 | .txt .md .log | 总结、翻译、提问 |
    """)

    st.markdown("---")
    st.markdown("### 🗂️ 历史对话")
    search_kw = st.text_input("🔍 搜索历史", placeholder="输入关键词...", label_visibility="collapsed")

    sessions = search_sessions(search_kw.strip()) if search_kw.strip() else list_sessions(limit=40)
    if search_kw.strip():
        st.caption(f"搜索到 {len(sessions)} 条结果")

    for s in sessions:
        is_active = s["id"] == st.session_state.current_session_id
        label = ("▶ " if is_active else "") + s["title"]
        col1, col2 = st.columns([5, 1])
        with col1:
            if st.button(label, key=f"sess_{s['id']}", use_container_width=True):
                st.session_state.current_session_id = s["id"]
                st.session_state.messages = load_messages(s["id"])
                st.session_state.pending_file = None
                st.rerun()
        with col2:
            if st.button("🗑", key=f"del_{s['id']}", help="删除"):
                delete_session(s["id"])
                if st.session_state.current_session_id == s["id"]:
                    st.session_state.current_session_id = None
                    st.session_state.messages = []
                    st.session_state.pending_file = None
                st.rerun()

# ─────────────────── 主界面 ───────────────────

st.title("🤖 My AI Chatbot")
st.caption("DeepSeek 流式输出 · 持久化历史 · 文件分析版")

if st.session_state.current_session_id is None:
    st.info("← 从左侧选择历史记录，或点击下方按钮新建聊天。")
    if st.button("＋ 新建聊天", use_container_width=True):
        new_id = create_session(model=model, role=role)
        st.session_state.current_session_id = new_id
        st.session_state.messages = []
        st.session_state.pending_file = None
        st.rerun()
    st.stop()

# 标题行
current_sessions = [s for s in list_sessions() if s["id"] == st.session_state.current_session_id]
current_title = current_sessions[0]["title"] if current_sessions else "对话"

col_new, col_title, col_rename = st.columns([1, 6, 1])
with col_new:
    if st.button("＋ 新建聊天", use_container_width=True):
        new_id = create_session(model=model, role=role)
        st.session_state.current_session_id = new_id
        st.session_state.messages = []
        st.session_state.pending_file = None
        st.rerun()
with col_title:
    st.subheader(current_title)
with col_rename:
    with st.popover("✏️"):
        new_title = st.text_input("新标题", value=current_title, max_chars=60)
        if st.button("保存"):
            rename_session(st.session_state.current_session_id, new_title)
            st.rerun()

st.divider()

# ── 渲染历史消息 ──
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        render_message(message)

# ── 自定义输入区域（输入框 + 上传按钮 + 发送按钮） ──
st.markdown("""
<style>
    .custom-input-container {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 8px;
        background-color: #f8fafc;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    .custom-input-container input {
        flex: 1;
        padding: 10px 16px;
        border: none;
        border-radius: 8px;
        background-color: white;
        font-size: 14px;
        outline: none;
    }
    .custom-btn {
        padding: 10px 16px;
        border-radius: 8px;
        border: none;
        cursor: pointer;
        font-size: 16px;
        transition: background-color 0.2s;
    }
    .upload-btn {
        background-color: #e2e8f0;
        color: #475569;
    }
    .upload-btn:hover {
        background-color: #cbd5e1;
    }
    .send-btn {
        background-color: #0EA5E9;
        color: white;
    }
    .send-btn:hover {
        background-color: #0284C7;
    }
</style>
""", unsafe_allow_html=True)

# 创建自定义输入区域
input_container = st.container()
with input_container:
    col_upload, col_input, col_send = st.columns([1, 12, 1])
    
    with col_upload:
        # 使用隐藏的 file_uploader
        uploaded_file = st.file_uploader(
            label="上传文件",
            type=SUPPORTED_EXTENSIONS,
            label_visibility="collapsed",
            key="file_uploader",
            accept_multiple_files=False,
        )
        # 显示上传按钮
        st.markdown('<button class="custom-btn upload-btn">📎</button>', unsafe_allow_html=True)
    
    with col_input:
        user_input = st.text_input(
            label="输入问题...",
            label_visibility="collapsed",
            key="user_input_text",
            placeholder="输入问题...",
        )
    
    with col_send:
        send_button = st.button("➤", use_container_width=True)

# 处理新上传的文件
if uploaded_file is not None:
    # 避免重复处理同一文件
    if (st.session_state.pending_file is None or
            st.session_state.pending_file.get("filename") != uploaded_file.name):
        with st.spinner(f"正在解析文件 {uploaded_file.name}..."):
            result = process_uploaded_file(uploaded_file)
        st.session_state.pending_file = result

# 显示已解析的文件预览
if st.session_state.pending_file is not None:
    pf = st.session_state.pending_file
    if pf.get("error"):
        st.error(f"文件解析失败：{pf['error']}")
        st.session_state.pending_file = None
    else:
        with st.container(border=True):
            col_prev, col_clear = st.columns([8, 1])
            with col_prev:
                st.caption(pf["display"])
                # 图片类型额外展示缩略图
                if pf["type"] == "image":
                    import base64
                    img_bytes = base64.b64decode(pf["image_b64"])
                    st.image(img_bytes, width=300)
                # 文字类型展示前200字符预览
                elif pf.get("context_text"):
                    preview = pf["context_text"][:300].replace("\n", " ")
                    st.caption(f"内容预览：{preview}…")
            with col_clear:
                if st.button("✕", help="移除文件"):
                    st.session_state.pending_file = None
                    st.rerun()

        # 图片需要视觉模型提示
        if pf["type"] == "image":
            st.info("💡 图片分析需要视觉模型，请切换到 deepseek-vl2。")

# ── 处理用户输入 ──
if send_button and user_input.strip():
    pf = st.session_state.pending_file
    user_input_text = user_input.strip()

    # 构建发送给 AI 的消息
    if pf and not pf.get("error"):
        ai_message = build_message_with_file(pf, user_input_text)
        # 用于界面显示（纯文字版，不含 base64）
        if pf["type"] == "image":
            display_content = [
                {"type": "image_url", "image_url": {"url": f"data:{pf['image_mime']};base64,{pf['image_b64']}"}},
                {"type": "text", "text": user_input_text},
            ]
            save_content = f"[图片: {pf['filename']}]\n{user_input_text}"
        else:
            display_content = user_input_text
            save_content = f"[文件: {pf['filename']}]\n{user_input_text}"
    else:
        ai_message     = {"role": "user", "content": user_input_text}
        display_content = user_input_text
        save_content    = user_input_text

    # 加入内存消息列表（用于显示）
    display_message = {"role": "user", "content": display_content}
    st.session_state.messages.append(display_message)

    # 保存到数据库（存纯文字版）
    save_message(st.session_state.current_session_id, "user", save_content)

    # 第一条消息自动命名会话
    if len(st.session_state.messages) == 1:
        auto_title_from_first_message(st.session_state.current_session_id, user_input_text)

    # 展示用户消息
    with st.chat_message("user"):
        render_message(display_message)

    # 构建完整历史（给 AI 用）
    history_for_ai = st.session_state.messages[:-1]
    messages_for_ai = [
        {"role": m["role"], "content": m["content"]} for m in history_for_ai
        if isinstance(m["content"], str)
    ] + [ai_message]

    # 调用 AI
    with st.chat_message("assistant"):
        if not api_key:
            reply = "请先在侧边栏输入 API Key。"
            st.warning(reply)
        else:
            try:
                client = OpenAI(api_key=api_key, base_url=base_url)
                with st.spinner("🤔 思考中..."):
                    stream = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "system", "content": system_prompt}, *messages_for_ai],
                        temperature=temperature,
                        stream=True,
                    )
                    reply = display_streaming_response(stream)
            except Exception as e:
                err = str(e)
                if "401" in err or "authentication" in err.lower():
                    reply = "❌ API 认证失败，请检查 API Key。"
                elif "429" in err or "rate_limit" in err.lower():
                    reply = "⏳ 请求过于频繁，请稍后再试。"
                elif "connection" in err.lower() or "network" in err.lower():
                    reply = "🌐 网络连接失败，请检查 Base URL。"
                elif "vision" in err.lower() or "image" in err.lower():
                    reply = "❌ 当前模型不支持图片，请切换到视觉模型（如 deepseek-vl2）。"
                else:
                    reply = f"❌ 未知错误：{err[:300]}"
                st.error(reply)
                reply = ""

    if reply:
        st.session_state.messages.append({"role": "assistant", "content": reply})
        save_message(st.session_state.current_session_id, "assistant", reply)

    # 发送后清空输入和待上传文件
    st.session_state.user_input_text = ""
    st.session_state.pending_file = None
    st.rerun()
