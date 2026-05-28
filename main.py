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
    save_message, delete_session, rename_session, update_session_summary,
    auto_title_from_first_message, search_sessions,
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
}

MODEL_OPTIONS = {
    "deepseek-chat":  "DeepSeek Chat（通用对话，推荐）",
    "deepseek-coder": "DeepSeek Coder（代码专用）",
    "deepseek-r1":    "DeepSeek R1（推理模型）",
}

# ─────────────────── 初始化 ───────────────────

init_db()  # 确保数据库和表存在

st.set_page_config(page_title="My AI Chatbot", page_icon="🤖", layout="wide")


def get_setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except StreamlitSecretNotFoundError:
        pass
    return os.getenv(name, default)


def ask_ai(client, model, messages, system_prompt, temperature):
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, *messages],
        temperature=temperature,
        stream=True,
    )


def display_streaming_response(response):
    full_response = ""
    placeholder = st.empty()
    for chunk in response:
        if chunk.choices and chunk.choices[0].delta.content:
            full_response += chunk.choices[0].delta.content
            placeholder.markdown(full_response + "▌")
    placeholder.markdown(full_response)
    return full_response


def generate_summary(client, model, messages):
    """用 AI 生成对话摘要"""
    summary_prompt = """请用一句话简洁总结以下对话内容，不超过50字：\n\n"""
    for msg in messages:
        summary_prompt += f"{msg['role']}: {msg['content'][:100]}...\n"
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": "你是一个总结助手，擅长用简洁的语言总结对话内容。"},
                     {"role": "user", "content": summary_prompt}],
            temperature=0.3,
            max_tokens=100,
        )
        return response.choices[0].message.content.strip()
    except:
        return ""


# ─────────────────── Session State 初始化 ───────────────────

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None   # 当前打开的会话ID

if "messages" not in st.session_state:
    st.session_state.messages = []               # 内存中当前会话的消息

if "selected_role" not in st.session_state:
    st.session_state.selected_role = "通用助手"

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = ROLE_PRESETS["通用助手"]

if "last_role" not in st.session_state:
    st.session_state.last_role = "通用助手"

if "search_keyword" not in st.session_state:
    st.session_state.search_keyword = ""

# ─────────────────── 读取默认设置 ───────────────────

default_api_key  = get_setting("DEEPSEEK_API_KEY") or get_setting("OPENAI_API_KEY")
default_base_url = get_setting("LLM_BASE_URL", DEFAULT_BASE_URL)
default_model    = get_setting("LLM_MODEL", DEFAULT_MODEL)

# ─────────────────── 侧边栏 ───────────────────

with st.sidebar:

    # ── API 设置 ──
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

    # ── 角色设置 ──
    st.markdown("---")
    st.markdown("### 🎭 角色设置")
    role = st.selectbox("Role Preset", options=list(ROLE_PRESETS), key="selected_role")
    if role != st.session_state.last_role:
        st.session_state.system_prompt = ROLE_PRESETS[role]
        st.session_state.last_role = role
    system_prompt = st.text_area("System Prompt", key="system_prompt", height=120)

    # ── 生成参数 ──
    st.markdown("---")
    st.markdown("### 🎚️ 生成参数")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)

    # ── 历史会话管理 ──
    st.markdown("---")
    st.markdown("### 🗂️ 历史对话")

    # 搜索框
    search_kw = st.text_input("🔍 搜索历史", placeholder="输入关键词...", label_visibility="collapsed")

    # 新建会话按钮
    if st.button("＋ 新建对话", use_container_width=True):
        new_id = create_session(model=model, role=role)
        st.session_state.current_session_id = new_id
        st.session_state.messages = []
        st.rerun()

    # 获取会话列表（搜索 or 全部）
    if search_kw.strip():
        sessions = search_sessions(search_kw.strip())
        st.caption(f"搜索到 {len(sessions)} 条结果")
    else:
        sessions = list_sessions(limit=40)

    # 渲染会话列表
    for s in sessions:
        is_active = s["id"] == st.session_state.current_session_id
        label = ("▶ " if is_active else "") + s["title"]
        col1, col2 = st.columns([5, 1])

        with col1:
            if st.button(label, key=f"sess_{s['id']}", use_container_width=True):
                # 切换到该会话
                st.session_state.current_session_id = s["id"]
                st.session_state.messages = load_messages(s["id"])
                st.rerun()

        with col2:
            if st.button("🗑", key=f"del_{s['id']}", help="删除这条对话"):
                delete_session(s["id"])
                if st.session_state.current_session_id == s["id"]:
                    st.session_state.current_session_id = None
                    st.session_state.messages = []
                st.rerun()

# ─────────────────── 主界面 ───────────────────

st.title("🤖 My AI Chatbot")
st.caption("DeepSeek 流式输出 · 持久化历史版")

# 如果没有打开的会话，显示欢迎页
if st.session_state.current_session_id is None:
    st.info("← 点击「新建对话」开始聊天，或从左侧选择历史记录。")
    st.stop()

# 显示当前会话标题（可重命名）
current_sessions = [s for s in list_sessions() if s["id"] == st.session_state.current_session_id]
current_title = current_sessions[0]["title"] if current_sessions else "对话"
current_summary = current_sessions[0]["summary"] if current_sessions and current_sessions[0]["summary"] else ""

col_title, col_rename = st.columns([6, 1])
with col_title:
    st.subheader(current_title)
    if current_summary:
        st.caption(f"📝 对话摘要: {current_summary}")
with col_rename:
    with st.popover("✏️"):
        new_title = st.text_input("新标题", value=current_title, max_chars=60)
        if st.button("保存"):
            rename_session(st.session_state.current_session_id, new_title)
            st.rerun()

st.divider()

# 渲染历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 用户输入
user_input = st.chat_input("请输入内容")

if user_input:
    # 保存用户消息（内存 + 数据库）
    st.session_state.messages.append({"role": "user", "content": user_input})
    save_message(st.session_state.current_session_id, "user", user_input)

    # 第一条消息自动设为会话标题
    if len(st.session_state.messages) == 1:
        auto_title_from_first_message(st.session_state.current_session_id, user_input)

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        if not api_key:
            reply = "请先在侧边栏输入 API Key。"
            st.warning(reply)
        else:
            try:
                client = OpenAI(api_key=api_key, base_url=base_url)
                with st.spinner("🤔 思考中..."):
                    response = ask_ai(
                        client=client,
                        model=model,
                        messages=st.session_state.messages,
                        system_prompt=system_prompt,
                        temperature=temperature,
                    )
                    reply = display_streaming_response(response)
            except Exception as e:
                err = str(e)
                if "401" in err or "authentication" in err.lower():
                    reply = "❌ API 认证失败，请检查 API Key。"
                elif "429" in err or "rate_limit" in err.lower():
                    reply = "⏳ 请求过于频繁，请稍后再试。"
                elif "connection" in err.lower() or "network" in err.lower():
                    reply = "🌐 网络连接失败，请检查 Base URL。"
                else:
                    reply = f"❌ 未知错误: {err[:200]}"
                st.error(reply)
                reply = ""

    if reply:
        # 保存 AI 回复（内存 + 数据库）
        st.session_state.messages.append({"role": "assistant", "content": reply})
        save_message(st.session_state.current_session_id, "assistant", reply)
        
        # 自动生成对话摘要
        if len(st.session_state.messages) >= 4:  # 至少两轮对话后生成摘要
            try:
                client = OpenAI(api_key=api_key, base_url=base_url)
                summary = generate_summary(client, model, st.session_state.messages)
                if summary:
                    update_session_summary(st.session_state.current_session_id, summary)
            except:
                pass
