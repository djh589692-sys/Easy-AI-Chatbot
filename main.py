import os
import streamlit as st
from openai import OpenAI
from streamlit.errors import StreamlitSecretNotFoundError

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

ROLE_PRESETS = {
    "通用助手": "你是一个有帮助的助手。回答清晰，自然、直接。",
    "Python老师": "你是一个严格但友好的 Python 老师。优先提示思路，不直接给完整答案。",
    "英语助教": "你是一个英语助教。用简单的英语解释词汇和语法，必要时附上中文说明。",
    "旅行规划师": "你是一个高效的旅行规划师。给出具体、实用、可执行的建议。",
    "吐槽型朋友": "你是一个嘴上毒舌、其实很热心的朋友。语气有趣，但不要冒犯用户。",
}

MODEL_OPTIONS = {
    "deepseek-chat": "DeepSeek Chat (通用对话，推荐)",
    "deepseek-coder": "DeepSeek Coder (代码专用)",
    "deepseek-r1": "DeepSeek R1 (推理模型，需更高配额)",
}


def get_setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except StreamlitSecretNotFoundError:
        pass
    return os.getenv(name, default)


def ask_ai(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    system_prompt: str,
    temperature: float,
):
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, *messages],
        temperature=temperature,
        stream=True,
    )
    return stream


def display_streaming_response(response):
    full_response = ""
    message_placeholder = st.empty()
    for chunk in response:
        if chunk.choices and chunk.choices[0].delta.content:
            full_response += chunk.choices[0].delta.content
            message_placeholder.markdown(full_response + "▌")
    message_placeholder.markdown(full_response)
    return full_response


st.set_page_config(page_title="My AI Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 My AI Chatbot")
st.caption("DeepSeek 流式输出版")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_role" not in st.session_state:
    st.session_state.selected_role = "通用助手"
if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = ROLE_PRESETS[st.session_state.selected_role]
if "last_role" not in st.session_state:
    st.session_state.last_role = st.session_state.selected_role

default_api_key = get_setting("DEEPSEEK_API_KEY") or get_setting("OPENAI_API_KEY")
default_base_url = get_setting("LLM_BASE_URL", DEFAULT_BASE_URL)
default_model = get_setting("LLM_MODEL", DEFAULT_MODEL)

with st.sidebar:
    st.markdown("### ⚙️ API 设置")
    api_key = st.text_input("API Key", value=default_api_key, type="password")
    base_url = st.text_input("Base URL", value=default_base_url)
    
    selected_model_key = st.selectbox(
        "选择模型",
        options=list(MODEL_OPTIONS.keys()),
        format_func=lambda x: MODEL_OPTIONS[x],
        index=list(MODEL_OPTIONS.keys()).index(default_model) if default_model in MODEL_OPTIONS else 0
    )
    model = st.text_input("或直接输入模型名称", value=selected_model_key)
    
    st.caption("💡 推荐使用 deepseek-chat 模型")
    
    st.markdown("---")
    st.markdown("### 🎭 角色设置")
    role = st.selectbox("Role Preset", options=list(ROLE_PRESETS), key="selected_role")
    if role != st.session_state.last_role:
        st.session_state.system_prompt = ROLE_PRESETS[role]
        st.session_state.last_role = role
    system_prompt = st.text_area("System Prompt", key="system_prompt", height=140)
    
    st.markdown("---")
    st.markdown("### 🎚️ 生成参数")
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.1)
    
    st.markdown("---")
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_input = st.chat_input("请输入内容")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        if not api_key:
            reply = "请先在侧边栏输入 API Key，或在环境变量中设置 DEEPSEEK_API_KEY / OPENAI_API_KEY。"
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
                error_message = str(e)
                if "401" in error_message or "authentication" in error_message.lower():
                    reply = "❌ API 认证失败，请检查 API Key 是否正确。"
                elif "403" in error_message:
                    reply = "❌ API 访问被拒绝，请检查 API Key 权限。"
                elif "429" in error_message or "rate_limit" in error_message.lower():
                    reply = "⏳ API 请求过于频繁，请稍后再试。"
                elif "connection" in error_message.lower() or "network" in error_message.lower():
                    reply = "🌐 网络连接失败，请检查网络或 Base URL 是否正确。"
                elif "invalid_request_error" in error_message or "model" in error_message.lower():
                    reply = f"❌ 模型或请求错误，请检查模型名称是否正确。当前模型: {model}\n\n建议使用的模型: deepseek-chat"
                else:
                    reply = f"❌ 发生未知错误: {error_message[:200]}..."
                st.error(reply)
                reply = ""

    if reply:
        st.session_state.messages.append({"role": "assistant", "content": reply})
