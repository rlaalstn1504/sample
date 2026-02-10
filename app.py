import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# --- 환경변수 로드 ---
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise RuntimeError("OPENAI_API_KEY가 .env 또는 환경변수에 설정되지 않았습니다.")

st.set_page_config(page_title="LangChain Chatbot (gpt-4o-mini)", page_icon="💬")
st.title("김민수 강사의 챗봇 샘플")

# --- 모델 준비 ---
model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    streaming=True,
    openai_api_key=openai_api_key,  # 명시적으로 전달
)

# --- 세션 상태 초기화 ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="You are a helpful assistant. Answer in Korean.")
    ]

# --- 이전 대화 출력 ---
for msg in st.session_state.messages:
    if isinstance(msg, SystemMessage):
        continue
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# --- 사용자 입력 ---
user_text = st.chat_input("메시지를 입력하세요")
if user_text:
    # 사용자 메시지 저장
    st.session_state.messages.append(HumanMessage(content=user_text))
    with st.chat_message("user"):
        st.markdown(user_text)

    # 어시스턴트 응답 (스트리밍)
    with st.chat_message("assistant"):
        def token_generator():
            for chunk in model.stream(st.session_state.messages):
                if chunk.content:
                    yield chunk.content

        assistant_text = st.write_stream(token_generator())

    # 어시스턴트 메시지 저장
    st.session_state.messages.append(AIMessage(content=assistant_text))

# --- 사이드바 ---
with st.sidebar:
    st.subheader("설정")
    if st.button("대화 초기화"):
        st.session_state.messages = [
            SystemMessage(content="You are a helpful assistant. Answer in Korean.")
        ]
        st.rerun()