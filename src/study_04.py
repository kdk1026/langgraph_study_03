import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from typing_extensions import TypedDict, Annotated
from langgraph.graph.message import add_messages
import uuid
from langgraph.store.base import BaseStore
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore


load_dotenv()
openai_api_key = os.getenv('OPENAI_API_KEY')

"""
    1. Model 정의
"""
model = init_chat_model("gpt-5-nano", api_key=openai_api_key)

"""
    2. State 정의
"""
class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

"""
    3. Node 정의
"""
def memory_agent_node(state: ChatState, config, store: BaseStore):

    # 1. 설정에서 user_id 가져오기 (누구의 기억인가?)
    user_id = config['configurable']['user_id']

    # 2. 기억 공간(Namespace) 정의: (사용자ID, 카테고리)
    namespace = (user_id, 'profile')

    # [WRITE] 기억 저장 로직 (간단한 키워드 트리거)
    last_message = state["messages"][-1]
    if "기억해" in last_message.content:
        # store.put(namespace, key, value)
        # key는 고유해야 하므로 uuid 사용
        memory_id = str(uuid.uuid4())
        store.put(
            namespace,
            memory_id,
            {
                "content": last_message.content
            }
        )

    # [READ] 기억 조회 로직
    memories = store.search(namespace)

    # 기억이 있으면 문자열로 병합
    if memories:
        memory_text = "\n".join([f"- {m.value['content']}" for m in memories])
        system_msg = f"""
        당신은 사용자의 정보를 기억하는 비서입니다.

        [장기 기억 저장소]
        {memory_text}

        위 기억을 참고하여 답변하세요.
        """
    else:
        system_msg = "당신은 도움이 되는 비서입니다. 아직 사용자에 대해 아는 것이 없습니다."

    # 3. LLM 호출 (시스템 메시지 + 대화 내역)
    # SystemMessage를 맨 앞에 끼워넣어서 Context 주입
    prompt = [SystemMessage(content=system_msg)] + state["messages"]

    return {"messages": [model.invoke(prompt)]}

"""
    4. 그래프 생성
"""
workflow = StateGraph(ChatState)
workflow.add_node("agent", memory_agent_node)
workflow.add_edge(START, "agent")
workflow.add_edge("agent", END)

checkpointer = InMemorySaver()

# 장기 기억 (사용자 정보 저장 - DB 역할)
store = InMemoryStore()

app = workflow.compile(checkpointer=checkpointer, store=store)

"""
    VS코드에서 그래프 확인을 못해서 파일로 떨굼
"""
try:
    with open("d:/test/langgraph/langgraph_study_03/study_04_graph.png", "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())
    print("그래프 이미지가 성공적으로 저장되었습니다.")
except Exception as e:
    print(f"이미지 생성 실패: {e}")

"""
    실행
"""
config_1 = {'configurable': {
    'thread_id': 'store_demo',
    'user_id': 'jay'
}}

input1 = {"messages": [HumanMessage(content="내 이름은 Jay이고, 나는 매운 음식을 싫어해. 이거 꼭 기억해.")]}
resp1 = app.invoke(input1, config=config_1)
print(resp1)
print()
print(resp1['messages'][-1].content)
print()

config_2 = {"configurable": {"thread_id": "thread-2", "user_id": "jay"}}

input2 = {"messages": [HumanMessage(content="점심 메뉴 추천해줘.")]}
resp2 = app.invoke(input2, config=config_2)
print(resp2)
print()
print(resp2['messages'][-1].content)