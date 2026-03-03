import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from typing_extensions import TypedDict, Annotated
from langgraph.graph.message import add_messages
import uuid
from langgraph.store.base import BaseStore
from langchain.messages import ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore


load_dotenv()
openai_api_key = os.getenv('OPENAI_API_KEY')

"""
    1. Model&Tool 정의
"""
model = init_chat_model("gpt-5-nano", api_key=openai_api_key)

# 1. 도구(Tool) 정의: AI에게 쥐어줄 '기억 버튼'
@tool
def save_profile(info: str):
    """
    사용자에 대한 중요한 정보(이름, 취미, 특징 등)를 저장할 때 사용합니다.
    단순한 대화나 인사는 저장하지 마세요.
    """
    print(f'저장한 정보 : {info}')
    # 이 함수는 실제로는 실행되지 않고, 스키마(껍데기)만 LLM에게 전달
    # 실제 저장 로직은 아래 'save_node'에서 store 객체를 이용해 수행
    return "saved"

tools = [save_profile]

model_with_tools = model.bind_tools(tools)

"""
    2. State 정의
"""
class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

"""
    3. Node 정의
"""
# [Node 1] 에이전트: 대화 및 판단
def agent_node(state: ChatState, config, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "profile")

    # 1. 저장된 기억을 조회해서 컨텍스트로 주입
    memories = store.search(namespace)
    if memories:
        info = "\n".join([f"- {m.value['data']}" for m in memories])
        system_msg = f"당신은 사용자의 기억을 담당하는 비서입니다.\n[기억된 정보]\n{info}"
    else:
        system_msg = "당신은 사용자의 기억을 담당하는 비서입니다."

    # 2. LLM 호출
    return {"messages": [model_with_tools.invoke([SystemMessage(content=system_msg)] + state["messages"])]}

# [Node 2] 저장 실행기: 실제 Store에 저장 (Action)
def save_node(state: ChatState, config, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    namespace = (user_id, "profile")

    # 에이전트가 보낸 '도구 호출' 메시지 가져오기
    last_message = state["messages"][-1]

    tool_outputs = []
    for tool_call in last_message.tool_calls:
        if tool_call["name"] == "save_profile":
            # AI가 저장하라고 한 정보
            info_to_save = tool_call["args"]["info"]

            print(f"\n💾 [System] AI의 요청으로 정보를 저장합니다: '{info_to_save}'")

            # [Store Write] 실제 저장 수행
            memory_id = str(uuid.uuid4())
            store.put(namespace, memory_id, {"data": info_to_save})

            # 도구 실행 결과 메시지 생성
            tool_outputs.append(
                ToolMessage(
                    content=f"정보 저장 완료: {info_to_save}",
                    tool_call_id=tool_call["id"]
                )
            )

    return {"messages": tool_outputs}

"""
    4. 그래프 생성
"""
workflow = StateGraph(ChatState)
workflow.add_node("agent", agent_node)
workflow.add_node("save_node", save_node)

workflow.add_edge(START, "agent")

# 조건부 함수
def should_continue(state: ChatState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "save_node"
    return END

# 조건부 엣지
workflow.add_conditional_edges(
    "agent",
    should_continue,
    ["save_node", END]
)

# save_node가 agent에게 보고 (엣지)
workflow.add_edge("save_node", "agent")

checkpointer = InMemorySaver()
store = InMemoryStore()
app = workflow.compile(checkpointer=checkpointer, store=store)

"""
    VS코드에서 그래프 확인을 못해서 파일로 떨굼
"""
try:
    with open("d:/test/langgraph/langgraph_study_03/study_05_graph.png", "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())
    print("그래프 이미지가 성공적으로 저장되었습니다.")
except Exception as e:
    print(f"이미지 생성 실패: {e}")
    
"""
    실행
"""
config = {"configurable": {"thread_id": "1", "user_id": "user-jay"}}

# '기억해'라고 강요하지 않아도, 문맥상 정보라고 판단되면 저장함
input1 = {"messages": [HumanMessage(content="안녕, 나는 샌프란시스코에 사는 Jay라고 해.")]}
resp1 = app.invoke(input1, config=config)
print(resp1)
print()
print(resp1['messages'][-1].content)
print()

config = {"configurable": {"thread_id": "2", "user_id": "user-jay"}}

input2 = {"messages": [HumanMessage(content="내 이름이 뭐고 어디 산다고 했지?")]}
resp2 = app.invoke(input2, config=config)
print(resp2['messages'][-1].content)