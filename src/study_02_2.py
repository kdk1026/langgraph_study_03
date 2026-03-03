import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage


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
def chatbot_node(state: ChatState):
    return {"messages": [model.invoke(state["messages"])]}

"""
    4. 그래프 생성
"""
workflow = StateGraph(ChatState)

workflow.add_node("chatbot", chatbot_node)

workflow.add_edge(START, "chatbot")
workflow.add_edge("chatbot", END)

memory = InMemorySaver()

app = workflow.compile(checkpointer=memory)

"""
    VS코드에서 그래프 확인을 못해서 파일로 떨굼
"""
try:
    with open("d:/test/langgraph/langgraph_study_03/study_01_graph.png", "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())
    print("그래프 이미지가 성공적으로 저장되었습니다.")
except Exception as e:
    print(f"이미지 생성 실패: {e}")

"""
    실행
"""
config_1 = {"configurable": {"thread_id": "1"}}

input_msg1 = {"messages": [HumanMessage(content="안녕? 내 이름은 Jay야.")]}
response1 = app.invoke(input_msg1, config=config_1)
print(response1)
print()
print(response1['messages'][-1].content)

print()

input_msg2 = {"messages": [HumanMessage(content="내 이름이 뭐라고?")]}
response2 = app.invoke(input_msg2, config=config_1)
print(response2)
print()
print(response2['messages'][-1].content)

print()

config_2 = {"configurable": {"thread_id": "2"}}

input_msg3 = {"messages": [HumanMessage(content="내 이름이 뭐라고?")]}
response3 = app.invoke(input_msg3, config=config_2)
print(response3['messages'][-1].content)

print()

"""
    get_state_history
"""
history = list(app.get_state_history(config_1))
print(history)
print()

print(history[1])
print()

for i, snapshot in enumerate(history):
    print(f"\n[Snapshot {i}]")
    print(f" - Created At: {snapshot.created_at}") # 생성 시간

    # 해당 시점의 대화 내용
    msgs = snapshot.values.get("messages", [])
    if msgs:
        last_msg = msgs[-1]
        sender = "AI" if last_msg.type == "ai" else "User"
        print(f" - 마지막 대화: [{sender}] {last_msg.content}")
    else:
        print(" - (대화 시작 전 초기 상태)")

    print(f" - Next: {snapshot.next}") # 다음 행선지 단계 정보
    print(f" - Metadata: {snapshot.metadata}") # 단계 정보 (step, source 등)