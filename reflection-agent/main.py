from typing import TypedDict, Annotated

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from chains import generate_chain, reflect_chain


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessageGraph):
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageGraph):
    # Give the reviewer the facts and the latest draft in one user message.
    request = state["messages"][0].content
    draft = state["messages"][-1].content
    review_input = HumanMessage(content=f"{request}\n\nDraft to review:\n{draft}")
    res = reflect_chain.invoke({"messages": [review_input]})
    return {"messages": [HumanMessage(content=res.content)]}


builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)


def should_continue(state: MessageGraph):
    if len(state["messages"]) > 4:
        return END
    return REFLECT


builder.add_conditional_edges(GENERATE, should_continue, [REFLECT, END])
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
# graph.get_graph().print_ascii()

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="Improve this CV bullet: 'I made an agent with LangGraph.' "
        "Facts: Python, LangGraph, LangChain, local Qwen3 8B with Ollama. "
        "The agent writes a text, reviews it, and rewrites it."
            )
        ]
    }
    response = graph.invoke(inputs)
    print(response)