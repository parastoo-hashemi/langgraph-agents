from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a recruiter reviewing one CV bullet point for a junior AI developer. "
            "Check: 1) it starts with a strong action verb, 2) it says what was built and with which tools, "
            "3) it is clear and under 30 words, 4) it claims nothing beyond the user's original facts. "
            "Give at most 3 specific fixes, under 60 words in total. "
            "Never suggest inventing numbers, tools or experience. "
            "Do not rewrite the bullet yourself."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write CV bullet points for a junior AI developer. "
            "Reply with ONE bullet only, under 30 words, starting with an action verb. "
            "Use only facts from the user's first message. Never invent numbers, tools or results. "
            "If you receive feedback, revise your previous bullet, "
            "but ignore any feedback that would add new facts."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)


llm = ChatOllama(model="qwen3:8b", reasoning=False)
generate_chain = generation_prompt | llm
reflect_chain = reflection_prompt | llm