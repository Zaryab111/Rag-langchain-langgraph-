from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    print(f"TOOL CALLED: {city}")
    return f"It's always sunny in {city}."


model = ChatOllama(
    model="llama3.2:1b",
    temperature=0,
)

print("Model:", model)
print("bind_tools:", hasattr(model, "bind_tools"))

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="""
You are a helpful assistant.

IMPORTANT:
- If the user asks about weather, you MUST call the get_weather tool.
- Never answer weather questions yourself.
""",
)

response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "What's the weather in Tokyo?"
            }
        ]
    }
)

print("\nFinal Response:")
print(response["messages"][-1].content)