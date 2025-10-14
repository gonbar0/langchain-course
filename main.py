from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

load_dotenv()


@tool
def multiply(x: float, y: float) -> float:
    """Multiplies two numbers."""
    return x * y


if __name__ == "__main__":
    llm = ChatOpenAI(temperature=0)
    search = TavilySearch()

    tools = [multiply, search]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant that can perform calculations and search the web for information.",
            ),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )

    agent = create_tool_calling_agent(llm, tools, prompt=prompt)
    agent_executor = AgentExecutor.from_agent_and_tools(
        agent=agent, tools=tools, verbose=True
    )

    query = {"input": "What is the product of 12.5 and 4? Also, what is the weather in London right now and compare it with the weather in Madrid? Output in Celcius."}
    response = agent_executor.invoke(query)
    print(response)
