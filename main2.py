# main2.py, como main.py pero utilizando .with_structured_output

from dotenv import load_dotenv

load_dotenv()

from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent

# from langchain_core.output_parsers.pydantic import PydanticOutputParser ### Parse response del llm a un objeto pydantic
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from prompt import REACT_PROMPT_WITH_FORMAT_EXAMPLES
from schemas import AgentResponse

tools = [TavilySearch()]

llm = ChatOpenAI(model="gpt-4", temperature=0)

# react_prompt = hub.pull("hwchase17/react")
# output_parser = PydanticOutputParser(pydantic_object=AgentResponse)

structured_llm = llm.with_structured_output(
    AgentResponse
)  # Muy sencillo, no hace falta prompt eng.
react_prompt_with_format_instructions = PromptTemplate(
    input_variables=["tool_names", "input", "agent_scratchpad"],
    template=REACT_PROMPT_WITH_FORMAT_EXAMPLES,
).partial(
    format_instructions=""
)  # Util porque tenemos parte de las variables que van al prompt pero no las formatted instructions.  Crea otro Pormpt template que solo falta esa input variable.


agent = create_react_agent(
    llm=llm, tools=tools, prompt=react_prompt_with_format_instructions
)

agent_executor = AgentExecutor(
    agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
)

extract_output = RunnableLambda(
    lambda x: x["output"]
)  # Extrae el output (output key) del dict que devuelve el agent executor
# parse_output = RunnableLambda(lambda x: output_parser.parse(x)) # Parsea el output del agente a un objeto pydantic
chain = (
    agent_executor | extract_output
)  # Cadena de ejecucion: primero el agente, luego extrae el output y luego parsea a pydantic
# Es mucho, pero se ve bien en langsmith


def main():
    result = chain.invoke(
        input={
            "input": "search for 3 job positions for  an ai engineer using langchain in Madrid on linkedin and list their details",
        }
    )
    print(result)


if __name__ == "__main__":
    main()
