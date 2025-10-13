from typing import Union

from dotenv import load_dotenv
from langchain.agents import tool
from langchain.agents.format_scratchpad import format_log_to_str
from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import render_text_description
from langchain_openai import ChatOpenAI

from callbacks import AgentCallbackHandler

load_dotenv()  # Para guardarlas variables del .env en el entorno


@tool  # No longer a function. It is a structured tool
def get_text_length(text: str) -> int:
    """Returns the length of the given text."""
    print(f"get_text_length called with {text=}")
    text = text.strip("'\n").strip(
        '"'
    )  # stripping away non alphanumeric characters just in case
    return len(text)


def find_tool_by_name(tools: list[tool], name: str) -> tool:
    for tool in tools:
        if tool.name == name:
            return tool
    raise ValueError(f"No tool found with name {name}")


if __name__ == "__main__":

    tools = [
        get_text_length
    ]  # list of langchain tools, that are going to be used by the agent

    template = """ 
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!

    Question: {input}
    Thought: {agent_scratchpad} 
    """

# Thought: This is where the agent will keep its intermediate thoughts, history and information.

prompt = PromptTemplate.from_template(template).partial(
    tools=render_text_description(tools),
    tool_names=", ".join(tool.name for tool in tools),
)

llm = ChatOpenAI(
    temperature=0,
    stop=["Observation:", "\nObservation:"],
    callbacks=[AgentCallbackHandler()],
)  # Con otros modelos usar model_kwargs={"stop": ["\nObservation","Observation"]}
# Forzamos que pare el modelo cuando tenga la observation, cuando lea ese token. Sino, se queda en bucle alucinando.
# Si no ponemos ese token de stop, adivinaría una palabra tras otra y no pararía nunca.
# Si no se especifica el modelo usa gpt-3.5-turbo por defectoç

intermediate_steps = (
    []
)  # Aquí se van a ir guardando los pasos intermedios del agente. Lista vacía al principio

agent = (
    {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_log_to_str(x["agent_scratchpad"]),
    }
    | prompt
    | llm
    | ReActSingleInputOutputParser()
)  # output del modelo a ese parser
# | Pipeline operator, lo que sale del prompt va al llm
# El input del agente es un diccionario con la key que es "input", que es lo que espera el prompt

agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
    {
        "input": "What is the length in characters of the text Bird?",
        "agent_scratchpad": intermediate_steps,
    }
)
print(agent_step)

if isinstance(
    agent_step, AgentAction
):  # Si el agente ha decidido hacer una acción, loop hasta que termine
    tool_name = agent_step.tool
    tool_to_use = find_tool_by_name(tools, tool_name)
    tool_input = agent_step.tool_input

    observation = tool_to_use.func(
        str(tool_input)
    )  # Llamada a la función de la herramienta
    print(f"Observation: {observation=}")
    intermediate_steps.append(
        (agent_step, str(observation))
    )  # Append the action and observation to the intermediate steps

agent_step: Union[AgentAction, AgentFinish] = (
    agent.invoke(  # AgentAction holds the action the agent decided to take
        {
            "input": "What is the length in characters of the text Bird?",
            "agent_scratchpad": intermediate_steps,
        }
    )
)

if isinstance(agent_step, AgentFinish):
    print(f"Final Answer: {agent_step.return_values}")
