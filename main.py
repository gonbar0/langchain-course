from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import render_text_description
from langchain.agents import tool

load_dotenv() #Para guardarlas variables del .env en el entorno

@tool # No longer a function. It is a structured tool
def get_text_length(text: str) -> int:
    '''Returns the length of the given text.'''
    print(f"Calculating length of text: {text=}")
    text = text.strip("'\n").strip('"') #stripping away non alphanumeric characters just in case
    return len(text)

if __name__ == "__main__":
    print("Hello ReAct LangChain!")
    tools = [get_text_length] # list of langchain tools, that are going to be used by the agent
    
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
    Thought
    """

prompt = PromptTemplate.from_template(template).partial(
    tools=render_text_description(tools), tool_names=", ".join(tool.name for tool in tools)
    )

llm = ChatOpenAI(temperature=0, stop=["\nObservation"]) # Con otros modelos usar model_kwargs={"stop": ["\nObservation","Observation"]}
# Forzamos que pare el modelo cuando tenga la observation, cuando lea ese token. Sino, se queda en bucle alucinando.
# Si no ponemos ese token de stop, adivinaría una palabra tras otra y no pararía nunca.
# Si no se especifica el modelo usa gpt-3.5-turbo por defecto