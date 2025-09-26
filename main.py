from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
# from langchain_core.chat_models import ChatOpenAI

load_dotenv()  # Carga las variables de entorno desde el archivo .env


def main():
    # print("Hello from langchain-course!")

    info = """
    Viktor Einar Gyökeres (Swedish: [ˈvɪ̌kːtɔr ˈjø̂ːkɛrɛs];[4][5] born 4 June 1998) is a Swedish professional footballer who plays as a striker for Premier League club Arsenal and the Sweden national team.

    Gyökeres made his professional debut with Swedish side Brommapojkarna in 2015, making over fifty appearances before joining Brighton & Hove Albion in 2018. He spent successive seasons on loan at St. Pauli, Swansea City, and Coventry City, joining the latter permanently in 2021.

    Sporting CP signed him in 2023 in a club-record transfer worth an initial €20 million. With them, he won two back-to-back Primeira Liga titles in 2024 and 2025, winning the Bola de Prata as the league's top scorer and the Player of the Year award in both seasons. In July 2025, he signed for Arsenal in a transfer worth €63.5 million (£54.8 million).

    Gyökeres represented Sweden at various youth levels and was the joint-top scorer at the 2017 UEFA European Under-19 Championship. He made his senior debut in 2019.
    """

    summary_template = """
    Given the information {info} about a person I want you to  create:
    1. A short summary
    2. Two interesting facts about the person
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["info"],
        template=summary_template,
    )

    # llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    llm = ChatOllama(model="gemma3:270m", temperature=0)
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"info": info})
    print(response.content)

if __name__ == "__main__":
    main()