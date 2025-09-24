import os

from dotenv import load_dotenv

load_dotenv()  # Carga las variables de entorno desde el archivo .env


def main():
    print("Hello from langchain-course!")
    print(os.environ.get("OPENAI_API_KEY"))


if __name__ == "__main__":
    main()
