from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)
prompt = ChatPromptTemplate.from_template(
    "explain{RAG}in simple hindi words."
)
chain = prompt | llm
result = chain.invoke(
    {"RAG": "retrieval augmented generation"}
)
print(result.content)
