from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
import os
sec_key = os.getenv("HUGGINGFACE_API_KEY")
repo_id = "mistralai/Mistral-7B-Instruct-v0.2"
endpoint_url = "https://api-inference.huggingface.co/models/Qwen/QwQ-32B-Preview"
llm = HuggingFaceEndpoint(endpoint_url=endpoint_url, temperature=0.01,max_new_tokens=256)
#
# questions = "Who won the world cup in 2018?"

# print(llm.invoke(questions))
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "A chat between a curious user and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the user's questions.",
        ),
        ("user", "Human: {question}\nAssistant: "),
    ]
)

chain = prompt | llm | StrOutputParser()

response = chain.invoke({"question": "what is the capital of South Korea?"})
print(response)