from langchain_huggingface import HuggingFaceEndpoint
# import LLMChain
from langchain import LLMChain
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()
import os
sec_key = os.getenv("HUGGINGFACE_API_KEY")
repo_id = "mistralai/Mistral-7B-Instruct-v0.2"
llm = HuggingFaceEndpoint(repo_id=repo_id, temperature=0.5)

# questions = "Who won the world cup in 2018?"
#
# print(llm.invoke(questions))
template = "Translate only this sentence to Bangla: {text}"
prompt = PromptTemplate(input_variables=["text"], template=template)

# Format the prompt with input
formatted_prompt = prompt.format(text="How are you?")
print(formatted_prompt)
print(llm.invoke(formatted_prompt))