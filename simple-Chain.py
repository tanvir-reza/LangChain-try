from langchain_huggingface import HuggingFaceEndpoint
# import LLMChain
# from langchain import LLMChain
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_community.llms import HuggingFaceHub
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableSequence
load_dotenv()
import os
sec_key = os.getenv("HUGGINGFACE_API_KEY")
repo_id = "mistralai/Mistral-7B-Instruct-v0.2"
llm = HuggingFaceEndpoint(repo_id=repo_id, temperature=0.5)

description_prompt = PromptTemplate(template="Describe the product: {product}", input_variables=["product"])
translate_prompt = PromptTemplate(template="Translate this to French: {description}", input_variables=["description"])

# Combine tasks using RunnableSequence
chain = RunnableSequence([
    description_prompt | llm,
    translate_prompt | llm
])

# Run the chain
result = chain.invoke({"product": "Smartphone with a high-resolution camera and long battery life."})
print(result)