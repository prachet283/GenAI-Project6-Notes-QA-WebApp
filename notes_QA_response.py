from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
import streamlit as st

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id='mistralai/Mistral-7B-Instruct-v0.2',
    task='text-generation'
)

model = ChatHuggingFace(llm = llm)

prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following text\n.{text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate a 5 short Question Answers from the following text\n. {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz in the single document.\n notes -> {notes} and quiz -> {quiz}',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model | parser
})



merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

st.header("Short Notes and Quiz Response")
user_input = st.text_input("Please provide Content")

if st.button("Generate"):
    result = chain.invoke({'text':user_input})
    st.write(result)
