from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

import os



def create_groq_client(llm_name):
    return ChatGroq(
        model=llm_name,
        temperature=0.0,
    )

