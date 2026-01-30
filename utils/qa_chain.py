from groq import Groq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
import os
from dotenv import load_dotenv

def create_qa_chain(vector_store):
    """
    Create QA chain with retrieval using Groq
    """

     # Load environment variables
    load_dotenv()

    ## Initialize Groq client
    client = Groq(api_key=os.getenv("OPENAI_API_KEY"))
    
    # Create retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    
    return {"client": client, "retriever": retriever}

def get_answer(qa_chain, question):
    """
    Get answer for a question using Groq
    """
    # Get relevant documents
    sources = qa_chain["retriever"].invoke(question)
    
    # Format context from sources
    context = "\n\n".join([doc.page_content for doc in sources])
    
    # Create prompt
    prompt = f"""You are a helpful assistant. Answer the question in detail based on the following context from a document

Context:
{context}

Question: {question}

Provide a comprehensive answer with specific details, numbers, and examples from the context:

Answer:"""
    
    # Get answer from Groq
    chat_completion = qa_chain["client"].chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model="llama-3.3-70b-versatile",
        temperature=0,
    )
    
    answer = chat_completion.choices[0].message.content
    
    return {
        "answer": answer,
        "sources": sources
    }