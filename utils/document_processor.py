from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Changed this line
import tempfile
import os

def process_pdf(uploaded_file):
    """
    Process uploaded PDF file and return text chunks
    """
    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    
    # Load PDF
    loader = PyPDFLoader(tmp_file_path)
    documents = loader.load()
    
    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    
    # Clean up temp file
    os.unlink(tmp_file_path)
    
    return chunks
