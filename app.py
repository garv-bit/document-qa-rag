import streamlit as st
from dotenv import load_dotenv
import os

# Load environment variables FIRST
load_dotenv()

# Verify API key
if not os.getenv("OPENAI_API_KEY"):
    st.error("⚠️ API key not found! Please check your .env file")
    st.stop()

from utils.document_processor import process_pdf
from utils.vector_store import create_vector_store
from utils.qa_chain import create_qa_chain, get_answer

# Page config
st.set_page_config(
    page_title="Smart Document Q&A", 
    page_icon="📄", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stChatMessage {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">📄 Smart Document Q&A</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload any PDF and chat with it using AI</p>', unsafe_allow_html=True)

# Initialize session state
if 'processed' not in st.session_state:
    st.session_state.processed = False
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'doc_name' not in st.session_state:
    st.session_state.doc_name = None

# Sidebar
with st.sidebar:
    st.markdown("## 📚 About")
    st.info("""
    This app uses **RAG (Retrieval Augmented Generation)** to answer questions about your documents.
    
    **Technologies:**
    - LangChain for RAG pipeline
    - Groq (Llama 3.3) for LLM
    - ChromaDB for vector storage
    - HuggingFace for embeddings
    """)
    
    st.markdown("---")
    st.markdown("## 📖 How to Use")
    st.markdown("""
    1. 📤 Upload a PDF document
    2. ⚙️ Click 'Process Document'
    3. 💬 Ask questions in the chat
    4. 🔍 View sources for answers
    """)
    
    if st.session_state.processed:
        st.markdown("---")
        st.markdown("## 🛠️ Actions")
        
        if st.session_state.doc_name:
            st.success(f"📄 **Current:** {st.session_state.doc_name}")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 New Doc", use_container_width=True):
                st.session_state.processed = False
                st.session_state.qa_chain = None
                st.session_state.chat_history = []
                st.session_state.doc_name = None
                st.rerun()
        
        with col2:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
        
        st.markdown("---")
        st.markdown(f"**💬 Messages:** {len(st.session_state.chat_history)}")

# Main content
if not st.session_state.processed:
    # Upload section
    st.markdown("### 📤 Upload Your Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file", 
        type=['pdf'],
        help="Upload any PDF document (max 200MB)"
    )
    
    if uploaded_file is not None:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("⚙️ Process Document", type="primary", use_container_width=True):
                with st.spinner("🔄 Processing your document..."):
                    try:
                        # Process PDF
                        chunks = process_pdf(uploaded_file)
                        st.success(f"✅ Document split into {len(chunks)} chunks")
                        
                        # Create vector store
                        with st.spinner("🧠 Creating embeddings..."):
                            vector_store = create_vector_store(chunks)
                            st.success("✅ Embeddings created!")
                        
                        # Create QA chain
                        st.session_state.qa_chain = create_qa_chain(vector_store)
                        st.session_state.processed = True
                        st.session_state.doc_name = uploaded_file.name
                        st.balloons()
                        st.success("🎉 Ready to answer questions!")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Error processing document: {str(e)}")
else:
    # Chat interface
    st.markdown("### 💬 Chat with Your Document")
    
    # Display chat history
    for i, chat in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.markdown(chat["question"])
        with st.chat_message("assistant"):
            st.markdown(chat["answer"])
    
    # Question input
    question = st.chat_input("Ask anything about your document...")
    
    if question:
        # Add user message
        with st.chat_message("user"):
            st.markdown(question)
        
        # Get and display answer
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    result = get_answer(st.session_state.qa_chain, question)
                    st.markdown(result["answer"])
                    
                    # Show sources
                    with st.expander("📚 View Source Excerpts"):
                        for i, doc in enumerate(result["sources"], 1):
                            st.markdown(f"**📄 Source {i}:**")
                            st.text(doc.page_content[:400] + "...")
                            if i < len(result["sources"]):
                                st.markdown("---")
                    
                    # Add to history
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": result["answer"]
                    })
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>Built with Streamlit, LangChain, and Groq • RAG System</p>",
    unsafe_allow_html=True
)