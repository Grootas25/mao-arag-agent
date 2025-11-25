import os
import warnings
import glob
# --- Import มาตรฐาน (ห้ามมี from app.nodes ... เด็ดขาด) ---
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_community.document_loaders import TextLoader, PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from langchain_community.tools.tavily_search import TavilySearchResults

# ============================================================
# 1. Vector DB Setup (Smart Ingestion)
# ============================================================
def setup_vector_db():
    persist_directory = "./chroma_db"
    data_directory = "./data" 
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # เช็คว่ามี Database หรือยัง?
    if not os.path.exists(persist_directory):
        print(f"--- 📂 Creating New Vector DB from '{data_directory}' ---")
        
        documents = []
        
        # ตรวจสอบและโหลดไฟล์
        if os.path.exists(data_directory):
            # 1. โหลดไฟล์ .txt
            txt_files = glob.glob(os.path.join(data_directory, "*.txt"))
            if txt_files:
                print(f"   ...Found {len(txt_files)} .txt files")
                txt_loader = DirectoryLoader(data_directory, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
                documents.extend(txt_loader.load())
            
            # 2. โหลดไฟล์ .pdf
            pdf_files = glob.glob(os.path.join(data_directory, "*.pdf"))
            if pdf_files:
                print(f"   ...Found {len(pdf_files)} .pdf files")
                pdf_loader = DirectoryLoader(data_directory, glob="**/*.pdf", loader_cls=PyPDFLoader)
                documents.extend(pdf_loader.load())

        # ถ้าไม่มีเอกสารเลย ให้ใส่ Dummy Data กัน Error
        if not documents:
            print("   ⚠️ No documents loaded! Using dummy data.")
            vectorstore = Chroma.from_texts(
                texts=["MAO-ARAG System is ready."], 
                embedding=embeddings, 
                collection_name="mao_arag", 
                persist_directory=persist_directory
            )
            return vectorstore.as_retriever(search_kwargs={"k": 2})

        # 3. หั่นเอกสาร (Chunking)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        print(f"   ✅ Successfully Loaded {len(documents)} docs, Split into {len(splits)} chunks.")
        
        # 4. บันทึก (Embed & Save)
        vectorstore = Chroma.from_documents(
            documents=splits, 
            embedding=embeddings, 
            collection_name="mao_arag", 
            persist_directory=persist_directory
        )
    else:
        vectorstore = Chroma(
            persist_directory=persist_directory, 
            embedding_function=embeddings, 
            collection_name="mao_arag"
        )
        
    return vectorstore.as_retriever(search_kwargs={"k": 3})

# สร้างตัวแปร Retriever (Nodes จะมาเรียกใช้ตัวนี้)
retriever_tool = setup_vector_db()

# ============================================================
# 2. Web Search Tool
# ============================================================
web_search_tool = TavilySearchResults(k=3)

# ============================================================
# 3. Calculator Tool (Fixed Docstring & Logic)
# ============================================================
@tool
def calculator_tool(expression: str) -> str:
    """Calculate math expression. Input: string like '2024 - 1980'."""
    try:
        # ล้าง Code Block ถ้ามี
        clean_expr = expression.replace("```python", "").replace("```", "").strip()
        # อนุญาตแค่ตัวเลขและเครื่องหมาย
        allowed = "0123456789+-*/(). "
        filtered_expr = "".join([c for c in clean_expr if c in allowed])
        
        if not filtered_expr.strip(): return "Error: No valid expression"
        return f"{eval(filtered_expr)}"
    except Exception as e: return f"Error: {e}"