from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from typing import List, Literal

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ============================================================
# 🧠 ORCHESTRATOR (THE BOSS) - STRICT + CALC VERSION
# ============================================================
class OrchestratorDecision(BaseModel):
    reasoning: str = Field(description="เหตุผลประกอบการตัดสินใจ")
    # [เพิ่ม] calculate เข้าไปในตัวเลือก
    next_action: Literal["rewrite_query", "decompose_query", "web_search", "calculate", "generate_answer", "chitchat"] = Field(
        description="เครื่องมือที่ต้องใช้ต่อไป"
    )

orchestrator_llm = llm.with_structured_output(OrchestratorDecision)

orchestrator_prompt = ChatPromptTemplate.from_template(
    """คุณคือ Orchestrator ผู้ควบคุมระบบ RAG (Strict Mode + Calculator)
    
    สถานะปัจจุบัน:
    - คำถามหลัก: {question}
    - Decompose แล้ว?: {is_decomposed}
    - Search แล้ว?: {is_searched}
    
    ประวัติการทำงาน (Scratchpad):
    {scratchpad}
    
    --- กฎการตัดสินใจ (เรียงตามความสำคัญ) ---
    1. **chitchat**: สำหรับคำทักทาย
    
    2. **calculate**: 
       - 🧮 **เลือกทันที** ถ้าเจอตัวเลขใน Scratchpad ที่พร้อมคำนวณแล้ว (เช่น เงินปันผล, ปีเกิด)
       - หรือถ้าเป็นโจทย์เลข
       - *แต่ถ้ายังไม่มีตัวเลข ให้ข้ามไป web_search*
    
    3. **web_search**:
       - 🚨 **MANDATORY:** ถ้า {is_decomposed} = YES และ {is_searched} = NO (แตกประเด็นแล้วแต่ยังไม่ค้น) -> ต้องเลือกอันนี้!
       - หรือถ้ายังไม่เคยค้นหาเลย ({is_searched} = NO)
       - ⛔️ ห้ามเลือกถ้า {is_searched} = YES (ค้นแล้วห้ามค้นซ้ำ ให้ไป Rewrite หรือ Generate)
       
    4. **generate_answer**: 
       - ✅ **HIGH PRIORITY:** ถ้าคำนวณเสร็จแล้ว (Calculated) ให้เลือกทันที
       - ✅ **HIGH PRIORITY:** ถ้า {is_searched} = YES (ค้นหาเสร็จแล้ว) และไม่มีอะไรต้องคำนวณ ให้เลือกข้อนี้!
       - ยกเว้นกรณีเดียวคือ ค้นแล้วได้ 0 เอกสาร (ไม่เจออะไรเลย) ถึงจะข้ามไปข้ออื่น
       - หรือถ้าระบบวนลูปทำซ้ำเดิมเกิน 3 รอบ ให้จบงานทันที
       
    5. **decompose_query**: 
       - เลือกเมื่อคำถามซับซ้อน/เปรียบเทียบ/มีหลายตัวแปร AND {is_decomposed} = NO
       - ถ้าเคยทำแล้ว ({is_decomposed} = YES) ห้ามทำซ้ำ
       
    6. **rewrite_query**: 
       - เลือกเฉพาะเมื่อ **ค้นหาแล้วไม่เจอข้อมูลเลย** (Search=YES แต่ Found 0 docs)
       - หรือคำถามอ่านไม่รู้เรื่องจริงๆ
    
    จงตัดสินใจอย่างฉลาดและเคร่งครัด (Strict Rules):"""
)
orchestrator_chain = orchestrator_prompt | orchestrator_llm

# --- Tools Chains ---
chitchat_chain = ChatPromptTemplate.from_template("ตอบกลับ: {question}") | llm | StrOutputParser()
qr_chain = ChatPromptTemplate.from_template("ปรับปรุงคำถาม: {question}") | llm | StrOutputParser()

class Decomposition(BaseModel):
    sub_queries: List[str] = Field(description="List of 3-5 sub-queries.")
qdp_chain = ChatPromptTemplate.from_template("แตกคำถาม: {question}") | llm.with_structured_output(Decomposition)

class GradeDocuments(BaseModel):
    binary_score: str = Field(description="'yes' or 'no'")
ds_chain = ChatPromptTemplate.from_messages([("human", "Doc: {document}\nQuery: {question}")]) | llm.with_structured_output(GradeDocuments)

ag_prompt = ChatPromptTemplate.from_template(
    """จงตอบคำถามหลัก โดยใช้ข้อมูลทั้งหมดที่รวบรวมมาได้
    
    คำถามหลัก: {question}
    
    ข้อมูลที่รวบรวมมา (Context):
    {context}
    
    คำตอบสุดท้าย (ภาษาไทย):
    - ถ้าเป็นคำถามเปรียบเทียบ ให้สรุปเป็นข้อๆ หรือตาราง
    - ถ้ามีตัวเลข ให้ระบุให้ชัดเจน"""
)
ag_chain = ag_prompt | llm | StrOutputParser()

# --- [เพิ่ม] Math Chain สำหรับแปลงโจทย์ ---
math_prompt = ChatPromptTemplate.from_template(
    """คุณคือเครื่องคิดเลข หน้าที่คือแปลงโจทย์เป็น 'นิพจน์ทางคณิตศาสตร์' (Numerical Expression) เท่านั้น
    
    กฎเหล็ก:
    1. ❌ ห้ามเขียน Code Python (ห้าม def, ห้าม print, ห้ามตัวแปร)
    2. ❌ ห้ามมีตัวหนังสือหรือคำอธิบาย
    3. ✅ ใช้ได้แค่ตัวเลขและเครื่องหมาย (+ - * / ( ) .)
    4. ✅ ดึงตัวเลขจาก Context มาใส่ในสูตรเลย
    
    ตัวอย่างที่ถูก: (1.20 + 10.50 + 0.75)
    ตัวอย่างที่ผิด: sum([1.20, ...])
    
    Context: {context}
    Question: {question}
    Expression:"""
)
math_chain = math_prompt | llm | StrOutputParser()