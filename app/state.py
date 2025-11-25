from typing import TypedDict, List, Dict, Any
from langchain_core.documents import Document

class AgentState(TypedDict):
    original_question: str
    
    # --- Memory ---
    scratchpad: List[str] 
    
    # --- Status Flags (ตัวกันลืม) ---
    # เก็บสถานะเป็น Dict เช่น {"decomposed": True, "searched": False}
    status_flags: Dict[str, bool]
    
    # --- Data Slots ---
    refined_query: str           
    sub_queries: List[str]       
    relevant_docs_map: dict      
    final_answer: str            
    
    # --- Control Flow ---
    next_action: str
    
    # --- RL Metrics ---
    start_time: float
    steps_count: int
    final_reward: float
    reward_detail: str  