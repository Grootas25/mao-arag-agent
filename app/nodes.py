import asyncio
import time
import re
from app.state import AgentState
from app.tools import web_search_tool, calculator_tool, retriever_tool
from app.chains import (
    orchestrator_chain, chitchat_chain, qr_chain, 
    qdp_chain, ds_chain, ag_chain, math_chain
)
from langchain_core.documents import Document

def update_scratchpad(state, msg):
    cur = state.get("scratchpad", []) or []
    cur.append(msg)
    return cur

def update_flag(state, key, val=True):
    flags = state.get("status_flags", {}) or {}
    flags[key] = val
    return flags

# --- Nodes ---
def orchestrator_node(state: AgentState):
    print(f"\n🧠 ORCHESTRATOR: คิด...")
    scratchpad = state.get("scratchpad", []) or ["Start"]
    flags = state.get("status_flags", {})
    
    is_searched = flags.get("searched", False)
    is_decomposed = flags.get("decomposed", False)
    
    result = orchestrator_chain.invoke({
        "question": state["original_question"],
        "scratchpad": "\n".join(scratchpad),
        "is_decomposed": "YES" if is_decomposed else "NO",
        "is_searched": "YES" if is_searched else "NO"
    })
    
    action = result.next_action
    reasoning = result.reasoning
    
    # Hard Logic Override
    if action == "web_search" and is_searched:
        print(f"   ⚠️ ALERT: AI พยายามค้นซ้ำ ({reasoning}) -> ⛔️ BLOCKED!")
        sp_text = " ".join(scratchpad)
        if re.search(r'\d{4}', sp_text): 
            print("   🔀 Force Switching to: CALCULATE")
            action = "calculate"
        elif not is_decomposed:
            print("   🔀 Force Switching to: DECOMPOSE_QUERY")
            action = "decompose_query"
        else:
            print("   🔀 Force Switching to: GENERATE_ANSWER")
            action = "generate_answer"
    elif action == "decompose_query" and is_decomposed:
        print(f"   ⚠️ ALERT: AI พยายามแตกประเด็นซ้ำ -> ⛔️ BLOCKED!")
        action = "generate_answer"

    print(f"   -> Final Action: {action.upper()}")
    return {"next_action": action, "steps_count": state.get("steps_count", 0) + 1}

def chitchat_node(state: AgentState):
    return {"final_answer": chitchat_chain.invoke({"question": state["original_question"]})}

def qr_node(state: AgentState):
    new_q = qr_chain.invoke({"question": state["original_question"]})
    flags = update_flag(state, "rewritten", True)
    flags["searched"] = False 
    return {"refined_query": new_q, "scratchpad": update_scratchpad(state, f"✅ Rewrite: {new_q}"), "status_flags": flags}

def qdp_node(state: AgentState):
    res = qdp_chain.invoke({"question": state.get("refined_query") or state["original_question"]})
    flags = update_flag(state, "decomposed", True)
    flags["searched"] = False
    return {"sub_queries": res.sub_queries, "scratchpad": update_scratchpad(state, f"✅ Decomposed: {res.sub_queries}"), "status_flags": flags}

# --- [UPDATED] Search Node with Document Selector (DS) ---
async def search_node(state: AgentState):
    print(f"\n🌐 SEARCH: ค้นหาข้อมูล (Hybrid) + คัดกรอง (DS)...")
    queries = state.get("sub_queries") or ([state["refined_query"]] if state.get("refined_query") else [state["original_question"]])
    
    async def do_search_and_select(q):
        raw_docs = []
        # 1. Retrieve
        try:
            local_res = await retriever_tool.ainvoke(q)
            if local_res: 
                for d in local_res: d.metadata["source"] = "LocalDB"
                raw_docs.extend(local_res)
        except: pass
        
        try:
            web_res = await web_search_tool.ainvoke({"query": q})
            if isinstance(web_res, list):
                web_docs = [Document(page_content=r.get("content", ""), metadata={"source": "Web"}) for r in web_res]
                raw_docs.extend(web_docs)
        except: pass
        
        # 2. Document Selection (DS) - เติมส่วนนี้
        selected_docs = []
        if raw_docs:
            # ใช้ Async loop เพื่อคัดกรองเร็วๆ
            async def grade_doc(doc):
                try:
                    score = await ds_chain.ainvoke({"question": q, "document": doc.page_content})
                    if score.binary_score == "yes":
                        return doc
                except: pass
                return None

            # รัน Grader พร้อมกันทุกไฟล์
            graded_results = await asyncio.gather(*[grade_doc(d) for d in raw_docs])
            selected_docs = [d for d in graded_results if d is not None]
            
            print(f"   -> Query: '{q[:15]}...' | Found: {len(raw_docs)} | Selected: {len(selected_docs)} docs")
        
        return selected_docs

    # รันทุก Query พร้อมกัน
    results_list = await asyncio.gather(*[do_search_and_select(q) for q in queries])
    
    current_map = state.get("relevant_docs_map", {}) or {}
    total_selected = 0
    content_snippet = []
    
    for i, q in enumerate(queries):
        docs = results_list[i]
        if docs:
            current_map[q] = docs
            total_selected += len(docs)
            for d in docs[:1]: 
                content_snippet.append(f"[{d.metadata.get('source')}] {d.page_content[:100]}...")

    snippet_text = " | ".join(content_snippet[:3])
    log_msg = f"✅ Searched & Selected. kept {total_selected} docs. Snippets: {snippet_text}"
    
    return {
        "relevant_docs_map": current_map,
        "scratchpad": update_scratchpad(state, log_msg),
        "status_flags": update_flag(state, "searched", True)
    }

def calculate_node(state: AgentState):
    print(f"\n🧮 CALCULATE...")
    docs_map = state.get("relevant_docs_map", {})
    ctx = "".join([d.page_content for q in docs_map for d in docs_map[q]])
    expr = math_chain.invoke({"context": ctx, "question": state["original_question"]})
    res = calculator_tool.invoke(expr)
    print(f"   -> {expr} = {res}")
    return {"scratchpad": update_scratchpad(state, f"✅ Calculated: {expr} = {res}")}

def generate_node(state: AgentState):
    print(f"\n📝 GENERATE...")
    docs_map = state.get("relevant_docs_map", {})
    ctx = ""
    for q, docs in docs_map.items():
        for d in docs: ctx += f"\n[{d.metadata.get('source','Unknown')}] {d.page_content}"
    
    sp = state.get("scratchpad", [])
    calc = next((s for s in reversed(sp) if "Calculated" in s), "")
    if calc: ctx += f"\n\n[MATH RESULT]: {calc}"
    
    ans = ag_chain.invoke({"question": state["original_question"], "context": ctx})
    return {"final_answer": ans}

def calculate_reward_node(state: AgentState):
    end_time = time.time()
    start_time = state.get("start_time", end_time)
    latency = end_time - start_time
    steps = state.get("steps_count", 0)
    reward = 10.0 - (steps * 0.5) - (latency * 0.1)
    return {"final_reward": reward, "reward_detail": f"Base(10)-Stp({steps}x0.5)-Lat({latency:.2f}x0.1)"}