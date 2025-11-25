import asyncio
import os
import sys
import time
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.graph import app

async def main():
    print("--- 🧠 MAO-ARAG System (Ultimate Version) ---")
    
    # เลือกข้อใดข้อหนึ่งเพื่อทดสอบความโหด
    
    # ข้อ 1: บอลโลก + ภูมิศาสตร์
    # my_question = "คำนวณความหนาแน่นประชากร (คนต่อ ตร.กม.) ของประเทศที่ได้แชมป์ฟุตบอลโลกปี 2022 แล้วนำตัวเลขนั้นไปคูณกับอายุปัจจุบันของกัปตันทีมชาตินั้น จะได้ผลลัพธ์เท่าไหร่"
    
    # ข้อ 2: วิทยาศาสตร์ (แนะนำ!)
    # my_question = "เอาเลขอะตอมของธาตุที่ตั้งชื่อตามชื่อประเทศบ้านเกิดของ Marie Curie มาบวกกับเลขอะตอมของธาตุที่ใช้ทำไส้หลอดไฟแบบเก่า แล้วหารด้วยจำนวนคนที่เคยไปเหยียบดวงจันทร์"
    my_question = input('Question :--->')
    # ข้อ 3: ธุรกิจ
    # my_question = "ถ้านำราคาเปิดตัว iPhone รุ่นแรก (8GB) ในสหรัฐฯ มาคูณกับจำนวนปีที่ Tim Cook ดำรงตำแหน่ง CEO Apple (นับถึงปี 2024) จะได้ตัวเลขเท่าไหร่"

    print(f"\n❓ Question: {my_question}")
    
    try:
        start_ts = time.time()
        inputs = {
            "original_question": my_question,
            "start_time": start_ts,
            "steps_count": 0
        }
        
        # Config recursion limit
        config = {"recursion_limit": 50}
        
        result = await app.ainvoke(inputs, config=config)
        
        print("\n" + "="*50)
        print("💡 FINAL ANSWER:")
        print("="*50)
        print(result['final_answer'])
        print("="*50)
        
        print("\n📊 PERFORMANCE REPORT")
        print(f"   Reward Score: {result.get('final_reward', 0):.2f}")
        print("="*50)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    asyncio.run(main())