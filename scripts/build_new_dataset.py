import json
import time
import os
from groq import Groq
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
INPUT_FILE = "data/Sentences_75Agree.txt"
OUTPUT_FILE = "data/finetune_dataset_Gem-1.5.jsonl"
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise SystemExit("GROQ_API_KEY is not set. Add it to your .env file.")

client = Groq(api_key=API_KEY)
model = "llama-3.3-70b-versatile"

def get_teacher_analysis(text, original_label):
    prompt = f"""
    Role: You are a Senior Quantitative Analyst for a high-frequency trading firm.
    Task: Score the sentiment of the following news headline based on its likely impact on the stock price.

    HEADLINES: "{text}"
    ORIGINAL LABEL: {original_label} (Reference only)

    Scoring Guidelines (The "Impact Scale"):
    - Range: -1.0 to 1.0 (Continuous Float).
    - 0.00: Strictly neutral (e.g., "Board meeting set for Tuesday", "Stock unchanged").
    - +/- 0.1 to 0.3: Minor operational news (e.g., "Sales rose 1%", "New manager appointed").
    - +/- 0.4 to 0.6: Material financial impact (e.g., "Profits up 10%", "Contract won").
    - +/- 0.7 to 0.9: Major market mover (e.g., "Profits doubled", "Competitor acquired").
    - +/- 1.0: Catastrophic/Revolutionary (e.g., "Bankruptcy", "Cure for cancer discovered").

    CRITICAL INSTRUCTIONS:
    1. Analyze **Intensity**: "Surged" > "Rose" > "Edged up". Reflect this in your score (e.g., 0.85 vs 0.60 vs 0.15).
    2. Analyze **Magnitude**: "Profit up 50%" > "Profit up 5%".
    3. Use the entire float spectrum. Do not round to nearest 0.5. Give me 0.12, 0.67, 0.93, etc.

    Output JSON ONLY:
    {{
        "sentiment_score": 0.00,
        "confidence": 0.00,
        "rationale": "Concise (max 15 words) explanation of why this specific score was chosen."
    }}
    """
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a JSON-only financial analysis engine."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1, # Low temp = consistent, logical scores
            max_tokens=150,
            response_format={"type": "json_object"} # Forces valid JSON
        )
        
        return json.loads(completion.choices[0].message.content)

    except Exception as e:
        print(f"⚠️ Error: {e}")
        return None

def build_dataset():
    if not os.path.exists(INPUT_FILE):
        print("❌ Input file not found.")
        return

    # Read data
    with open(INPUT_FILE, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    print(f"🚀 GROQ TEACHER: Analyzing {len(lines)} headlines with {model}...")
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f_out:
        # We can go faster than Gemini!
        for line in tqdm(lines):
            if "@" not in line: continue
            
            parts = line.strip().rsplit("@", 1)
            text = parts[0].strip()
            label = parts[1]

            # 1. Get Score
            analysis = get_teacher_analysis(text, label)
            
            if analysis:
                # 2. Save
                entry = {
                    "instruction": "Analyze the financial sentiment of this headline.",
                    "input": text,
                    "output": json.dumps(analysis)
                }
                f_out.write(json.dumps(entry) + "\n")
                
                # Groq has a rate limit of ~30 requests/minute on the free tier.
                # Sleeping 2 seconds keeps us safe (30 RPM).
                time.sleep(2.0)

    print(f"\n✅ DONE! Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    build_dataset()