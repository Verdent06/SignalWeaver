"""Build Alpaca-style JSONL from the 3,454 labeled Financial PhraseBank lines.

Output (`data/finetune_dataset.jsonl`) is the instruction set for the
Llama 3.1 8B LoRA fine-tune (Unsloth). That training run is separate from
the lightweight classifier the API serves by default.
"""
import json
import random

INPUT_FILE = "data/Sentences_75Agree.txt"
OUTPUT_FILE = "data/finetune_dataset.jsonl"

def prepare_data():
    print(f"Reading from {INPUT_FILE}...")
    
    with open(INPUT_FILE, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
        
    training_data = []
    
    for line in lines:
        try:
            if "@" not in line: continue
            text, label = line.strip().rsplit("@", 1)
            
            score = 0.0
            rationale = "Neutral market event."
            
            if label == "positive":
                score = 0.8
                rationale = "Positive indicator for growth or profitability."
            elif label == "negative":
                score = -0.8
                rationale = "Negative indicator showing risk or decline."
            
            # The Training Prompt Format (Alpaca/Instruction Style)
            # This teaches the model: "When you see this Instruction, output this JSON"
            entry = {
                "instruction": "Analyze the financial sentiment of this headline. Return JSON.",
                "input": text.strip(),
                "output": json.dumps({
                    "sentiment_label": label.capitalize(),
                    "sentiment_score": score,
                    "confidence": 0.95,
                    "rationale": rationale
                })
            }
            
            training_data.append(entry)
            
        except Exception as e:
            print(f"Skipping line: {line[:20]}... Error: {e}")

    # Shuffle to prevent ordering bias
    random.shuffle(training_data)
    
    # Save
    with open(OUTPUT_FILE, "w") as f:
        for entry in training_data:
            f.write(json.dumps(entry) + "\n")
            
    print(f"✅ Success! Created {len(training_data)} training examples in {OUTPUT_FILE}")

if __name__ == "__main__":
    prepare_data()