import json

# Metrics an LLM cannot change via refactoring
PROCESS_METRICS = {
    'adev', 'avg_dev', 'nrev', 'ncommits', 'churn', 
    'age', 'exp', 'hdev', 'sc', 'ndev', 'major', 'minor'
}

def clean_prompts(input_file, output_file):
    with open(input_file, 'r') as f:
        prompts = json.load(f)
    
    cleaned_count = 0
    for entry in prompts:
        # Keep only diffs that don't involve process metrics
        original_instr = entry['instructions']
        filtered_instr = [
            i for i in original_instr 
            if i.split(':')[0].strip().lower() not in PROCESS_METRICS
        ]
        
        # Update the entry
        entry['instructions'] = filtered_instr
        if len(original_instr) != len(filtered_instr):
            cleaned_count += 1

    with open(output_file, 'w') as f:
        json.dump(prompts, f, indent=4)
    
    print(f"✅ Cleaned {cleaned_count} prompts. Process metrics removed.")

clean_prompts("../data/llm_prompts/final_prompts_RandomForest.json", 
              "../data/llm_prompts/final_prompts_RandomForest_filtered.json")