import json
from datasets import load_dataset
from openai import OpenAI
from tqdm import tqdm

def evaluate_kobest(client: OpenAI, model: str, task: str = "boolq") -> float:
    """
    KoBEST 점수를 측정합니다.
    task: 'boolq', 'cb', 'copa', 'hellaswag', 'sentineg'
    """
    dataset = load_dataset("skt/kobest_v1", task, split="test")
    
    correct = 0
    total = 0
    
    for item in tqdm(dataset, desc=f"KoBEST-{task}"):
        if task == "boolq":
            question = item["question"]
            passage = item["paragraph"]
            label = item["label"]  # 0=False, 1=True
            
            prompt = f"""다음 지문을 읽고 질문에 대한 답을 'True' 또는 'False'로만 답하세요.

지문: {passage}
질문: {question}
답:"""
            
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0
            )
            
            answer = response.choices[0].message.content.strip().lower()
            pred = 1 if "true" in answer else 0
            
            if pred == label:
                correct += 1
            total += 1
    
    return correct / total * 100

def evaluate_kmmlu(client: OpenAI, model: str, category: str = "Korean_History") -> float:
    """KMMLU 특정 카테고리 점수를 측정합니다."""
    dataset = load_dataset("HAERAE-HUB/KMMLU", category, split="test")
    
    correct = 0
    total = 0
    
    for item in tqdm(dataset.select(range(100)), desc=f"KMMLU-{category}"):
        choices = [item.get(f"A"), item.get(f"B"), item.get(f"C"), item.get(f"D")]
        choices_text = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
        
        prompt = f"""다음 문제의 정답을 A, B, C, D 중 하나만 선택하세요.

{item['question']}
{choices_text}

정답:"""
        
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=3,
            temperature=0
        )
        
        answer = response.choices[0].message.content.strip()
        pred = answer[0].upper() if answer else "X"
        
        if pred == item["answer"]:
            correct += 1
        total += 1
    
    return correct / total * 100

# 여러 양자화 버전 비교
models_to_test = [
    ("llama3-8b-fp16", "FP16"),
    ("llama3-8b-awq", "AWQ INT4"),
    ("llama3-8b-gptq", "GPTQ INT4"),
]

results = {}
for model_id, label in models_to_test:
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
    kobest = evaluate_kobest(client, model_id)
    kmmlu = evaluate_kmmlu(client, model_id)
    results[label] = {"kobest": kobest, "kmmlu": kmmlu}
    print(f"{label}: KoBEST={kobest:.1f}%, KMMLU={kmmlu:.1f}%")
