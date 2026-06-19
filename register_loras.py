import httpx

BASE_URL = "http://localhost:8000"

# LoRA 어댑터 등록 (vLLM REST API)
adapters = [
    {
        "lora_name": "customer_service",
        "lora_path": "./adapters/customer_service",
        "lora_int_id": 1
    },
    {
        "lora_name": "code_assistant",
        "lora_path": "./adapters/code_assistant",
        "lora_int_id": 2
    },
    {
        "lora_name": "marketing_copy",
        "lora_path": "./adapters/marketing_copy",
        "lora_int_id": 3
    }
]

for adapter in adapters:
    response = httpx.post(
        f"{BASE_URL}/v1/load_lora_adapter",
        json=adapter
    )
    print(f"등록: {adapter['lora_name']} - {response.status_code}")

# 등록된 어댑터 확인
models = httpx.get(f"{BASE_URL}/v1/models").json()
for model in models["data"]:
    print(f"  - {model['id']}")
