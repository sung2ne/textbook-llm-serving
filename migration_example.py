
import os
from openai import OpenAI

def get_client(use_local: bool = False) -> OpenAI:
    """환경에 따라 OpenAI 또는 vLLM 클라이언트를 반환합니다."""
    if use_local:
        return OpenAI(
            base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=os.getenv("VLLM_API_KEY", "not-needed")
        )
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_model_name(use_local: bool = False) -> str:
    """환경에 따라 모델 이름을 반환합니다."""
    if use_local:
        return os.getenv("LOCAL_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# 환경변수로 전환 제어
USE_LOCAL = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"
client = get_client(USE_LOCAL)
model = get_model_name(USE_LOCAL)

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "안녕하세요"}],
    max_tokens=100
)
print(response.choices[0].message.content)
