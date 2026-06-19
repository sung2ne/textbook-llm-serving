from openai import OpenAI
import os

# vLLM 서버에 연결
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.getenv("VLLM_API_KEY", "not-needed")
)

# 사용 가능한 모델 확인
models = client.models.list()
model_id = models.data[0].id
print(f"서빙 중인 모델: {model_id}")

# 일반 요청
response = client.chat.completions.create(
    model=model_id,
    messages=[
        {"role": "system", "content": "당신은 친절한 AI 어시스턴트입니다."},
        {"role": "user", "content": "Python에서 리스트와 튜플의 차이는?"}
    ],
    max_tokens=300,
    temperature=0.7
)
print(response.choices[0].message.content)

# 스트리밍 요청
stream = client.chat.completions.create(
    model=model_id,
    messages=[{"role": "user", "content": "짧은 시를 써주세요."}],
    max_tokens=100,
    stream=True
)

print("\n스트리밍 응답:")
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
