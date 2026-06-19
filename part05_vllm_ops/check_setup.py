from openai import OpenAI

def check_vllm_server():
    """vLLM 서버가 정상 동작하는지 확인합니다."""
    client = OpenAI(
        base_url="http://localhost:8000/v1",
        api_key="not-needed"  # vLLM은 API 키 불필요
    )
    
    # 사용 가능한 모델 목록 확인
    models = client.models.list()
    print("사용 가능한 모델:")
    for model in models.data:
        print(f"  - {model.id}")
    
    # 간단한 추론 테스트
    response = client.chat.completions.create(
        model=models.data[0].id,
        messages=[
            {"role": "user", "content": "안녕하세요. 한 문장으로 자기소개해 주세요."}
        ],
        max_tokens=100,
        temperature=0.7
    )
    
    print(f"\n응답: {response.choices[0].message.content}")
    print(f"사용 토큰: {response.usage.total_tokens}")

if __name__ == "__main__":
    check_vllm_server()
