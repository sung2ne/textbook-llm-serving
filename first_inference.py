from vllm import LLM, SamplingParams

# 모델 로드 (처음 실행 시 Hugging Face에서 자동 다운로드)
# HF_TOKEN 환경변수가 설정돼야 Llama 3 같은 Gate 모델 다운로드 가능
import os
os.environ["HF_TOKEN"] = "your_hf_token_here"

print("모델 로딩 중... (처음 실행은 다운로드로 시간이 걸립니다)")
llm = LLM(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    gpu_memory_utilization=0.9,
    max_model_len=4096,
    dtype="float16"
)
print("모델 로딩 완료!")

# 샘플링 파라미터 설정
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=200
)

# 추론
prompts = [
    "안녕하세요! 자기소개를 해주세요.",
    "Python으로 피보나치 수열을 구현하는 방법을 알려주세요."
]

outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(f"\n입력: {output.prompt[:50]}...")
    print(f"출력: {output.outputs[0].text}")
    print(f"토큰 수: {len(output.outputs[0].token_ids)}")
