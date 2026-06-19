import asyncio
import httpx
import time

async def benchmark():
    """RTX 4090에서 Llama 3 70B AWQ 성능 측정"""
    
    client = httpx.AsyncClient(timeout=120.0)
    
    test_prompts = [
        "인공지능 서빙 최적화의 핵심 요소를 설명해주세요.",
        "PagedAttention이 KV 캐시 단편화를 어떻게 해결하나요?",
    ]
    
    results = []
    for prompt in test_prompts:
        start = time.perf_counter()
        
        response = await client.post(
            "http://localhost:8000/v1/chat/completions",
            json={
                "model": "llama3-70b-awq",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 200,
                "temperature": 0.1,
                "stream": False
            }
        )
        
        elapsed = time.perf_counter() - start
        data = response.json()
        
        output_tokens = data["usage"]["completion_tokens"]
        tps = output_tokens / elapsed
        
        results.append({
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "output_tokens": output_tokens,
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": round(tps, 1)
        })
        
        print(f"출력: {output_tokens}토큰, "
              f"시간: {elapsed:.1f}s, "
              f"속도: {tps:.1f} tok/s")
    
    avg_tps = sum(r["tokens_per_sec"] for r in results) / len(results)
    print(f"\n평균 처리 속도: {avg_tps:.1f} tokens/sec")

asyncio.run(benchmark())

# 예상 출력:
# 출력: 200토큰, 시간: 34.2s, 속도: 5.8 tok/s
# 출력: 200토큰, 시간: 36.1s, 속도: 5.5 tok/s
# 평균 처리 속도: 5.7 tokens/sec
