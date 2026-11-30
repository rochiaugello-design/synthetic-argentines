import time
import ollama

start = time.time()
resp = ollama.chat(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": "Sos una jubilada de La Matanza. ¿Cuánta inflación esperás para los próximos 12 meses? Respondé con un número y una frase."}],
    options={"temperature": 1.0},
)
print(resp["message"]["content"])
print(f"Took {time.time() - start:.1f} seconds")