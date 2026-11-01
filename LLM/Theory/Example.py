from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct",
)

messages = [
    {
        "role": "user",
        "content": "How to solve the TSP problem?"
    }
]

output = generator(
    messages,
    max_new_tokens=100,
    do_sample=False
)

print(output[0]["generated_text"][-1]["content"])