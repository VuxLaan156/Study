
from ollama import chat


class LLM:
    def __init__(self, model_name: str = "qwen2.5:3b"):
        self.model_name = model_name

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:
        """
        Generate a response using Ollama.
        """
        response = chat(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            options={
                "temperature": 0.1,
                "num_predict": 256
            }
        )

        return response.message.content or ""