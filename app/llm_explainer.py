import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ✅ FINAL WORKING MODEL
MODEL_NAME = "llama-3.3-70b-versatile"


def generate_explanation(results):
    prompt = f"""
You are a senior AI engineer analyzing a self-pruning neural network experiment.

Results:
{results}

Explain:
1. Accuracy vs sparsity trade-off
2. Effect of lambda
3. Real-world meaning
4. Key insights

Keep it concise.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are an expert ML engineer."},
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content