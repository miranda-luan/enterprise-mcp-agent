import json
import os
from dotenv import load_dotenv
from anthropic import Anthropic
from pydantic import BaseModel, Field

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

class EvalTask(BaseModel):
    task: str = Field(description="Descrição clara da tarefa de codificação AWS")
    expected_format: str = Field(description="Formato esperado: python, json ou regex")

class EvalDataset(BaseModel):
    items: list[EvalTask]

def generate_dataset() -> list[dict]:
    prompt = """
    Generate an evaluation dataset for a prompt evaluation. The dataset will be used to evaluate prompts 
    that generate Python, JSON, or Regex specifically for AWS-related tasks.
    * Focus on tasks that can be solved by writing a single Python function, a single JSON object, or a single regex
    * Focus on tasks that do not require writing much code
    Please generate 3 objects.
    """
    response = client.messages.parse(
        model="claude-haiku-4-5-20251001",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
        output_format=EvalDataset,
    )
    return [item.model_dump() for item in response.parsed_output.items]

if __name__ == "__main__":
    dataset = generate_dataset()
    with open("src/day2_evals/dataset.json", "w") as f:
        json.dump(dataset, f, indent=2)
    print("Dataset gerado e salvo em src/day2_evals/dataset.json:")
    print(json.dumps(dataset, indent=2))
