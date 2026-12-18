import ast
import json
import os
import re
from statistics import mean
from dotenv import load_dotenv
from anthropic import Anthropic
from pydantic import BaseModel, Field

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-haiku-4-5-20251001"

class EvalGrade(BaseModel):
    strengths: list[str] = Field(description="1 a 3 pontos fortes da solução")
    weaknesses: list[str] = Field(description="1 a 3 pontos de melhoria")
    reasoning: str = Field(description="Explicação concisa da avaliação")
    score: int = Field(ge=1, le=10, description="Nota de 1 a 10")

# --- 1. Avaliadores Determinísticos (Code-Based Graders) ---
def validate_json(text: str) -> int:
    try:
        json.loads(text.strip())
        return 10
    except json.JSONDecodeError:
        return 0

def validate_python(text: str) -> int:
    try:
        ast.parse(text.strip())
        return 10
    except SyntaxError:
        return 0

def validate_regex(text: str) -> int:
    try:
        re.compile(text.strip())
        return 10
    except re.error:
        return 0

def grade_syntax(output: str, expected_format: str) -> int:
    clean = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", output.strip())
    if expected_format == "json":
        return validate_json(clean)
    if expected_format == "python":
        return validate_python(clean)
    return validate_regex(clean)

# --- 2. Execução e Avaliação Híbrida ---
def run_prompt(test_case: dict) -> str:
    prompt = f"""
    Solve the following task.
    * Respond ONLY with raw {test_case["expected_format"]}
    * Do NOT include markdown fences, comments, or explanations.
    
    Task: {test_case["task"]}
    """
    message = client.messages.create(
        model=model,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text

def grade_by_model(test_case: dict, output: str) -> EvalGrade:
    eval_prompt = f"""
    You are an expert code reviewer. Evaluate this AI-generated solution.
    
    Task: {test_case["task"]}
    Expected Format: {test_case["expected_format"]}
    Solution: {output}
    """
    response = client.messages.parse(
        model=model,
        max_tokens=1000,
        messages=[{"role": "user", "content": eval_prompt}],
        output_format=EvalGrade,
    )
    return response.parsed_output

def run_test_case(test_case: dict) -> dict:
    output = run_prompt(test_case)
    syntax_score = grade_syntax(output, test_case["expected_format"])
    model_grade = grade_by_model(test_case, output)
    final_score = (syntax_score + model_grade.score) / 2

    return {
        "task": test_case["task"],
        "format": test_case["expected_format"],
        "syntax_score": syntax_score,
        "model_score": model_grade.score,
        "final_score": final_score,
        "reasoning": model_grade.reasoning,
    }

def run_eval(dataset: list[dict]) -> list[dict]:
    results = [run_test_case(tc) for tc in dataset]
    avg = mean([r["final_score"] for r in results])
    print(f"\n=== Average Hybrid Eval Score: {avg:.2f}/10 ===")
    return results

if __name__ == "__main__":
    with open("src/day2_evals/dataset.json", "r") as f:
        dataset = json.load(f)
    results = run_eval(dataset)
    print(json.dumps(results, indent=2, ensure_ascii=False))
