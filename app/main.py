from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.trainer import train_single
from app.evaluator import evaluate, save_outputs
from app.config import LAMBDA_VALUES
from app.llm_explainer import generate_explanation
from app.utils import save_model

app = FastAPI()

# ✅ ADD THIS (serves static folder)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return {"status": "API running"}


@app.post("/run")
def run_experiment():
    results = []
    last_gates = None
    last_model = None

    for lam in LAMBDA_VALUES:
        model, loader = train_single(lam)
        acc, sparsity, gates = evaluate(model, loader)

        results.append({
            "lambda": lam,
            "accuracy": acc,
            "sparsity": sparsity
        })

        last_gates = gates
        last_model = model

    save_outputs(results, last_gates)
    save_model(last_model)

    explanation = generate_explanation(results)

    return {
        "results": results,
        "llm_explanation": explanation
    }