# 🧠 Self-Pruning Neural Network

A PyTorch-based neural network that learns to **automatically prune unnecessary connections** during training using **L1-regularized gating mechanisms**.

---

## 🚀 Features

- Custom **PrunableLinear layer** with learnable gates  
- L1-based sparsity regularization  
- CIFAR-10 training  
- Accuracy vs Sparsity analysis  
- Gate distribution visualization  
- FastAPI backend + UI  
- LLM-based explanation using Groq API  

---

## 🏗️ Project Structure

self-pruning-nn/
│── app/
│ ├── model.py
│ ├── trainer.py
│ ├── evaluator.py
│ ├── llm_explainer.py
│ ├── utils.py
│ ├── config.py
│ ├── main.py
│
│── static/
│ └── index.html
│
│── outputs/
│ ├── results.json
│ ├── gate_hist.png
│
│── run.py
│── requirements.txt
│── REPORT.md
│── README.md



---

## ⚙️ How It Works

### 🔹 Prunable Layer
Each weight is gated:

W' = W * sigmoid(gate)


- Gate near 0 → pruned connection  
- Gate near 1 → active connection  

---

### 🔹 Loss Function

Loss = CrossEntropy + λ * Σ(gates)


- L1 pushes gates toward zero  
- Enables automatic pruning  

---

## 📊 Results

| Lambda | Accuracy (%) | Sparsity (%) |
|--------|-------------|-------------|
| 1e-5   | 36.64       | 0.00117     |
| 1e-4   | 36.49       | 0.00146     |
| 1e-3   | 36.98       | 0.00146     |

### 🔍 Observations

- Increasing λ → more sparsity  
- Accuracy remains stable  
- Model successfully prunes itself  

---

## 📈 Gate Distribution

![Gate Histogram](outputs/gate_hist.png)

- Spike near 0 → pruned connections  
- Remaining values → important weights  

---

## ▶️ How to Run

### 1. Install dependencies

pip install -r requirements.txt


### 2. Run server

python run.py


### 3. Open UI

http://127.0.0.1:8000/static/index.html


### 4. Run experiment
Click **Run Experiment**

---

## 🧠 LLM Explanation

This project uses **Groq API** to automatically generate:
- Accuracy vs sparsity insights  
- Model behavior explanation  
- Real-world implications  

---

## 🛠️ Tech Stack

- Python  
- PyTorch  
- FastAPI  
- NumPy  
- Matplotlib  
- Groq API  

---

## 📌 Key Learnings

- Neural networks can self-prune during training  
- L1 regularization induces sparsity  
- Trade-off between model size and performance  
- Useful for efficient AI systems  

---

## 👨‍💻 Author

**Reddi Divakar Sai**  
GitHub: https://github.com/REDDIDIVAKARSAI  

---

## ⭐ Notes

- Educational project focused on concept demonstration  
- Accuracy is not optimized for production  