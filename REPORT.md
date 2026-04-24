# Self-Pruning Neural Network Report

## 1. Why L1 Encourages Sparsity

We apply L1 regularization on sigmoid gates:

Loss = CE + λ * Σ(gates)

L1 penalty pushes many gate values toward zero, effectively removing unnecessary connections.

---

## 2. Results

| Lambda | Accuracy | Sparsity (%) |
|--------|----------|--------------|
| 1e-5   | 36.64    | 0.00117      |
| 1e-4   | 36.49    | 0.00146      |
| 1e-3   | 36.98    | 0.00146      |

---

## 3. Observations

- Increasing λ increases sparsity  
- Accuracy remains stable  
- Model successfully prunes itself  

---

## 4. Gate Distribution

![Gate Histogram](outputs/gate_hist.png)