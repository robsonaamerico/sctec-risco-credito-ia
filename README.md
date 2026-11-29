# Predição de Risco de Crédito — Ciclo Completo de Ciência de Dados e MLOps

Projeto avaliativo da trilha **Integração de IA com Dados (SCTEC / SENAI)** focado na construção de uma solução preditiva ponta a ponta para avaliação de risco de inadimplência (`loan_status`), desde a auditoria exploratória (EDA) até o deploy em produção via API REST com **FastAPI**.

---

## 1. Contexto e Objetivo de Negócio

Instituições financeiras enfrentam um dilema assimétrico na concessão de crédito:
- **Falso Negativo (FN — Aprovar um mau pagador):** O banco desembolsa o capital principal (média de R\$ 9.600,00 na carteira) e sofre **calote integral**.
- **Falso Positivo (FP — Negar crédito a um bom pagador):** O banco deixa de capturar apenas o **spread/juros** da operação (custo de oportunidade estimado em R\$ 1.200,00).

**Objetivo:** Desenvolver um modelo de Machine Learning capaz de estimar a probabilidade de inadimplência de cada solicitante e calibrar o ponto de corte (*threshold*) para minimizar o prejuízo financeiro total da operação.

---

## 2. Principais Descobertas da EDA e Tratamento de Dados

- **Dimensão e Desbalanceamento:** A base original possui **32.581 registros e 12 colunas**, com **78,18%** de clientes adimplentes (`0`) e **21,82%** de inadimplentes (`1`).
- **Limpeza Estrutural:** Remoção de **165 registros duplicados** e **7 anomalias de domínio** (idades superiores a 100 anos, como 144 anos, e tempo de emprego superior à idade ou acima de 60 anos), resultando em **32.409 registros íntegros**.
- **Prevenção de Data Leakage:** A imputação dos valores ausentes em `person_emp_length` (887 nulos) e `loan_int_rate` (3.094 nulos) foi realizada utilizando a **mediana** (robusta à assimetria e outliers) encapsulada estritamente dentro do `Pipeline` após o `train_test_split` estratificado (`80/20`).

---

## 3. Dicionário de Dados (Incluindo Feature Criada)

| Variável | Tipo | Descrição |
| :--- | :--- | :--- |
| `person_age` | Numérica | Idade do solicitante (em anos) |
| `person_income` | Numérica | Renda anual declarada |
| `person_home_ownership` | Categórica | Situação de moradia (`RENT`, `OWN`, `MORTGAGE`, `OTHER`) |
| `person_emp_length` | Numérica | Tempo de vínculo empregatício (em anos) |
| `loan_intent` | Categórica | Finalidade do crédito (`EDUCATION`, `MEDICAL`, `PERSONAL`, etc.) |
| `loan_grade` | Categórica | Nota interna de risco do empréstimo (`A` a `G`) |
| `loan_amnt` | Numérica | Valor solicitado do empréstimo |
| `loan_int_rate` | Numérica | Taxa de juros aplicada (%) |
| `loan_percent_income` | Numérica | Razão original entre empréstimo e renda (`0` a `1`) |
| `cb_person_default_on_file` | Categórica | Histórico prévio de inadimplência (`Y` ou `N`) |
| `cb_person_cred_hist_length` | Numérica | Tempo de histórico de crédito (em anos) |
| **`comprometimento_renda`** *(Feature Criada)* | Numérica | Percentual da renda anual comprometida: `(loan_amnt / person_income) * 100`, encapsulada em `src/features.py` com proteção contra nulos e divisão por zero |
| `loan_status` *(Alvo)* | Binária | `0` = Adimplente \| `1` = Inadimplente |

---

## 4. Comparativo de Modelos e Veredito Final

Foram avaliadas duas famílias de algoritmos com tratamento de desbalanceamento (`class_weight="balanced"`) e 4 níveis de complexidade cada:

| Família | Configuração | F1 Treino | F1 Teste | Gap (Overfit) | ROC-AUC Teste | Diagnóstico |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Logistic Regression | `C=0.001` | 0.6167 | 0.6290 | -0.0123 | 0.8618 | Subajuste linear |
| Logistic Regression | `C=100.0` | 0.6520 | 0.6495 | +0.0025 | 0.8812 | Melhor modelo linear (estável) |
| Random Forest | `max_depth=3` | 0.6627 | 0.6710 | -0.0083 | 0.8840 | Subajuste (*underfitting*) |
| Random Forest | `max_depth=6` | 0.7496 | 0.7565 | -0.0069 | 0.9122 | Boa generalização |
| **Random Forest (Campeão)** | **`max_depth=12`** | **0.8694** | **0.8003** | **+0.0691** | **0.9339** | **Melhor equilíbrio viés-variância** |
| Random Forest | `max_depth=None` | 0.9993 | 0.8209 | +0.1784 | 0.9360 | Overfitting severo (decorou treino) |

### Veredito e Calibração Financeira (`Threshold = 0.35`)
- **Modelo Escolhido:** `RandomForestClassifier(max_depth=12, class_weight="balanced")` por capturar relações não lineares com `ROC-AUC = 0.9339` sem sofrer a memorização vista em `max_depth=None`.
- **Calibração de Threshold:** Reduzir o ponto de corte de `0.50` para **`0.35`** eleva o **Recall para 83,78%**, evitando **112 calotes adicionais** na base de teste e gerando uma **economia líquida estimada de R\$ 518.400,00** (reduzindo o prejuízo de R\$ 3.517.200,00 para R\$ 2.998.800,00).

---

## 5. Estrutura do Projeto e Como Executar

```text
├── app/
│   ├── main.py              # API REST FastAPI (/health e /predict)
│   └── schemas.py           # Contratos de entrada e saída com Pydantic
├── data/                    # Datasets bruto e limpo
├── models/
│   └── credit_risk_model.joblib  # Pipeline serializado + threshold calibrado
├── notebooks/
│   ├── 01_eda_limpeza.ipynb
│   └── 02_modelagem_avaliacao.ipynb
├── src/
│   └── features.py          # Regra reutilizável de Feature Engineering
└── requirements.txt