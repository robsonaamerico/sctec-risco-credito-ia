import numpy as np
import pandas as pd


def criar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica engenharia de atributos de forma determinística e reutilizável
    tanto no pipeline de treinamento quanto na API FastAPI.

    Regra de Negócio (Opção A - Risco de Crédito):
    - comprometimento_renda = (loan_amnt / person_income) * 100
      Protegida contra valores nulos e divisão por zero.
    """
    data = df.copy()

    # Garante preenchimento seguro caso chegue algum nulo pontual nas colunas base
    loan_amnt = pd.to_numeric(data["loan_amnt"], errors="coerce").fillna(0.0)
    person_income = pd.to_numeric(data["person_income"], errors="coerce").fillna(0.0)

    # Evita divisão por zero (ZeroDivisionError / inf)
    data["comprometimento_renda"] = np.where(
        person_income > 0,
        (loan_amnt / person_income) * 100.0,
        0.0
    ).round(2)

    return data