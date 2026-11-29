from typing import Literal
from pydantic import BaseModel, Field


class ClienteCreditoInput(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Idade do solicitante em anos", example=28)
    person_income: float = Field(..., gt=0, description="Renda anual do solicitante", example=55000.0)
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] = Field(
        ..., description="Situação de moradia", example="RENT"
    )
    person_emp_length: float | None = Field(
        default=4.0, ge=0, le=60, description="Tempo de emprego em anos", example=3.0
    )
    loan_intent: Literal[
        "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"
    ] = Field(..., description="Finalidade do empréstimo", example="EDUCATION")
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(
        ..., description="Classificação de risco atribuída ao empréstimo", example="B"
    )
    loan_amnt: float = Field(..., gt=0, description="Valor solicitado do empréstimo", example=10000.0)
    loan_int_rate: float | None = Field(
        default=10.99, gt=0, le=100, description="Taxa de juros do empréstimo (%)", example=11.5
    )
    loan_percent_income: float = Field(
        ..., ge=0, le=1.0, description="Proporção do empréstimo sobre a renda anual (0 a 1)", example=0.18
    )
    cb_person_default_on_file: Literal["Y", "N"] = Field(
        ..., description="Histórico prévio de inadimplência registrado (Y/N)", example="N"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=60, description="Tempo de histórico de crédito em anos", example=4
    )


class PredicaoCreditoOutput(BaseModel):
    probabilidade_inadimplencia: float
    threshold_utilizado: float
    comprometimento_renda_calculado: float
    classificacao_risco: str
    acao_recomendada: str
    modelo_versao: str