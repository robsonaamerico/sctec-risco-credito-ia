import sys
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

# Garante que a raiz do projeto esteja no sys.path para o joblib desserializar src.features.criar_features
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import criar_features  # noqa: E402, F401
from app.schemas import ClienteCreditoInput, PredicaoCreditoOutput  # noqa: E402

MODEL_PATH = ROOT_DIR / "models" / "credit_risk_model.joblib"
ml_artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Carrega o artefato serializado uma única vez na inicialização da API
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Artefato do modelo não encontrado em: {MODEL_PATH}")
    ml_artifacts["model_bundle"] = joblib.load(MODEL_PATH)
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="API de Risco de Crédito - SCTEC IA com Dados",
    description="Microsserviço preditivo de inadimplência calibrado financeiramente (Threshold = 0.35).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Monitoramento"])
def health_check():
    bundle = ml_artifacts.get("model_bundle")
    return {
        "status": "online",
        "modelo_carregado": bundle is not None,
        "modelo": bundle["modelo_nome"] if bundle else None,
        "threshold_ativo": bundle["threshold"] if bundle else None,
        "versao": bundle["versao"] if bundle else None,
    }


@app.post("/predict", response_model=PredicaoCreditoOutput, tags=["Predição"])
def predict_credit_risk(cliente: ClienteCreditoInput):
    bundle = ml_artifacts.get("model_bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Modelo não inicializado no servidor.")

    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]

    # Converte o payload Pydantic em DataFrame mantendo exatamente o contrato esperado
    df_entrada = pd.DataFrame([cliente.model_dump()])

    # Calcula feature apenas para exibição transparente no retorno (o pipeline também executa internamente)
    df_com_feature = criar_features(df_entrada)
    comprometimento = float(df_com_feature["comprometimento_renda"].iloc[0])

    # Predição de probabilidade de inadimplência (classe 1)
    prob_inadimplencia = float(pipeline.predict_proba(df_entrada)[:, 1][0])

    # Classificação de risco e regra de decisão financeira baseada no threshold calibrado
    if prob_inadimplencia >= 0.65:
        risco = "ALTO RISCO (Inadimplente)"
        acao = "REPROVAR CRÉDITO — Elevada probabilidade de calote."
    elif prob_inadimplencia >= threshold:
        risco = "RISCO MODERADO-ALTO (Acima do Threshold)"
        acao = "ENCAMINHAR PARA ANÁLISE MANUAL / EXIGIR GARANTIA — Risco acima do limite financeiro."
    else:
        risco = "BAIXO RISCO (Adimplente)"
        acao = "APROVAR CRÉDITO — Perfil dentro dos parâmetros seguros de retorno."

    return PredicaoCreditoOutput(
        probabilidade_inadimplencia=round(prob_inadimplencia, 4),
        threshold_utilizado=threshold,
        comprometimento_renda_calculado=comprometimento,
        classificacao_risco=risco,
        acao_recomendada=acao,
        modelo_versao=bundle["versao"],
    )