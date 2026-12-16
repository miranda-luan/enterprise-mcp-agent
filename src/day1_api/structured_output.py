import os
from dotenv import load_dotenv
from anthropic import Anthropic
from pydantic import BaseModel, Field

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Contrato determinístico exigido para sistemas agênticos em produção
class DiagnosticReport(BaseModel):
    system_name: str = Field(description="Nome do sistema analisado")
    risk_level: str = Field(description="Nível de risco: BAIXO, MEDIO ou ALTO")
    bottlenecks: list[str] = Field(description="Lista de gargalos identificados")
    recommended_action: str = Field(description="Próximo passo técnico recomendado")

prompt = """
Analise o seguinte log de incidente de um cliente corporativo:
'O serviço de faturamento ERP apresentou lentidão de 12s nas consultas SQL de fechamento mensal. 
O pool de conexões do PostgreSQL atingiu 98% de uso e houve 14 timeouts na fila de emissão de notas.'
"""

response = client.messages.parse(
    model="claude-haiku-4-5-20251001",
    max_tokens=512,
    messages=[{"role": "user", "content": prompt}],
    output_format=DiagnosticReport,
)

report: DiagnosticReport = response.parsed_output
print("Relatório Estruturado (Validado pelo Pydantic):")
print(report.model_dump_json(indent=2))
