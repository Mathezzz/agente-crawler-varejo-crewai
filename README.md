# Agente Crawler de Varejo (CrewAI + Selenium + MLflow)

Crawler multiagente construído com **CrewAI**, **DuckDuckGo Search** e **Selenium** para localizar páginas de lojas (*"Nossas Lojas"*) de redes de varejo e extrair dados estruturados (nome, endereço, cidade, estado, coordenadas e telefone) para CSV/XLSX, com telemetria no **MLflow**.

## Stack
- Python, CrewAI, Selenium, DuckDuckGo Search, Pandas, OpenPyXL, MLflow.

## Como executar
```bash
cp .env.example .env
pip install -r requirements.txt
python main.py
```
