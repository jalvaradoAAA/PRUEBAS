# IPSA Monitor

Proyecto de monitorización y predicción para el IPSA (Bolsa de Santiago).

Qué incluye:
- `instrumentos_chile.csv`: lista de símbolos y URLs de la Bolsa de Santiago.
- `scripts/fetch_prices.py`: descarga históricos de precios con `yfinance` y guarda un CSV por instrumento.
- `scripts/model_predict.py`: entrena modelos de clasificación (RandomForest) para estimar si el precio sube o baja al día siguiente, además de detectar periodos de alta volatilidad e inflexión.
- `dashboard.py`: dashboard Streamlit con resumen por empresa, señal de compra/venta/neutral y puntos de inflexión.
- `proyecto_bolsa_valores.py`: punto de entrada de línea de comandos para descargar datos, entrenar modelos y lanzar el dashboard.
- `data/`: carpeta con los CSV descargados y predicciones.
- `models/`: modelos guardados con `joblib`.

Requisitos:

```bash
pip install -r requirements.txt
```

Ejecución local rápida:

```bash
# Descargar precios (generará data/*.csv)
python proyecto_bolsa_valores.py --fetch

# Entrenar modelos y generar predicciones
python proyecto_bolsa_valores.py --train

# Levantar dashboard
tpython proyecto_bolsa_valores.py --dashboard
```

Publicar en GitHub (opción rápida):

1. Instala `gh` CLI: https://cli.github.com/
2. Autentica: `gh auth login`
3. Crea y sube el repo desde la raíz del proyecto:

```powershell
# PowerShell
./create_github_repo.ps1 -RepoName "ipsa-monitor"
```

```bash
# Bash
./create_github_repo.sh ipsa-monitor
```

Notas y seguridad:
- `data/` y `models/` están incluidos en `.gitignore` por defecto.
- Ajusta modelos, características y horizonte de predicción antes de usar en decisiones reales.
- Este proyecto es informativo y no reemplaza análisis financiero profesional.

Licencia: MIT
