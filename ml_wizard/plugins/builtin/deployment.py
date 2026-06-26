"""
Plugin: Model Deployment
FastAPI REST API, Streamlit demo, Docker container, Gradio interface.
"""
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QComboBox, QLabel,
                              QGroupBox, QLineEdit, QHBoxLayout, QCheckBox,
                              QTabWidget)
from plugins.base import MLPlugin, PluginMeta
from ui.widgets import CodeEditor, InfoBanner, SectionHeader


class DeploymentPlugin(MLPlugin):

    @property
    def meta(self) -> PluginMeta:
        return PluginMeta(
            id="deployment",
            name="Model Deployment",
            description="FastAPI · Streamlit · Gradio · Docker · BentoML deployment",
            icon="🚀",
            adds_wizard_step=True,
        )

    def activate(self, state) -> None:
        self._state = state

    def build_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(SectionHeader("🚀 Model Deployment", "Modeli servise alın"))

        tabs = QTabWidget()

        # FastAPI
        api_tab = QWidget()
        al = QVBoxLayout(api_tab)
        al.addWidget(InfoBanner("FastAPI: production-grade REST API. pip install fastapi uvicorn", "info"))
        self._api_port = QLineEdit("8000")
        row = QHBoxLayout()
        row.addWidget(QLabel("Port:"))
        row.addWidget(self._api_port)
        al.addLayout(row)
        self._api_auth = QCheckBox("API Key authentication")
        self._api_docs = QCheckBox("Swagger UI (/docs)")
        self._api_docs.setChecked(True)
        al.addWidget(self._api_auth)
        al.addWidget(self._api_docs)
        self._api_code = CodeEditor()
        self._api_code.set_code(self._fastapi_code())
        al.addWidget(QLabel("Kod:"))
        al.addWidget(self._api_code)
        tabs.addTab(api_tab, "⚡ FastAPI")

        # Streamlit
        st_tab = QWidget()
        stl = QVBoxLayout(st_tab)
        stl.addWidget(InfoBanner("Streamlit: hızlı demo UI. pip install streamlit", "info"))
        self._st_code = CodeEditor()
        self._st_code.set_code(self._streamlit_code())
        stl.addWidget(QLabel("Kod (app.py):"))
        stl.addWidget(self._st_code)
        stl.addWidget(InfoBanner("Çalıştır: streamlit run app.py", "success"))
        tabs.addTab(st_tab, "🎈 Streamlit")

        # Gradio
        gr_tab = QWidget()
        grl = QVBoxLayout(gr_tab)
        grl.addWidget(InfoBanner("Gradio: 3 satırda ML demo. Otomatik shareable link.", "info"))
        self._gr_code = CodeEditor()
        self._gr_code.set_code(self._gradio_code())
        grl.addWidget(QLabel("Kod:"))
        grl.addWidget(self._gr_code)
        tabs.addTab(gr_tab, "🤗 Gradio")

        # Docker
        dock_tab = QWidget()
        dl = QVBoxLayout(dock_tab)
        dl.addWidget(InfoBanner("Dockerfile + docker-compose ile containerize edin", "info"))
        self._dock_code = CodeEditor()
        self._dock_code.set_code(self._docker_code())
        dl.addWidget(QLabel("Dockerfile:"))
        dl.addWidget(self._dock_code)
        tabs.addTab(dock_tab, "🐳 Docker")

        lay.addWidget(tabs)
        return w

    def _fastapi_code(self) -> str:
        port = self._api_port.text() if hasattr(self, '_api_port') else "8000"
        return (f"# pip install fastapi uvicorn python-multipart\n"
                f"from fastapi import FastAPI, HTTPException\n"
                f"from pydantic import BaseModel\n"
                f"import numpy as np, joblib\n\n"
                f"app = FastAPI(title='ML Wizard API', version='1.0')\n"
                f"model = joblib.load('best_model.pkl')\n"
                f"scaler = joblib.load('scaler.pkl')\n\n"
                f"class PredictRequest(BaseModel):\n"
                f"    features: list[float]\n\n"
                f"class PredictResponse(BaseModel):\n"
                f"    prediction: float\n"
                f"    probability: list[float] | None = None\n\n"
                f"@app.post('/predict', response_model=PredictResponse)\n"
                f"def predict(req: PredictRequest):\n"
                f"    X = scaler.transform([req.features])\n"
                f"    pred = model.predict(X)[0]\n"
                f"    proba = None\n"
                f"    if hasattr(model, 'predict_proba'):\n"
                f"        proba = model.predict_proba(X)[0].tolist()\n"
                f"    return PredictResponse(prediction=float(pred), probability=proba)\n\n"
                f"@app.get('/health')\n"
                f"def health(): return {{'status': 'ok'}}\n\n"
                f"if __name__ == '__main__':\n"
                f"    import uvicorn\n"
                f"    uvicorn.run(app, host='0.0.0.0', port={port})")

    def _streamlit_code(self) -> str:
        return ("import streamlit as st\nimport numpy as np, joblib\n\n"
                "st.set_page_config(page_title='ML Wizard Demo', page_icon='🧠')\n"
                "st.title('🧠 ML Wizard — Model Demo')\n\n"
                "@st.cache_resource\n"
                "def load_model():\n"
                "    return joblib.load('best_model.pkl'), joblib.load('scaler.pkl')\n\n"
                "model, scaler = load_model()\n\n"
                "st.sidebar.header('Input Features')\n"
                "# Add one slider per feature\n"
                "features = []\n"
                "for i, col in enumerate(feature_cols):\n"
                "    val = st.sidebar.slider(col, -3.0, 3.0, 0.0)\n"
                "    features.append(val)\n\n"
                "if st.button('Predict'):\n"
                "    X = scaler.transform([features])\n"
                "    pred = model.predict(X)[0]\n"
                "    st.success(f'Prediction: {pred:.4f}')\n"
                "    if hasattr(model, 'predict_proba'):\n"
                "        proba = model.predict_proba(X)[0]\n"
                "        st.bar_chart(dict(zip(['Class 0','Class 1'], proba)))")

    def _gradio_code(self) -> str:
        return ("# pip install gradio\nimport gradio as gr, joblib, numpy as np\n\n"
                "model = joblib.load('best_model.pkl')\n"
                "scaler = joblib.load('scaler.pkl')\n\n"
                "def predict(*args):\n"
                "    X = scaler.transform([list(args)])\n"
                "    return float(model.predict(X)[0])\n\n"
                "inputs = [gr.Number(label=col) for col in feature_cols]\n"
                "demo = gr.Interface(fn=predict, inputs=inputs,\n"
                "    outputs='number', title='ML Wizard Demo')\n"
                "demo.launch(share=True)  # generates public link")

    def _docker_code(self) -> str:
        return ("FROM python:3.11-slim\n\n"
                "WORKDIR /app\n"
                "COPY requirements.txt .\n"
                "RUN pip install --no-cache-dir -r requirements.txt\n\n"
                "COPY best_model.pkl scaler.pkl api.py ./\n\n"
                "EXPOSE 8000\n"
                "CMD [\"uvicorn\", \"api:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8000\"]\n\n"
                "# Build: docker build -t ml-wizard-api .\n"
                "# Run:   docker run -p 8000:8000 ml-wizard-api\n\n"
                "# docker-compose.yml:\n"
                "# version: '3'\n"
                "# services:\n"
                "#   api:\n"
                "#     build: .\n"
                "#     ports: ['8000:8000']\n"
                "#     volumes: ['./models:/app/models']")

    def generate_code(self, state) -> str:
        return self._fastapi_code()
