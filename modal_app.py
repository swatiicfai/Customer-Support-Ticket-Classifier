"""Modal deployment entrypoint for the Gradio Customer Support Ticket Classifier UI."""

from __future__ import annotations

import modal

app = modal.App("ticket-classifier")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi[standard]>=0.115.0",
        "gradio>=5.0.0",
        "grandalf>=0.8",
        "langchain>=1.0.0",
        "langchain-google-genai>=2.0.0",
        "pydantic>=2.0.0",
        "python-dotenv>=1.0.0",
    )
    .add_local_python_source("ticket_triage")
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("gemini-api-key")],
    max_containers=1,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def ui():
    """Mount the Gradio UI on FastAPI and expose it as a Modal ASGI web endpoint."""
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app
    from ticket_triage.ui import build_gradio_app

    return mount_gradio_app(app=FastAPI(), blocks=build_gradio_app(), path="/")
