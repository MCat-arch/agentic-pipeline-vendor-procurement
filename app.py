"""Entry point Hugging Face Space: Gradio status page + FastAPI orchestrator."""

import gradio as gr
import uvicorn

from app.main import app as api_app


with gr.Blocks() as demo:
    gr.Markdown("## Vendor Procurement Orchestrator API")
    gr.Markdown(
        "Status: **Running**. Gunakan endpoint `/api/v1/*` dengan Bearer Token."
    )


app = gr.mount_gradio_app(api_app, demo, path="/")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
