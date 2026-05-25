from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import webbrowser
import uvicorn

import torch
from GenerationStrategy import SamplingStrategy, GreedyStrategy
from LanguageModelBuilder import LanguageModelBuilder

import sys
from pathlib import Path

def resource_path(relative_path):
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / relative_path
    return Path(__file__).parent / relative_path

app = FastAPI()
app.mount(
    "/static",
    StaticFiles(directory=str(resource_path("website/static"))),
    name="static"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = (
    LanguageModelBuilder()
    .set_tokenizer_path(str(resource_path("tokenizer.json")))
    .set_embedding_dim(384)
    .set_num_layers(3)
    .build()
)

model.load(str(resource_path("model_checkpoint.pt")), device, False)
model.to(device)

def create_generation_strategy(strategy_name):
    if strategy_name == "greedy":
        return GreedyStrategy()

    return SamplingStrategy()

class GenerateRequest(BaseModel):
    text: str
    max_token: int
    temperature: float
    strategy: str = "sampling"

@app.get("/")
def index():
    return FileResponse(str(resource_path("website/website.html")))

@app.post("/generate_debug")
def generate_debug(request: GenerateRequest):
    strategy = create_generation_strategy(request.strategy)

    debug_data = model.generate_debug(
        request.text,
        max_token=request.max_token,
        temperature=request.temperature,
        strategy=strategy
    )

    return debug_data

if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)