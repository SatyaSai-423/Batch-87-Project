"""FastAPI application entry point for BudgetAwareAutoML."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import history, train, upload

app = FastAPI(title="Budget-Aware AutoML API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(train.router)
app.include_router(history.router)

# Training history is persisted in MySQL; CSV is used only as a compatibility archive/import source.
# MLflow tracking supplements application history independently.


@app.get("/")
def root() -> dict[str, str]:
    """Return the API health message."""
    return {"message": "Budget-Aware AutoML API Running"}
