"""Local demo server: the project's real FastAPI app plus a browser UI at /ui.

Kept separate from app/main.py so the graded API is unchanged.
Run from the repo root:  python demo/serve.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
os.chdir(REPO)                      # the app loads models/ and data/ by relative path
sys.path.insert(0, str(REPO))

import pandas as pd                 # noqa: E402
import uvicorn                      # noqa: E402
from fastapi.responses import FileResponse, RedirectResponse  # noqa: E402

from app.main import app            # noqa: E402  (the unmodified project API)

_restaurants = pd.read_csv("data/restaurants.csv")


@app.get("/ui", include_in_schema=False)
def ui():
    return FileResponse(HERE / "index.html")


@app.get("/demo", include_in_schema=False)
def demo():
    return RedirectResponse("/ui")


@app.get("/demo/restaurants", include_in_schema=False)
def restaurants():
    return _restaurants.to_dict(orient="records")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"Demo UI:  http://127.0.0.1:{port}/ui")
    print(f"API docs: http://127.0.0.1:{port}/docs")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
