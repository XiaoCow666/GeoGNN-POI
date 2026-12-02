"""Entrypoint script to run the GeoGNN-POI FastAPI web application."""

from __future__ import annotations

import os
import uvicorn


def main() -> None:
    host = os.environ.get("POI_HOST", "127.0.0.1")
    port = int(os.environ.get("POI_PORT", "8000"))
    uvicorn.run("backend.app:app", host=host, port=port, reload=False, workers=1)


if __name__ == "__main__":
    main()
