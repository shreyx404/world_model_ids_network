"""Launch the FastAPI backend server for World Model IDS."""

from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run(
        "world_model_ids_net.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
