"""python -m app: run the server with HOST/PORT/LOG_LEVEL from .env."""

import uvicorn

from .config import get_settings

if __name__ == "__main__":
    s = get_settings()
    uvicorn.run("app.main:app", host=s.host, port=s.port, log_level=s.log_level.lower(), access_log=False)
