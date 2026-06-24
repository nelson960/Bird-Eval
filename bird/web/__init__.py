"""Bird Web Console module.

Exposes the FastAPI app server and start helpers.
"""

from bird.web.app import app, start_server

__all__ = ["app", "start_server"]
