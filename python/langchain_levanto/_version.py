from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("langchain-levanto")
except PackageNotFoundError:  # pragma: no cover - running from a source checkout
    __version__ = "0.0.0"

USER_AGENT = f"langchain-levanto/{__version__}"
DEFAULT_BASE_URL = "https://api.levanto.ai"
