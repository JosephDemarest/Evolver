"""Enable `python -m evolver ...` (same as the `evolver` console script). Used by the portable
detached launcher (`evolver up`) to re-invoke the CLI without depending on PATH."""
from .cli import app

app()
