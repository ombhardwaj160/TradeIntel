from dataclasses import dataclass
from pathlib import Path
import os
from src.quant.control import runtime


@dataclass(frozen=True)
class ResearchPaths:
    root: Path

    @classmethod
    def default(cls):
        return cls(Path(os.environ.get('TRADEINTEL_RESEARCH_HOME',str(runtime()/'intelligence'))))

    def prepare(self):
        for folder in ('data','tmp','artifacts','jobs','reports','cache'):(self.root/folder).mkdir(parents=True,exist_ok=True)
        return self

    @property
    def database(self):return self.root/'research.sqlite3'
