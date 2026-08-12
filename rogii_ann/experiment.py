"""Reproducible run metadata and metric persistence."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

def save_run(output_dir: Path, config, metrics: dict, features: list):
    payload={"created_at":datetime.now(timezone.utc).isoformat(),"config":{k:str(v) for k,v in config.__dict__.items()},"metrics":metrics,"features":features}
    (output_dir/"run_metadata.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
