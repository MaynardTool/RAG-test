from pathlib import Path

from utils.config_manager import ConfigManager
from utils.database_manager import DatabaseManager


def test_config_loads():
    root = Path(__file__).resolve().parents[1]
    cfg = ConfigManager(root / "config" / "config.yaml", root / "config" / "prompt_config.yaml")
    app = cfg.load_config()
    prompts = cfg.load_prompt_config()
    assert "app" in app
    assert "agent_prompts" in prompts


def test_db_schema(tmp_path):
    db = DatabaseManager(tmp_path / "test.db")
    notebook = db.create_notebook("Test Notebook")
    assert notebook.id > 0
    doc = db.add_document(notebook.id, "file", "/tmp/doc.txt", "doc.txt")
    assert doc.notebook_id == notebook.id
