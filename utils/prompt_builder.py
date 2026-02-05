from __future__ import annotations

from typing import Dict


class PromptBuilder:
    def __init__(self, prompt_config: Dict[str, str]) -> None:
        self.prompts = prompt_config.get("agent_prompts", {})

    def build(self, name: str, **kwargs: str) -> str:
        template = self.prompts.get(name)
        if not template:
            raise KeyError(f"Prompt '{name}' not found in prompt_config.yaml")
        return template.format(**kwargs)
