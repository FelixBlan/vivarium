"""Sorties structurées fiables : extraction du JSON et boucle d'auto-correction.

Un LLM se trompe parfois de format ou de bornes. Plutôt que d'échouer, on lui renvoie la liste
précise de ses erreurs et on lui redemande une version corrigée (« self-repair »).
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .providers import LLM, Message

_FENCE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)```", re.S)


class ValidationFailed(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def extract_json(text: str) -> Any:
    """Trouve le premier objet JSON d'une réponse, même entouré de texte ou de ```json."""
    text = text.strip()
    candidates = [text] + _FENCE.findall(text)
    start = text.find("{")
    if start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                elif ch != "\\":
                    esc = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            try:  # virgules finales, fréquentes chez les petits modèles
                return json.loads(re.sub(r",\s*([}\]])", r"\1", c))
            except json.JSONDecodeError:
                continue
    raise ValidationFailed(["la réponse ne contient pas de JSON valide"])


def extract_code(text: str, lang: str = "javascript") -> str:
    """Code d'un bloc ``` (ou tout le texte s'il n'y a pas de bloc)."""
    blocks = re.findall(r"```(?:" + lang + r"|js|javascript)?\s*\n(.*?)```", text, re.S)
    return (max(blocks, key=len) if blocks else text).strip()


def ask_json(llm: LLM, messages: list[Message], *, validate: Callable[[Any], Any] | None = None,
             task: str = "json", retries: int = 2, temperature: float | None = None,
             max_tokens: int = 2048) -> tuple[Any, list[dict]]:
    """Demande un JSON ; `validate` renvoie la valeur nettoyée ou lève `ValidationFailed`.

    Renvoie (valeur, journal des tentatives)."""
    history = list(messages)
    log = []
    for attempt in range(retries + 1):
        c = llm.chat(history, task=task, temperature=temperature, max_tokens=max_tokens, json_mode=True)
        try:
            value = extract_json(c.text)
            value = validate(value) if validate else value
            log.append({"attempt": attempt, "ok": True})
            return value, log
        except ValidationFailed as e:
            log.append({"attempt": attempt, "ok": False, "errors": e.errors})
            if attempt == retries:
                raise
            history += [
                {"role": "assistant", "content": c.text},
                {"role": "user", "content": "Ta réponse a ces problèmes :\n- " + "\n- ".join(e.errors)
                 + "\nRenvoie le JSON complet corrigé, sans aucun texte autour."},
            ]
    raise AssertionError("inaccessible")
