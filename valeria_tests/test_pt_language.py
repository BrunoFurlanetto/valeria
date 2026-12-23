"""The pt-BR language pack and the yes/no regexes built from it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ultron import languages

_PACK_DIR = Path(languages.__file__).parent

# The pack approved by Bruno (T-003). Must match src/ultron/languages/pt.json.
APPROVED_PT = json.loads(
    """
{
  "code": "pt",
  "name": "Português (Brasil)",
  "script": "",
  "tts_voice": "pt-BR-FranciscaNeural",
  "yes": "sim|isso|claro|confirm[oa]|confirmado|pode (sim|fazer|mandar|ir|apagar)|manda( ver)?|faz( isso)?|vai( l[áa])?|beleza|ok",
  "yes_and": "sim|isso|claro|pode|beleza|ok",
  "no": "n[ãa]o|nada disso|cancela(r)?|pare|deixa( pra l[áa])?|esquece",
  "remember": "lembr[ae] (que|disso|de que)|n[ãa]o esque[çc]a|anota( a[íi])?|guarda (isso|que)|salva (isso|que)",
  "forget": "esque[çc]a|apaga|remove|deleta",
  "remind": "me lembr[ae]|lembrete|alarme|me acorda|me avisa|me notifica",
  "latin_words": [],
  "checked_by": "Bruno Furlanetto (nativo pt-BR)"
}
"""
)


def test_pt_pack_exists_with_same_fields_as_en():
    assert set(languages.get("pt")) == set(languages.get("en"))


def test_pt_pack_checked_by():
    assert languages.get("pt")["checked_by"] == "Bruno Furlanetto (nativo pt-BR)"


def test_pt_pack_equals_approved_content():
    on_disk = json.loads((_PACK_DIR / "pt.json").read_text(encoding="utf-8"))
    assert on_disk == APPROVED_PT
    assert languages.get("pt") == APPROVED_PT


@pytest.mark.parametrize("said", ["sim", "Sim.", "claro", "pode sim", "beleza"])
def test_yes_matches(said):
    from ultron.server.ultron_brain import _YES

    assert _YES.match(said)


@pytest.mark.parametrize("said", ["não", "Não.", "nao", "cancela", "esquece", "nada disso"])
def test_no_matches(said):
    from ultron.server.ultron_brain import _NO

    assert _NO.match(said)


@pytest.mark.parametrize("said", ["simples assim", "simples", "sinal", "pode", "para"])
def test_yes_does_not_match(said):
    from ultron.server.ultron_brain import _YES

    assert not _YES.match(said)


@pytest.mark.parametrize("said", ["simples assim", "simples", "sinal", "nãozinho", "pode", "para"])
def test_no_does_not_match(said):
    from ultron.server.ultron_brain import _NO

    assert not _NO.match(said)
