"""Regression for security finding C1 (ADR-013): Pilot risky-action gates must
also recognise pt-BR UI labels, without losing the original English terms.

Pure regex checks: no mic, network, API key or real desktop access.
"""

from __future__ import annotations

import pytest

PT_RISKY = [
    "Excluir", "Esvaziar Lixeira", "Enviar", "Desinstalar", "Comprar agora",
    "Apagar", "Fechar", "Encerrar sessao", "Encerrar sessão",
]
PT_RISKY_CLICK = [
    "Excluir", "Enviar", "Comprar agora", "Apagar", "Encerrar sessão", "Confirmar",
]
PT_OUTBOUND = ["Enviar", "Comprar agora", "Responder", "Publicar"]

EN_RISKY = ["Delete", "Send", "Empty Recycle Bin", "Uninstall", "Buy now", "Sign out", "Close"]
EN_RISKY_CLICK = ["Delete", "Send", "Buy now", "Confirm", "Place order", "Log out"]
EN_OUTBOUND = ["Send", "Post", "Reply", "Buy now", "Checkout"]

HARMLESS = [
    "Abrir", "Salvar", "Arquivo", "Editar", "Exibir", "Próximo",
    "Fechar aba atual", "Ajuda", "Voltar",
]


@pytest.fixture(scope="module")
def risky():
    from ultron.server.desktop_control import _RISKY
    return _RISKY


@pytest.fixture(scope="module")
def outbound():
    from ultron.server.desktop_control import _OUTBOUND
    return _OUTBOUND


@pytest.fixture(scope="module")
def risky_click():
    from ultron.server.browser_control import _RISKY_CLICK
    return _RISKY_CLICK


@pytest.mark.parametrize("label", PT_RISKY)
def test_risky_matches_pt(risky, label):
    assert risky.search(label)


@pytest.mark.parametrize("label", PT_RISKY_CLICK)
def test_risky_click_matches_pt(risky_click, label):
    assert risky_click.search(label)


@pytest.mark.parametrize("label", PT_OUTBOUND)
def test_outbound_matches_pt(outbound, label):
    assert outbound.search(label)


@pytest.mark.parametrize("label", EN_RISKY)
def test_risky_still_matches_english(risky, label):
    assert risky.search(label)


@pytest.mark.parametrize("label", EN_RISKY_CLICK)
def test_risky_click_still_matches_english(risky_click, label):
    assert risky_click.search(label)


@pytest.mark.parametrize("label", EN_OUTBOUND)
def test_outbound_still_matches_english(outbound, label):
    assert outbound.search(label)


@pytest.mark.parametrize("label", HARMLESS)
def test_harmless_labels_not_risky(risky, label):
    assert not risky.search(label)


@pytest.mark.parametrize("label", HARMLESS)
def test_harmless_labels_not_risky_click(risky_click, label):
    assert not risky_click.search(label)


@pytest.mark.parametrize("label", HARMLESS)
def test_harmless_labels_not_outbound(outbound, label):
    assert not outbound.search(label)
