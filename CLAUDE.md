# CLAUDE.md — valeria

> Configurações do projeto para o time de agentes.
> Complementa e sobrescreve o CLAUDE.md global quando necessário.

---

## 1. Projeto

**Nome:** valeria
**Descrição:** Assistente de voz pessoal em pt-BR construído sobre o OpenUltron (`codeWithNitish01/OpenUltron`, Apache-2.0, derivado de OpenJarvis/Stanford).
**Base:** upstream OpenUltron fixado em `0c8f905` (ADR-011). Código legado (LSTM wake-word + Gemini/Groq) preservado na tag `legacy-v1`.
**LLM:** NVIDIA Nemotron (chave configurada no first-run). Pilot (computer-use com confirmação) ligado.
**Repositório:** https://github.com/BrunoFurlanetto/valeria.git
**Roadmap:** Fase 1 base pt-BR (T-003) · Fase 2 nome + wake word Valeria · Fase 3 Home Assistant via MCP.

O pacote Python continua `ultron` e o prefixo de variáveis continua `ULTRON_*` para manter sincronia com o upstream (ADR-011).

---

## 2. Estrutura

| Path | Conteúdo |
|------|----------|
| `src/ultron/` | Pacote Python (launcher, first_run, voice_id, ultron_desktop, languages, tools, server...) |
| `src/ultron/languages/` | Language packs (`en.json`, `hi.json`, `pt.json` nosso) |
| `frontend/` | HUD web (Vite/React) servida em `http://localhost:5173/ultron` |
| `rust/` | Extensão nativa opcional (`--group desktop-native`) — fora do escopo da Fase 1 |
| `tests/` | Suite upstream (somente baseline; não alterar) |
| `valeria_tests/` | Suite própria do projeto (ownership do QA) |
| `Start Ultron.cmd` | Inicia tray, orb e janela do Ultron |

---

## 3. Instalação e comandos

Requisitos upstream: Python 3.11+ (via uv), Node 22.22+.

```bash
# Dependências Python
uv sync --extra desktop --extra voice --extra ultron-desktop --extra browser

# Frontend (mesmo comando do Start Ultron.cmd)
cd frontend
npx -y npm@11.19.0 install

# Iniciar (first-run pede a chave NVIDIA; --setup reconfigura)
"Start Ultron.cmd"

# Testes
uv run pytest valeria_tests -q     # suite do projeto
uv run pytest tests -q             # baseline upstream (ver seção 8)
```

Se `npm install` falhar com `EBADENGINE`, a versão do Node local é menor que a exigida pelo `frontend/package.json`; atualizar o Node antes de seguir.

Se `frontend/package-lock.json` (ou qualquer arquivo rastreado) mudar após o install, reverter com `git checkout -- <arquivo>` antes de commitar.

Windows: se o caminho do repo tiver caracteres não-ASCII (ex.: `Área de Trabalho`), o Python 3.12 do venv pode falhar ao ler o `.pth` editable (`UnicodeDecodeError cp1252`). Contorno: regravar `.venv/Lib/site-packages/_editable_impl_openjarvis.pth` em cp1252 (um `uv sync` o reescreve).

---

## 4. Ownership dos agentes

| Agente | Pode criar/editar | Somente leitura |
|--------|------------------|-----------------|
| `dev` | `CLAUDE.md`, `src/ultron/languages/pt.json`, e arquivos novos autorizados por task | todo o resto |
| `dba` | — (sem camada de dados própria) | todo o código |
| `qa` | `valeria_tests/` | todo o código de produção |
| `security` | `docs/security/` | todo o codebase |
| `reviewer` | — | todo o codebase |

**Regra: nenhum agente altera arquivo upstream sem task que autorize explicitamente.** Customizações entram por arquivos novos ou por config local fora do repo. Fases 2/3 devem preferir patches mínimos e isolados (cada arquivo upstream alterado gera conflito nos próximos merges).

**Exceção (ADR-013): arquivos upstream com patch local.** Os trechos abaixo foram alterados para incluir rótulos pt-BR e são marcados com `# pt-BR labels (Valeria ADR-013)`:
- `src/ultron/server/desktop_control.py` — `_RISKY` e `_OUTBOUND`
- `src/ultron/server/browser_control.py` — `_RISKY_CLICK`

Quem fizer sync/merge com o upstream: em conflito nesses trechos, **manter os termos pt-BR** (integrando quaisquer termos novos do upstream, sem remover os locais).

---

## 5. Config local pt-BR (camada 1 — fora do repo)

Fica em `~/.openjarvis/cloud-keys.env` (lido por `ultron_desktop.load_env()`; o wizard preserva chaves desconhecidas em "# Other settings"). **Nunca commitar.**

Aplicar **depois** do first-run (que cria o arquivo e grava a chave NVIDIA) e **reiniciar o Ultron**:

```
ULTRON_STT_LANGUAGE=pt
ULTRON_DESKTOP_STT=small
ULTRON_VOICE=pt-BR-FranciscaNeural
ULTRON_REPLY_LANGUAGE=Portuguese
ULTRON_FX=0
```

Camada 2: `src/ultron/languages/pt.json` (padrões de sim/não/lembrar/esquecer/lembrete), carregado automaticamente por `languages.packs()`. O campo `tts_voice` do pack não é consumido pelo upstream; a voz efetiva vem de `ULTRON_VOICE`.

---

## 6. Voice ID (cadastro da voz do dono)

- O Voice ID **só protege após o enroll** (`owner.npy` em `~/.openjarvis/`). Sem enroll, qualquer voz é aceita.
- **Enroll é obrigatório antes de usar o Pilot** e antes de validar wake/ações.
- Fluxo: `voice_id.enroll(clips)` via janela de cadastro do upstream; as frases de enroll são em inglês (aceito).
- Limiar: `ULTRON_VOICE_ID` (padrão `0.3`). Voz não cadastrada não acorda nem aprova ações (`voice_id.is_owner`).

---

## 7. Portas

| Porta | Serviço |
|-------|---------|
| 8000 | Servidor Ultron (`127.0.0.1:8000`) |
| 5173 | HUD Vite — abrir `http://localhost:5173/ultron` (não `127.0.0.1`) |

Se ocupadas, o comportamento é o do upstream (falha de bind): liberar a porta (`netstat -ano | findstr :8000`) e reiniciar.

---

## 8. Testes

- `valeria_tests/` é a suite do projeto; `tests/` upstream é só baseline.
- 2 testes upstream de `tests/test_language_packs.py` falham por causa do `pt.json` (ordem dos packs e pattern exato de `_YES/_NO`). **Esperado** (ADR-012); não alterar `tests/`.

---

## 9. Vault (Obsidian)

**Path do projeto:** Dev projects/Valeria
**Memory:** Dev projects/Valeria/memory.md
**Session log:** Dev projects/Valeria/session-log.md
**Planejamentos:** Dev projects/Valeria/features/

Abertura de sessão: ler `memory.md` (última entrada do log, ADRs relevantes — ADR-011/012 para a base OpenUltron) e, se houver feature, `features/<nome>.md`.
Fechamento: registrar no `session-log.md` conforme o protocolo do CLAUDE.md global.

---

## 10. Branches e Git

Branch protegida — nunca commitar diretamente nem criar branches a partir sem confirmação do Lead:
- `main`

O orchestrator sempre pergunta a branch base antes de criar qualquer branch nova.

Commits:
```
tipo(escopo): mensagem imperativa curta

Agente: [Nome] ([role])
Task: T-xxx
```
Tipos: feat, fix, refactor, test, docs, chore, perf, style. Usar `git add <path>` explícito (nunca `git add -A`: há agentes escrevendo em paralelo). `.env.agents` e chaves nunca entram no repo.

---

## 11. Segredos e convenções

- Chave NVIDIA e demais segredos ficam em `~/.openjarvis/cloud-keys.env`, fora do repo.
- Python: PEP 8, snake_case, argparse em scripts; seguir o estilo upstream em `src/ultron/`.
- Não há mais `GOOGLE_API_KEY`, `GROQ_API_KEY` nem `ELEVENLABS_API_KEY` (ADR-011).
