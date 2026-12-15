# Estimador de proyectos software

Servicio FastAPI que genera estimaciones de proyectos software con un LLM, y un cliente Streamlit para usarlo.

- **Contrato tipado**: `EstimationRequest` (`description`, `project_type`, `detail_level`, `output_format` y, opcional, `reference_projects`) → `EstimationResponse` (`result` estructurado y validado con Pydantic, `prompt_version`, `cached` y metadatos de la llamada).
- **Prompts versionados** con Jinja2 en `app/prompts/<caso de uso>/<versión>/`.
- **Wrapper LiteLLM**: primero OpenAI (`PRIMARY_MODEL`) y, si falla, Claude (`FALLBACK_MODEL`). Logs estructurados con structlog.
- **Wrapper observable**: cada llamada al LLM (estimación, extractor, resumen, anclas, crítico) devuelve y registra `model`, `provider`, `latency_ms`, `tokens_in`, `tokens_out` y `cost_usd` (más `attempts` en las estructuradas, con tokens y coste sumados entre reintentos). El coste sale de la tabla `MODEL_COSTS` de `app/services/llm_wrapper.py` (USD por millón de tokens). Un modelo que no está en la tabla cuesta 0 y deja un aviso `model_cost_unknown`. Si se agotan los reintentos, `llm_structured_call_exhausted` registra lo gastado.
- **Guardrails** de entrada (moderación, inyección de prompt, datos personales) y de salida (respuestas de baja confianza).
- **Cachés** exacta y semántica en Redis Stack (solo en el endpoint transaccional).
- **Sesiones conversacionales** (Sesión 5): memoria multi-turno y adjuntos PDF/Word en `/sessions`. Ver [más abajo](#sesión-5--memoria-conversacional-y-adjuntos).
- **Memoria comprimida, tier dinámico y Actor-Critic-Boss** (Sesión 5, directo): anclas heurísticas, resumen acumulativo, audiencia derivada en cada turno y revisión con un crítico independiente. Ver [más abajo](#compresión-tier-dinámico-y-actor-critic-boss).
- **Pipeline de embeddings y comparativa de chunking** (Sesión 7): `POST /embeddings/ingest`, ocho estrategias de chunking tras una interfaz común y `POST /embeddings/compare`. Ver [más abajo](#sesión-7--pipeline-de-embeddings).
- **Modelos configurables en runtime**: `GET/PUT /api/v1/config/models` cambia los modelos sin tocar `.env` ni reiniciar. Ver [más abajo](#configuración-de-modelos-en-runtime).

## Requisitos

- [uv](https://docs.astral.sh/uv/)
- Docker y Docker Compose

## Configuración

Crea un `.env` en la raíz del proyecto (no se sube a git). Hace falta al menos una API key; los demás valores son opcionales y estos son sus valores por defecto:

```env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

PRIMARY_MODEL=gpt-4o-mini
FALLBACK_MODEL=claude-haiku-4-5-20251001
LLM_TIMEOUT=30
LLM_RETRIES=2
REDIS_URL=redis://localhost:6379
CACHE_TTL=86400
SEMANTIC_CACHE_THRESHOLD=0.85
ESTIMATOR_API_BASE_URL=http://localhost:8000

# Sesión 5
MAX_CONVERSATION_TURNS=6        # pares user+assistant que guarda la ventana
MAX_ATTACHMENT_CHARS=60000      # recorte por adjunto extraído
METADATA_EXTRACTOR_MODEL=gpt-4o-mini
ANCHOR_DETECTION_MODE=heuristic # heuristic (regex, sin LLM) | llm (clasificador)
COMPRESSION_MODEL=gpt-4o-mini   # resumen acumulativo de turnos expulsados
CONVERSATIONAL_PROMPT_VERSION=v2
CRITIC_MODEL=gpt-4o-mini
BOSS_MAX_ITERATIONS=3           # rondas actor+crítico como máximo
```

Deja `REDIS_URL` con `localhost`: dentro de Docker el `docker-compose.yml` ya lo sobrescribe con `redis://redis:6379`, y con `redis` en el `.env` fallan las cachés cuando ejecutas algo fuera de Docker (tests, scripts, uvicorn local).

## Levantar el servicio

```bash
uv sync                          # dependencias locales (Streamlit y tests)
docker compose up -d --build     # API en :8000 + Redis Stack en :6379 (RedisInsight en :8001)
```

- Docs interactivas: http://localhost:8000/docs
- Health check: http://localhost:8000/health
- Logs: `docker compose logs -f estimator`

`app/` está montado como volumen con `--reload`, así que los cambios en código y plantillas se aplican sin reconstruir la imagen. **Reconstruye con `--build` cuando cambien las dependencias** del `pyproject.toml` (por ejemplo, tras añadir `pypdf` y `python-docx` en la Sesión 5; sin ellos los adjuntos devuelven 422). Si cambias el `.env`, recrea el contenedor con `docker compose up -d --force-recreate`. Las sesiones viven en memoria: cualquier reinicio de la API las borra.

### Cliente Streamlit

Corre en local, fuera de Docker, y llama a la API en `ESTIMATOR_API_BASE_URL`:

```bash
uv run streamlit run streamlit_app.py
```

Tres pestañas: **New estimation** (formulario transaccional), **Estimations** (historial de estimaciones con coste, duración, confianza, versión de prompt y caché) y **Conversation** (sesiones de la Sesión 5, ver más abajo).

### Llamada directa a la API

```bash
curl -X POST http://localhost:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{
        "description": "Admin portal for a B2B SaaS: SSO login, customer list, plan upgrades and an audit log.",
        "project_type": "web_saas",
        "detail_level": "medium",
        "output_format": "phases_table"
      }'
```

Valores válidos:

| Campo | Valores |
|---|---|
| `description` | 20–2000 caracteres |
| `project_type` | `mobile_app`, `web_saas`, `internal_tool`, `data_pipeline` |
| `detail_level` | `summary`, `medium`, `detailed` |
| `output_format` | `phases_table`, `line_items`, `narrative` |
| `reference_projects` | Opcional, hasta 5. Cada uno: `name` (1–120 caracteres), `description` (10–1000), `duration_weeks` (> 0), `cost_eur` (≥ 0) y, opcional, `team` (texto libre) |

Con `reference_projects`, el prompt del usuario añade un bloque `<reference_projects>` y el system prompt pide al LLM que los use para calibrar fases de alcance parecido y que diga en cuál se ha basado.

Para vaciar las cachés y forzar una nueva llamada al LLM: `docker exec estimator-redis redis-cli FLUSHALL`.

## Tests

```bash
uv run pytest
```

No llaman al LLM ni necesitan Docker ni Redis (el LLM, las cachés y la moderación se sustituyen por fakes) y tardan unos segundos. Cubren:

- **Prompts** (`tests/prompts/`): bloques condicionales, todas las combinaciones de formulario, `StrictUndefined`, y que `v2` solo cambia el tono respecto a `v1`.
- **Endpoint transaccional** (`tests/routers/test_estimations.py`): versiones de prompt, guardrails, caché exacta y semántica, errores 400/422/502.
- **Wrapper, esquema, cachés y guardrails** (`tests/test_llm_wrapper_structured.py`, `tests/test_cache_semantic.py`, `tests/test_guardrails_*.py`).
- **Sesiones** (`tests/test_sessions_*.py`, `tests/test_metadata_extractor.py`, `tests/routers/test_sessions.py`).
- **Compresión, tier y ACB** (`tests/test_compression.py`, `tests/test_tier_resolver.py`, `tests/test_acb.py`, `tests/test_sessions_live.py`).
- **Framework de evals** (`tests/test_evals.py`): dataset, las tres métricas y el runner en ambos modos con el LLM simulado.

## Evals (golden dataset)

A diferencia de los tests, los evals **llaman al LLM real** para medir la calidad de las estimaciones. Viven en `evals/`:

- `golden_dataset.json`: 16 casos con los cuatro tipos de proyecto, alcances pequeños y grandes, NDA/HIPAA/GDPR/PCI (tier `executive`), equipo de dos (`pm`), infraestructura (`developer`), deadline ajustado y dos fuera de alcance (uno vago y uno adversarial). Cada caso fija rangos, no cifras exactas: número de fases, coste en EUR, semanas, términos que deben aparecer y tier esperado.
- `metrics.py`: tres métricas binarias y deterministas (puntuación 1.0 o 0.0, y `details` explica el fallo):
  | Métrica | Comprueba |
  |---|---|
  | `SchemaAdherenceMetric` | las fases suman los totales, baja confianza ⇒ `Out of scope:`, nº de fases dentro del rango |
  | `CostBoundsMetric` | coste y semanas dentro del rango; los casos fuera de alcance exigen el sobre 0 EUR / 1 semana |
  | `ContentRecallMetric` | aparecen todos los `expected_in_summary` y al menos una tecnología esperada (se omite en fuera de alcance) |
- `run.py`: el runner CLI. Cada caso se lanza en una sesión nueva. Un rechazo del guardrail de entrada cuenta como "fuera de alcance" si el caso lo esperaba. El tier se compara con el esperado y se informa aparte, sin contar como métrica.

```bash
uv run python -m evals.run --mode actor                              # /sessions/{id}/estimate
uv run python -m evals.run --mode acb --output reports/acb.json      # /sessions/{id}/estimate-acb
uv run python -m evals.run --mode actor --case case-008-hipaa-executive --limit 3
uv run python -m evals.run --mode actor --http http://localhost:8000 # contra la API en Docker
```

Por defecto usa la app en proceso (`TestClient`) con tu `.env`, sin levantar servidor. Coste aproximado con `gpt-4o-mini`: 2 llamadas por caso en `actor` y hasta `2 × BOSS_MAX_ITERATIONS + 1` en `acb`. Con `--output` se guarda el informe en JSON (métricas por caso, tier, coste, decisión del Boss) para comparar `actor` frente a `acb` o un cambio de prompt. El proceso termina con código 0 solo si todos los casos pasan las tres métricas.

Los **tests del Paso 7** son de integración con `httpx.AsyncClient` sobre la app ASGI, con todo real salvo el LLM:

```bash
uv run pytest tests/test_sessions_integration.py -v
```

1. Dos peticiones en la misma sesión actualizan `ProjectMetadata`.
2. Un PDF adjunto real cambia la estimación (aparece una fase nueva y sube el coste).
3. Ocho turnos nunca envían al LLM más historial que `MAX_CONVERSATION_TURNS`.

## Versiones del prompt

Cada versión vive en `app/prompts/estimation/<versión>/` y se elige por petición con el query param `prompt_version` (por defecto `v1`):

```bash
curl -X POST "http://localhost:8000/api/v1/estimate?prompt_version=v2" \
  -H "Content-Type: application/json" \
  -d '{"description": "...", "project_type": "web_saas", "detail_level": "medium", "output_format": "phases_table"}'
```

| Versión | Qué cambia |
|---|---|
| `v1` | Consultor senior de estimación, tono técnico. |
| `v2` | Solo cambia el tono: tech lead que asesora a un fundador no técnico. Empieza con una frase de conclusión, usa lenguaje llano y señala el principal factor de coste. Ejemplos, tarifas y reglas son idénticos a `v1`. |

Una versión desconocida devuelve `422` sin llamar al LLM. La clave de la caché exacta incluye la versión y el hash de sus plantillas, así que las versiones no comparten respuestas y editar un `.j2` invalida las anteriores.

Cada render emite un evento `prompt_rendered` en los logs, con hashes y longitudes pero nunca el texto del prompt, porque la descripción puede contener datos del cliente:

```
[info] prompt_rendered  prompt_version=v2 template_hash=38c14b36bb1bb00a system_hash=256a9da6e3ac9e7e user_hash=09fcd9ce18ab32a2 system_chars=5389 user_chars=170 reference_projects=0
```

- `template_hash`: hash de todos los `.j2` de la carpeta de la versión. Si cambia sin que cambie `prompt_version`, alguien editó la versión sin crear una nueva.
- `system_hash` / `user_hash`: hash del texto renderizado. Para saber qué prompt exacto recibió el LLM, renderiza la misma petición en local y compara con `content_hash()` de `app/prompts/loader.py`.

Para añadir una versión nueva:

1. Copia la carpeta de la última versión a `vN/` y edita las plantillas (incluido el `{% include %}` de `examples.j2`).
2. Añade `VN = "vN"` al enum `PromptVersion` en `app/schemas/estimation.py`.
3. Añade sus tests en `tests/prompts/test_estimation_vN.py`.

---

## Sesión 5 — Memoria conversacional y adjuntos

Además de `POST /api/v1/estimate` (que no cambia), el servicio soporta **sesiones**: el cliente refina el alcance en varios turnos, adjunta documentación y el servicio recuerda el proyecto entre llamadas.

```
POST /sessions                             → 201 {"session_id": "<uuid v4>"}
GET  /sessions/{session_id}                → 200 {session_id, message_count, max_turns, metadata,
                                                  anchors_count, summary_chars, summary,
                                                  last_resolved_tier, last_tier_rule}
POST /sessions/{session_id}/estimate       → 200 EstimationResponse (+ tier, tier_rule)
POST /sessions/{session_id}/estimate-acb   → 200 ACBResponse (EstimationResponse + acb)
     multipart/form-data: transcript (20–80.000 caracteres), project_type, detail_level, output_format,
                          tier (opcional: executive | pm | developer | default), attachments[] (opcional)
```

```bash
curl -X POST http://localhost:8000/sessions                     # {"session_id":"abc-123"}

curl -X POST http://localhost:8000/sessions/abc-123/estimate \
  -F transcript="Queremos estimar un CRM llamado Nimbus en React + Postgres para el equipo de ventas." \
  -F project_type=web_saas -F detail_level=medium -F output_format=phases_table \
  -F attachments=@spec.pdf

curl -X POST http://localhost:8000/sessions/abc-123/estimate \
  -F transcript="Añade un módulo de facturación con Stripe." \
  -F project_type=web_saas -F detail_level=medium -F output_format=phases_table

curl http://localhost:8000/sessions/abc-123                     # ProjectMetadata y tamaño del historial
```

Errores: `404` sesión inexistente (o la API se reinició), `415` adjunto que no es `.pdf`/`.docx`, `422` adjunto ilegible, `400` guardrail de entrada (también sobre el texto de los adjuntos), `502` el LLM no cumple el esquema tras los reintentos.

En Streamlit, la pestaña **Conversation** crea la sesión al cargar la página, envía transcript y adjuntos, muestra el `ProjectMetadata` y el tamaño del historial en el panel lateral, y tiene un botón **New conversation** que crea una sesión nueva.

### Adjuntos: camino B (extracción local)

El texto del PDF/Word se extrae **dentro del servicio** con `pypdf` y `python-docx` (`app/attachments/extractor.py`), se recorta a `MAX_ATTACHMENT_CHARS` y se añade al transcript entre separadores:

```
--- attachment: spec.pdf ---
<texto extraído>
--- end attachment ---
```

Por qué B y no A (Files API de OpenAI/Anthropic):

- **Independiente del proveedor.** El wrapper sigue siendo texto entra / texto sale, así que el fallback OpenAI → Anthropic funciona igual con adjuntos; con la Files API cada proveedor sube y referencia los archivos a su manera.
- **Los guardrails ven el contenido.** Se ejecutan sobre el transcript ya enriquecido: un documento con instrucciones ocultas se bloquea igual que si viniera en el texto.
- **Control del prompt.** Decidimos cuánto texto entra, y una página corrupta o un archivo vacío no rompen la petición.
- **Prepara el módulo 3** (chunking y RAG sobre el texto extraído).

El coste: sin OCR, un PDF escaneado no aporta texto, y se pierde la maquetación (tablas, imágenes).

### Cómo se extrae `project_metadata`: extractor LLM

`ProjectMetadata` (`project_name`, `assumed_team_size`, `mentioned_technologies`, `agreed_scope`) vive fuera del historial y se inyecta cada turno en el system prompt (`app/prompts/conversation/v1/system.j2`) como bloque `<project_metadata>`. En el primer turno el bloque solo indica que aún no hay contexto.

Tras cada estimación validada, `app/sessions/metadata_extractor.py` hace una **segunda llamada** a un modelo barato (`METADATA_EXTRACTOR_MODEL`) con el prompt `app/prompts/metadata_extraction/v1/`: recibe el transcript (con adjuntos), la estimación y la metadata previa, y devuelve un `ProjectMetadata` en JSON validado con Pydantic. Se fusiona con el anterior: los campos simples se sobrescriben solo si vienen informados y las tecnologías se acumulan sin duplicados.

Por qué un extractor LLM y no una heurística con regex: el nombre del proyecto, el tamaño del equipo o el alcance aparecen con paráfrasis muy distintas ("un CRM llamado Nimbus", "1 designer, 2 developers"), `agreed_scope` es un resumen y no un patrón, y una lista de palabras marcaría "Stripe" aunque el usuario diga "sin Stripe". El coste es marginal: 1–2 s y unos 0,0002 $ por turno con `gpt-4o-mini` (estimado). Si la llamada falla, se conserva la metadata previa y la conversación sigue. Contra: una llamada más por turno, y el extractor también puede omitir datos.

### Historial y coherencia entre turnos

- **Ventana deslizante:** `ConversationHistory` guarda como máximo `MAX_CONVERSATION_TURNS` pares user+assistant en la ventana reciente. El system prompt no forma parte del historial: se regenera cada turno desde el `ProjectMetadata` actual, así que nunca se pierde. Los pares que salen de la ventana no se tiran: pasan por la política de compresión (ver abajo). El LLM recibe `[system] + [resumen?] + anclas + ventana + user actual` (`ConversationHistory.to_messages_list()`).
- **Última estimación como punto de partida:** la sesión guarda la última estimación (`Session.last_estimate`) y el prompt la incluye como `<current_estimate>`, con reglas para re-estimar el proyecto entero, no bajar el total al añadir alcance, quitar solo las fases del módulo eliminado y nombrar el proyecto. Sin esto, gpt-4o-mini estimaba solo lo nuevo y el total bajaba al añadir funcionalidades. Es una mejora del prompt verificada con el LLM real, no una garantía: no hay validador que lo imponga.
- **Memoria en proceso:** `SessionStore` es un `dict` en memoria del worker, sin base de datos ni Redis. Se pierde al reiniciar y no se comparte entre workers; es intencional en esta fase.
- **Sin cachés en el camino conversacional:** cada turno depende del historial y la metadata, así que `cached` es siempre `false`.

### Compresión, tier dinámico y Actor-Critic-Boss

Pipeline de cada turno (`EstimationService.estimate_conversational`):

1. Guardrail de entrada sobre el transcript enriquecido.
2. **Tier dinámico** (`app/sessions/tier_resolver.py`): el campo `tier` del formulario manda; si no viene, una cadena de reglas en orden decide sobre el transcript y la metadata acumulada, y gana la primera que encaja:
   | Regla | Tier | Dispara con |
   |---|---|---|
   | `nda_detected` | `executive` | NDA, confidential, embargo… (transcript o `agreed_scope`) |
   | `regulatory_context` | `executive` | HIPAA, GDPR, SOX, PCI-DSS, ISO 27001… (también en tecnologías) |
   | `technical_audience` | `developer` | ≥ 2 palabras de infraestructura distintas (Kubernetes, Terraform, Kafka…) |
   | `low_budget_pm` | `pm` | `assumed_team_size` ≤ 2 |
   | — | `default` | ninguna |

   Se recalcula en cada turno (una sesión pasa a `executive` el turno en que aparece un NDA). El prompt `conversation/v2` añade un bloque `<audience>` que cambia el tono y el enfoque, no las tarifas ni las reglas del `<current_estimate>`. La respuesta devuelve `tier` y `tier_rule`, y `GET /sessions/{id}` muestra el último.
3. Prompt + LLM + validadores + guardrail de salida (igual que antes).
4. **Compresión** (`app/sessions/compression/`): el turno se añade sin recortar y `CompressionPolicy` saca los pares que sobran de la ventana, de uno en uno:
   - **Anclas heurísticas** (`AnchorDetector`, `ANCHOR_DETECTION_MODE=heuristic`): regex sobre el mensaje del usuario (NDA firmado, contrato/SOW firmado, alcance congelado, presupuesto cerrado, compliance, deadline duro, obligación contractual, compromiso explícito). Si encaja, el par entero pasa a `history.anchors` y viaja literal en cada turno, sin expulsarse nunca. Con `llm` se usa un clasificador en `COMPRESSION_MODEL` y, si falla, se vuelve a la heurística.
   - **Summarizer acumulativo** (`CumulativeSummarizer`): el resto de pares expulsados se funden, junto con el resumen anterior, en un único resumen nuevo (prompt `conversation_summary/v1`, `COMPRESSION_MODEL`). Llega al LLM como primer mensaje del historial con la cabecera `[Earlier conversation summary …]`. Si la llamada falla se conserva el resumen previo; la ventana queda acotada igualmente.
5. `last_estimate` y extractor de `ProjectMetadata` (igual que antes).

**Actor-Critic-Boss** (`POST /sessions/{id}/estimate-acb`, `EstimationService.estimate_with_acb`):

- **Actor:** la misma llamada conversacional. En los reintentos recibe en el prompt de usuario un bloque `<critic_feedback>` con los problemas señalados.
- **Critic** (`app/services/critic.py`, prompt `critic/v1`, `CRITIC_MODEL`): auditor independiente que devuelve un `CriticFeedback` estructurado (`verdict` = `accept` | `needs_iteration` | `reject`, e `issues` con categoría, severidad y `field_path`). Recibe también la estimación anterior para detectar fases perdidas o totales que bajan sin que el usuario quite alcance. `needs_iteration` exige al menos un problema `critical`/`major`. Si el crítico falla, se acepta con confianza 0 (no bloquea el turno).
- **Boss** (`app/services/boss.py`): máquina de estados sin LLM. `accept` → devuelve; `needs_iteration` con rondas disponibles → vuelve a llamar al actor con el feedback; `reject` o sin rondas (`BOSS_MAX_ITERATIONS`) → **sintetiza**: el último borrador con las advertencias abiertas delante del resumen y la confianza a la mitad (mínimo 30). Si las advertencias citan cifras que el validador `summary_matches_totals` rechazaría, usa una versión compacta sin descripciones, para que la respuesta siga siendo válida.
- En la sesión se guarda **solo el resultado final** (un único par user/assistant, con el prompt limpio, sin el bloque del crítico). La respuesta incluye `acb`: las rondas con veredicto, confianza, problemas y la decisión del Boss.

Coste por turno: el camino normal hace 2 llamadas (estimación + extractor) y 1 más cuando hay que resumir; ACB hace hasta `2 × BOSS_MAX_ITERATIONS` + 1 (+1 resumen).

En Streamlit, la pestaña **Conversation** tiene un selector **Audience tier** (Auto = lo decide el servicio) y un interruptor **Review with Actor-Critic-Boss**; bajo cada respuesta se ve el tier y, con ACB, el rastro de auditoría. El panel lateral muestra anclas, resumen acumulativo y el último tier con la regla que lo decidió.

## Sesión 6 — Datos: catálogo, limpieza, PII y exportación

Objetivo de cierre: **presupuestos históricos limpios, normalizados y guardados en JSON estructurado** en `data/processed/`.

```bash
uv run python scripts/export_clean_budgets.py                         # sin seudonimizar
uv run python scripts/export_clean_budgets.py --pseudonymize memory   # Presidio + Faker, mapeo en memoria
uv run python scripts/export_clean_budgets.py --pseudonymize postgres # mapeo persistente (necesita Postgres)
uv run python scripts/preflight_s06.py                                # comprobación del entorno
```

Pipeline: catálogo YAML (solo fuentes `include`) → `FileSystemLoader` → `clean_budget_records` → `validate_with_policy` (Pandera) → seudonimización opcional → contrato Pydantic `CleanBudget` → JSON.

| Fichero de salida | Contenido |
|---|---|
| `budgets_clean.json` | Presupuestos válidos (`schema_version`, `count`, `budgets[]`) |
| `budgets_quarantine.json` | Recuperables tras revisión, con `reasons` |
| `budgets_discarded.json` | Estructuralmente inválidos, con `reasons` |
| `cleaning_report.json` | Recuentos, fallos por check, duplicados, linaje |

Con el corpus semilla: 6 ficheros → 1 duplicado colapsado (BUDGET-2024-0005, gana `signed_at` más reciente) → 4 válidos y 1 descartado (`total_amount: -50000`).

### Piezas

- `app/ingestion/catalog/` + `data/catalog/catalog.yaml`: catálogo validado con Pydantic (`include` / `review` / `exclude` con `decision_reason`). CLIs: `python -m app.ingestion.catalog.inspect data/seed` y `python -m app.ingestion.catalog.loader data/catalog/catalog.yaml`.
- `app/ingestion/architecture.py`: decisión CAG / RAG / híbrido (`python -m app.ingestion.architecture` → RAG para el Proyecto 2).
- `app/ingestion/parsers/`: `BudgetJsonParser` (markdown estructurado) y `TranscriptTxtParser` (con tags o legacy).
- `app/ingestion/cleaning/`:
  - `budget_records.py`: nulos disfrazados → `NA`, moneda en mayúsculas, fechas **parseadas valor a valor** (ISO y `dd/mm/yyyy`), importes a `float`, fases normalizadas, emails en minúsculas, dedup por hash + regla "último `signed_at`".
  - `schemas.py`: esquema Pandera v2 `strict=True` con todas las columnas declaradas y el check `phases_sum_matches_total`.
  - `policy.py`: válido / cuarentena / descartado, con motivo por fila. Un fallo a nivel de esquema manda todo el lote a cuarentena.
  - `export.py`: contrato `CleanBudget` y escritura de los cuatro JSON.
- `app/ingestion/pii/`: Presidio con `es_core_news_md`, reconocedores `BUDGET_ID` y `CLIENT_CODE`, seudonimizador HMAC consistente.
  - En la exportación, `contact` y `contact_email` se sustituyen **enteros** (`pseudonymize_value`, sin NER): ya sabemos que todo el campo es PII.
  - En `notes` solo se buscan emails con Presidio, más una sustitución literal de los nombres conocidos del propio registro. No se usa la detección de personas en texto libre, porque spaCy da falsos positivos que corrompen el texto ("Carga inversa…" → "Carga" detectada como persona).
  - Orden: primero el escaneo sobre el texto original y después la sustitución literal. Al revés, el escaneo volvería a seudonimizar los emails ya seudonimizados.
- `app/persistence/` + `alembic/`: tablas `pseudonym_mappings` e `ingestion_jobs` (Postgres `estimator-postgres`, puerto 5433 en el host).
- API: `POST /api/v1/ingestion/runs` (202) y `GET /api/v1/ingestion/jobs/{job_id}`.

### Diferencias con la referencia `estimator`

- Fechas mezcladas: allí `pd.to_datetime` vectorizado convertía `12/03/2024` en `NaT` y mandaba BUDGET-2024-0002 a cuarentena.
- El esquema no declaraba `phases`, `contact`, `notes`… y el informe salía con `column_in_schema` y `dtype('float64')` como ruido.
- El check de suma de fases se anunciaba pero no existía.
- No había exportación a JSON; aquí es el entregable.
- El modelo spaCy se instala como dependencia del `pyproject.toml` (funciona también en Docker); se elimina `unstructured`, que no usaba ningún código.

### Variables de entorno nuevas

| Variable | Default |
|---|---|
| `DATABASE_URL` | `postgresql+psycopg://estimator:estimator@localhost:5433/estimator` |
| `CATALOG_PATH` | `data/catalog/catalog.yaml` |
| `INGESTION_DATA_ROOT` | `data/seed` |
| `PROCESSED_DATA_DIR` | `data/processed` |
| `PRESIDIO_SPACY_MODEL` | `es_core_news_md` |
| `PSEUDONYM_FAKER_LOCALE` | `es_ES` |
| `PSEUDONYM_HASH_SALT` | `change-me-in-prod` |
## Sesión 7 — Pipeline de embeddings

Primer paso hacia la búsqueda semántica: convertir presupuestos históricos (JSON) en vectores. El módulo nuevo vive en `app/embedding_pipeline/` y expone un único endpoint. **En la Sesión 7 no se persistía nada**: los vectores se generaban en memoria y se devolvían por HTTP. Desde la Sesión 8 `POST /embeddings/ingest` persiste en pgvector y cambia de contrato (ver [Sesión 8](#sesión-8--almacén-vectorial-con-pgvector)); lo que sigue describe el contrato original de la Sesión 7.

Piezas:

- `schemas.py`: modelos Pydantic v2 (`Budget`, `BudgetComponent`, `Chunk`, `EmbeddedChunk`, `IngestRequest`, `IngestResponse`) con validadores explícitos (sector y complejidad como `Literal`, patrones de ids, horas de componentes = total, dependencias dentro del mismo presupuesto).
- `chunker.py` (`JSONStructuralChunker`): chunking **estructural**, un componente del presupuesto = un chunk. A cada chunk se le antepone una cabecera de contexto del presupuesto padre (proyecto, sector, año, tecnología) para que no pierda la pista de a quién pertenece. Cuenta tokens con `tiktoken`.
- `embedder.py` (`OpenAIEmbedder`): invoca `text-embedding-3-small` (1536 dims) en **batches** de 100, con reintento exponencial (1s/2s/4s) ante `RateLimitError` y logging por batch.
- `router.py`: orquesta `chunk → embed → stats`.

### Endpoint nuevo

```
POST /embeddings/ingest
  Input  (IngestRequest):  {"budgets": [ <Budget>, ... ]}
  Output (IngestResponse): {"chunks": [ <EmbeddedChunk>, ... ], "stats": {...}}
  200 OK · 422 validación Pydantic · 500 error de la API de embeddings (mensaje genérico, detalle en logs)
```

Aparece en Swagger (`http://localhost:8000/docs`). `data/budgets_sample.json` es un array y el endpoint espera `{"budgets": [...]}`. Para pegarlo en "Try it out", copia el cuerpo ya envuelto al portapapeles (PowerShell, desde `estimador/`) y pégalo sustituyendo el ejemplo:

```powershell
('{"budgets": ' + (Get-Content data\budgets_sample.json -Raw -Encoding utf8) + '}') | Set-Clipboard
```

Desde línea de comandos:

```bash
# httpie (envuelve el array en el campo "budgets")
http POST :8000/embeddings/ingest budgets:=@data/budgets_sample.json

# curl equivalente (bash)
curl -s -X POST http://localhost:8000/embeddings/ingest \
  -H 'Content-Type: application/json' \
  -d "{\"budgets\": $(cat data/budgets_sample.json)}" | python -m json.tool | head -40
```

Con el sample: 17 presupuestos → 60 chunks. Los 15 primeros (52 chunks, ~4.1k tokens, ~$0.00008) son el corpus del pre-ejercicio; `BUD-2024-016` (un componente "obeso" de ~1.4k tokens) y `BUD-2024-017` (tickets de una línea, chunks "huérfanos") se añadieron en el directo para que la comparativa de estrategias muestre los casos degenerados. En la copia de estimador, el `total_estimated_hours` de `BUD-2024-017` se corrigió a 140 (estimator7 trae 160, que no cuadra con la suma de sus componentes y el validador de `Budget` lo rechaza).

### Script CLI `compare.py`

Sanity check de los embeddings: embebe dos textos y devuelve su similitud coseno, calculada a mano con la biblioteca estándar (`math`), sin numpy ni scikit-learn. Reutiliza `OpenAIEmbedder`.

**Fuera del contenedor** (desde `estimador/`, con el `.env` cargado; `get_settings()` lee `OPENAI_API_KEY` del `.env`):

```bash
uv run python scripts/compare.py \
  --text-a "OAuth 2.0 authentication backend for fintech" \
  --text-b "JWT-based authorization service for banking app"
```

**Dentro del contenedor** (`scripts/` está bind-montado en `docker-compose.yml`; el servicio se llama `estimator`, no `estimador`):

```bash
docker compose exec estimator python scripts/compare.py \
  --text-a "OAuth 2.0 authentication backend for fintech" \
  --text-b "JWT-based authorization service for banking app"
```

Salida:

```
Text A: OAuth 2.0 authentication backend for fintech
Text B: JWT-based authorization service for banking app
Cosine similarity: 0.6329
```

En PowerShell, sustituye `\` por un backtick (`` ` ``) al final de cada línea, o escribe el comando en una sola línea.

Los resultados de las tres parejas de validación del enunciado (A cercana 0.5957, B no relacionada 0.1920, C genérica 0.5407) y su comentario están en [`app/embedding_pipeline/SANITY_CHECK.md`](app/embedding_pipeline/SANITY_CHECK.md).

### Comparativa de estrategias de chunking (sesión en vivo)

Ocho estrategias tras una interfaz común (`app/embedding_pipeline/base.py::Chunker`). Todas trocean **la misma representación textual** del corpus (helpers `render_component_text` / `serialize_budget` de `chunker.py`), cuentan tokens con el tokenizer del modelo de embeddings y emiten el mismo evento `chunking_done` (`n_chunks`, `extra_api_calls`, `extra_cost_usd`, `latency_ms`).

| Estrategia | Dónde | Idea | Coste extra en ingesta |
|---|---|---|---|
| `structural` | `chunker.py` | 1 componente = 1 chunk + cabecera del presupuesto | — |
| `fixed_size` | `strategies/fixed_size.py` | ventana de 512 tokens, solape 80; ignora fronteras (baseline) | — |
| `recursive` | `strategies/recursive.py` | separadores párrafo → línea → frase → palabra (LangChain) | — |
| `sentence_window` | `strategies/sentence_window.py` | indexa frases, devuelve ±2 frases en `metadata.window_text` (NLTK) | — |
| `semantic` | `strategies/semantic.py` | corta donde cae la similitud entre frases (percentil 95) | 1 pasada de embeddings |
| `propositional` | `strategies/propositional.py` | un LLM descompone cada componente en proposiciones atómicas | 1 llamada LLM por componente |
| `contextual_retrieval` | `strategies/contextual_retrieval.py` | Claude genera un contexto que sitúa el chunk en su presupuesto (prompt caching del documento padre) | 1 llamada LLM por componente |
| `hierarchical` | `strategies/hierarchical.py` | padres (presupuesto entero) + hijos (componentes) con `parent_chunk_id` | — |

El comparador (`comparison.py::ChunkingComparator`) trocea cada estrategia **una sola vez** (memoizado) y devuelve dos señales informales: estadísticos del corpus (nº de chunks, distribución de tokens min/p50/p95/max, huérfanos < 20 tokens, obesos > 800 tokens, coste y tiempo de ingesta) y el top-k por similitud coseno para un conjunto fijo de consultas (`data/test_queries.json`). Coseno y percentiles son stdlib (`similarity.py`).

```
POST /embeddings/compare
  Input:  {"budgets": [...], "queries": [...], "strategies": [...], "top_k": 3}
          strategies vacío = las 8; top_k entre 1 y 10
  Output: {"stats_per_strategy": {...}, "queries_per_strategy": {...}}
  200 · 400 estrategia desconocida · 422 validación · 500 sin API key / error de embeddings
```

CLI del comparador (`scripts/compare_chunkers.py`), que carga `data/budgets_sample.json` + `data/test_queries.json`:

```bash
# Solo estadísticos de las estrategias sin API (no necesita API key)
uv run python scripts/compare_chunkers.py --strategies structural,fixed_size,recursive,sentence_window,hierarchical --show-stats

# Estadísticos + coste de todas las estrategias
uv run python scripts/compare_chunkers.py --strategies all --queries all --show-stats --show-cost

# Top-k de una consulta para dos estrategias (con --resolve-parents muestra el padre)
uv run python scripts/compare_chunkers.py --strategies sentence-window,structural \
  --queries "OAuth authentication for fintech mobile app" --show-top-k 3

# Comparar dimensiones del modelo (1536 vs 768 / Matryoshka, parámetro `dimensions`)
uv run python scripts/compare_chunkers.py --models small-1536,small-768

# Generar el reporte de respaldo
uv run python scripts/compare_chunkers.py --strategies all --queries all \
  --show-stats --show-cost --output app/embedding_pipeline/COMPARISON_REPORT.md
```

Estadísticos reales de las estrategias sin API sobre el sample:

```
strategy         n_chunks  min  p50    p95    max   orphans  obese
structural       60        57   78.0   96.5   1391  0        1
fixed_size       63        57   79.0   108.7  512   0        0
recursive        23        10   183.0  488.5  494   1        0
sentence_window  78        3    21.0   82.0   101   34       0
hierarchical     77        57   81.0   231.8  1466  0        2
```

`semantic`, `propositional` y `contextual_retrieval` llaman a APIs externas durante la ingesta (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) y reportan su coste. Los modelos de `propositional` (`PROPOSITIONAL_CHUNKER_MODEL`, por defecto `gpt-4o-mini`) y `contextual_retrieval` (`CONTEXTUAL_CHUNKER_MODEL`, por defecto `claude-sonnet-4-5`) se pueden cambiar en runtime. `sentence_window` descarga `punkt_tab` de NLTK la primera vez.

Diferencias con estimator7:

- **Sin Instructor**: no se puede instalar junto a `openai>=3`, así que `propositional` pide un JSON Schema (`response_format`) y lo valida con Pydantic, igual que el `LLMWrapper`. Si la llamada falla o el JSON no valida, el componente se conserva entero como un único chunk.
- **El nombre del cliente nunca se embebe**: `serialize_budget` usa la misma cabecera que el chunker estructural (proyecto, sector, año, tecnología), sin `client_metadata.name`.
- **`chunk_id` sigue siendo trazable**: el validador de `Chunk` exige `{budget_id}::{localizador}[::…]` (p. ej. `BUD-2024-001::AUTH-001::p0`, `BUD-2024-001::parent`, `BUD-2024-001::r3`).

### Dependencias y scope

- Pre-ejercicio: `tiktoken>=0.7.0` (antes solo llegaba de forma transitiva vía `litellm`). `openai` ya estaba (`>=3.35.1`).
- Directo: `anthropic`, `langchain-text-splitters`, `langchain-experimental`, `langchain-openai`, `nltk`; `fakeredis` como dependencia de desarrollo. No se añade scikit-learn ni `sentence-transformers`; la coseno y los percentiles son stdlib. (`numpy` sigue en el proyecto desde la Sesión 04 por la caché semántica.)
- **Late chunking** se trata solo como concepto (requiere modelos con embeddings a nivel de token).
- **Fuera de scope** → **Sesión 08**: persistencia vectorial (pgvector), retrieval real y métricas formales de retrieval (recall@k, NDCG).

## Sesión 8 — Almacén vectorial con pgvector

Los chunks y sus embeddings se persisten en el mismo Postgres de la Sesión 6 (`estimator-postgres`, imagen `pgvector/pgvector:pg16`, puerto 5433 en el host). Dependencias nuevas: `asyncpg` (driver async), `pgvector` (tipo `vector` y operadores de distancia en SQLAlchemy) y el extra `sqlalchemy[asyncio]` (trae `greenlet`, que `sqlalchemy.ext.asyncio` necesita y SQLAlchemy ya no instala por defecto). `alembic` ya estaba.

### Esquema (migración `0002_session8_pgvector`)

La guía la llama "primera migración" (`0001_initial_schema`), pero aquí la 0001 ya contiene las tablas de la Sesión 6. Por eso, igual que en estimator8, el esquema de la Sesión 8 se encadena como 0002. Los modelos ORM equivalentes están en `app/embedding_pipeline/store/models.py` (`DocumentRow`, `ChunkRow`) y `alembic check` confirma que no hay diferencias con la base de datos.

```
documents (id, source_path, document_type, ingested_at, metadata JSONB)
    1 ──< N
chunks    (id, document_id → documents.id ON DELETE CASCADE, chunk_type, content,
           embedding vector(1536) NULL, metadata JSONB, created_at)
```

Índices: `ix_documents_source_path`, `ix_chunks_document_id`, `ix_chunks_chunk_type` y `ix_chunks_metadata_gin` (GIN sobre el JSONB).

```bash
docker compose run --rm estimator alembic upgrade head
```

### Por qué este diseño

**(a) Dos tablas y no una.** Un presupuesto genera N chunks: es una relación 1:N real. Con una sola tabla, el origen, el tipo y la fecha de ingesta del documento se repetirían en cada chunk, y nada impediría que dos chunks del mismo presupuesto discreparan en ellos. Con `documents` → `chunks`:
- El documento existe una sola vez. La comprobación de duplicado (`source_path` → 409) es una consulta sobre una fila, no sobre N.
- `ON DELETE CASCADE` garantiza que borrar un presupuesto borra todos sus chunks; no quedan vectores huérfanos que sigan apareciendo en las búsquedas.
- La ingesta crea las dos cosas en una transacción: o se guardan el documento y todos sus chunks, o nada.

**(b) `metadata` como JSONB y no como columnas.** Lo que se consulta siempre y es igual para todos va en columnas tipadas (`document_type`, `chunk_type`, `source_path`, fechas). El resto cambia según el chunker y la fuente (sector, tecnología, horas, complejidad, `component_id`; otras estrategias añaden partes, proposiciones o contexto). Con columnas, cada clave nueva costaría una migración y la tabla se llenaría de columnas casi siempre vacías. Con JSONB y su índice GIN se filtra por cualquier clave (`metadata @> '{"client_sector": "finance"}'`) sin tocar el esquema. Lo que se pierde es la validación de tipos en la base de datos; se recupera en la aplicación, porque Pydantic solo admite valores escalares en la metadata de un `Chunk`.

**(c) `cosine_distance` (`<=>`) y no L2 ni producto interno.** Los embeddings de OpenAI vienen normalizados a longitud 1. Con vectores normalizados las tres métricas ordenan igual: el producto interno es exactamente el coseno, y L2² = 2 − 2·cos. Así que no se elige por calidad del ranking, sino por tres motivos:
- Coseno no depende de esa normalización: si mañana cambiamos a un modelo que no normaliza, sigue midiendo solo la dirección. L2 y producto interno empezarían a premiar la longitud del vector.
- Es la convención de la literatura RAG, y la distancia en [0, 2] se lee bien. El `<#>` de pgvector devuelve el producto interno negativo, lo que confunde al leerlo.
- El índice HNSW del directo se creará con `vector_cosine_ops`. El operador de la query y la operator class del índice tienen que coincidir; si no, Postgres ignora el índice sin avisar y hace un sequential scan.

**(d) Sin índice vectorial, a propósito.** Con 17 documentos y 60 chunks, el sequential scan es exacto (recall del 100 %) y tarda milisegundos; casi toda la latencia de `/search` (≈200–500 ms) es la llamada a OpenAI para embeber la query. HNSW e IVFFlat son índices *aproximados*: cambian exactitud por velocidad, ocupan memoria, tardan en construirse y sus parámetros (`m`, `ef_construction`, `ef_search`, `lists`) solo se ajustan bien con datos reales. Ponerlo ahora sería optimizar sin haber medido. Este escaneo es la línea base contra la que el directo medirá el índice con `EXPLAIN ANALYZE` (hoy da `Seq Scan on chunks`). Los índices no vectoriales (FK, `chunk_type`, GIN) sí se crean, porque son higiene relacional normal.

### Otras decisiones

- **`vector(1536)` fijo.** Es la dimensionalidad de `text-embedding-3-small`. Está en el esquema y no en la configuración porque cambiarla obliga a re-embeber todo el corpus. Por eso `EMBEDDING_MODEL` tampoco se puede cambiar en runtime.
- **`embedding` nullable.** Permite insertar el chunk en una transacción y rellenar el vector después si el cálculo falla (ingesta asíncrona en sesiones posteriores). En esta sesión chunk y embedding se ingestan juntos, de forma atómica.
- **`ix_documents_source_path` no es único**, tal como pide el enunciado.
- **El `downgrade` no elimina la extensión `vector`**: es una operación de todo el clúster que podría romper otros objetos, y volver a crearla es gratis (`IF NOT EXISTS`).
- **Alembic sigue siendo síncrono (psycopg).** `env.py` registra el tipo `vector` (`ischema_names["vector"] = Vector`) para que `alembic check` reconozca esas columnas. El almacén async calcula su URL `asyncpg` a partir del mismo `DATABASE_URL` (`+psycopg` → `+asyncpg`, en `app/persistence/database.py`).

### `POST /embeddings/ingest` persistente

El endpoint ya no devuelve chunks ni vectores: persiste un documento y sus chunks y devuelve solo identificadores y métricas. Una petición = un documento.

```
POST /embeddings/ingest
  Input:  {"source_path": "data/budgets/budget_2024_q1_fintech.json",
           "document_type": "historical_budget",
           "content": { <Budget> }}
  200 OK:       {"document_id": 42, "chunks_created": 17,
                 "embedding_dimension": 1536, "ingestion_time_ms": 1240}
  409 Conflict: {"detail": "Document already ingested", "document_id": 42}
  422 validación Pydantic · 500 fallo del embedder o de la BD (mensaje genérico, detalle en logs)
```

Piezas: `app/embedding_pipeline/ingest_service.py` (`RagIngestService`, orquesta), `app/embedding_pipeline/store/repository.py` (`ChunkStore`, acceso a datos sin commits propios) y el router, que solo traduce excepciones a códigos HTTP.

Todo ocurre dentro de **una sola sesión async** de SQLAlchemy (`async with session.begin()`):

1. Comprueba que no existe un documento con ese `source_path` (si existe → 409).
2. Crea la fila en `documents` (`flush` para obtener el id, sin commit).
3. Ejecuta el chunker estructural sobre el JSON.
4. Llama al embedder **por lotes**: un único `embeddings.create` con el array de inputs (hasta 100 por lote), no uno por chunk. El cliente de OpenAI es síncrono, así que se ejecuta en `asyncio.to_thread` para no bloquear el event loop.
5. Crea todas las filas de `chunks` con `add_all` (el `chunk_id` trazable `BUD-…::COMP-…` va dentro de `metadata`).
6. Commit.

Si el embedder falla en el paso 4, la transacción hace rollback y la fila de `documents` del paso 2 desaparece: no quedan documentos huérfanos sin chunks. La comprobación de duplicados es a nivel de aplicación (no hay `UNIQUE` en `source_path`), así que dos ingestas idénticas simultáneas podrían colarse; es aceptable a esta escala.

```bash
# Ingestar el primer presupuesto del sample (bash + jq)
jq '{source_path: "data/budgets_sample.json::BUD-2024-001",
     document_type: "historical_budget", content: .[0]}' data/budgets_sample.json \
  | curl -s -X POST http://localhost:8000/embeddings/ingest \
      -H 'Content-Type: application/json' -d @-
```

### `POST /search` — búsqueda semántica

```
POST /search
  Input:  {"query": "REST API with OAuth authentication for fintech sector", "k": 5}
  200 OK: {"query": "...", "k": 5, "search_time_ms": 87,
           "results": [{"chunk_id": 156, "document_id": 12, "chunk_type": "budget_component",
                        "content": "...", "distance": 0.231, "metadata": {...}}]}
  422 query vacía o k fuera de [1, 50] (antes de gastar embeddings) · 500 fallo del embedder o de la BD
```

Piezas: `app/embedding_pipeline/retriever.py` (`SemanticRetriever`), `ChunkStore.search` y `app/embedding_pipeline/search_router.py`. Un corpus vacío devuelve 200 con `results: []`, no un error. `chunk_id` es la clave primaria de la fila en `chunks`; el id trazable `BUD-…::COMP-…` va en `metadata.chunk_id`.

La query se embebe con **el mismo modelo que en la ingesta** (`text-embedding-3-small`, reutilizando `get_embedder`): mezclar modelos haría que las distancias no significasen nada. Después se ordena en SQL por distancia coseno:

```python
distance = ChunkRow.embedding.cosine_distance(query_vector)   # operador <=>
stmt = (
    select(ChunkRow.id, ChunkRow.document_id, ChunkRow.chunk_type,
           ChunkRow.content, ChunkRow.metadata_, distance.label("distance"))
    .order_by(distance)
    .limit(k)
)
```

Por qué coseno y por qué todavía sin índice: ver [Por qué este diseño](#por-qué-este-diseño), puntos (c) y (d).

```bash
curl -s -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "REST API with OAuth authentication for fintech sector", "k": 5}'
```

### Script `query_examples.py`

Toma el relevo de `compare.py` (Sesión 7), que medía la similitud entre dos textos sueltos. Este script recorre el camino real de recuperación por HTTP: primero ingesta `data/budgets_sample.json` (un documento por presupuesto; los que ya existen responden 409 y se saltan, así que se puede relanzar sin duplicar nada) y luego lanza cinco queries contra `POST /search`. `compare.py` se conserva porque lo usa `SANITY_CHECK.md`.

| # | Ángulo | Query |
|---|---|---|
| 1 | Componente directo conocido (sanity check) | REST API development with JWT authentication for financial sector |
| 2 | Reformulación semántica | secure backend service with token-based access control for banking applications |
| 3 | Dominio distinto | mobile application for restaurant reservations |
| 4 | Consulta ambigua | integration with external system |
| 5 | Consulta muy específica | migration from monolith to microservices architecture using Kubernetes |

Para cada query imprime el top-5 con `chunk_id`, `distance` (4 decimales), `chunk_type` y los primeros 120 caracteres de `content`. Como esos 120 caracteres son siempre la cabecera de contexto del presupuesto (igual para todos sus chunks), se añade una columna con el id trazable `BUD-…::COMP-…` para saber qué componente es.

```bash
docker compose run --rm estimator python scripts/query_examples.py   # dentro de la red de compose
uv run python scripts/query_examples.py                              # desde el host (API en :8000)
uv run python scripts/query_examples.py --skip-ingest                # solo las búsquedas
```

El enunciado usa `docker compose run --rm ai_service python query_examples.py` como comando genérico. En este proyecto el servicio se llama `estimator` y los scripts viven en `scripts/`, así que el equivalente es la primera línea del bloque anterior (igual que en estimator8).

La URL se toma de `ESTIMATOR_BASE_URL`; si no está definida, el script prueba `http://localhost:8000` y `http://estimator:8000` con `GET /health`.

La salida real del script, ejecutado dentro del contenedor contra el corpus de ejemplo, está en [`output_examples.txt`](output_examples.txt).

Resultados con el corpus de ejemplo (17 presupuestos, 60 chunks):

| # | Top-1 | Distancia top-1 | Lectura |
|---|---|---|---|
| 1 | `BUD-2024-001::AUTH-001` | 0.4109 | Match esperado; el resto del top-5 es del mismo proyecto fintech. |
| 2 | `BUD-2024-001::AUTH-001` | 0.4074 | Mismo top-5 y distancias casi iguales sin compartir vocabulario: los embeddings capturan el significado. |
| 3 | `BUD-2024-007::SLOT-001` | 0.5691 | Sin match real: reservas de franjas de entrega y citas médicas, "parecidos" a reservar mesa. La distancia sube, pero no muchísimo: no hay un umbral claro que separe "irrelevante". |
| 4 | `BUD-2024-013::SCADA-003` | 0.5979 | Cinco proyectos de cuatro sectores con distancias casi empatadas (0.598–0.615): no hay un match dominante. |
| 5 | `BUD-2024-016::MONO-002` | 0.5617 | Encuentra el único proyecto de descomposición de un monolito; después la distancia salta (0.62 → 0.67) a resultados no relacionados. |

## Sesión 8 en directo — Indexación vectorial y tuning

Material del directo, portado de estimator8: cómo se **indexa** (HNSW), se **optimiza** (halfvec, `ef_search`) y se **opera** (monitorización y mantenimiento) el almacén vectorial del ejercicio. Nada de esto cambia el código de la aplicación ni la migración: los índices se crean a mano con los snippets SQL y se revierten al terminar. Así el estado "sin índice vectorial" del ejercicio ([Por qué este diseño](#por-qué-este-diseño), punto (d)) sigue siendo el punto de partida.

En estimator8 no hay filtros por metadata en SQL ni búsqueda híbrida (full-text + vector); por eso tampoco están aquí.

### Scripts Python (`scripts/*_s08.py`)

Se ejecutan con `docker compose run --rm estimator python scripts/<script>`. Reutilizan la configuración, la sesión async y el embedder del proyecto; `s08_common.py` es el módulo compartido (no es un script) y toma las 5 queries de `query_examples.py`, así que el benchmark y el script del ejercicio no pueden desincronizarse.

| Script | Qué hace |
|---|---|
| `measure_baseline_s08.py` | Latencia SQL de las 5 queries (1 calentamiento + 2 mediciones). Embebe las queries una sola vez, fuera del cronómetro. Ejecutar antes y después de crear el índice. |
| `sweep_ef_search_s08.py` | Prueba `hnsw.ef_search` en [10..200] con `SET LOCAL`, mide latencia y recall contra un seq scan forzado (la verdad exacta) y marca con ★ el valor recomendado. |
| `compare_indexes_s08.py` | Las 5 queries contra el índice `vector` y el `halfvec` (cada uno forzado por su expresión, sin borrar nada): top-5, coincidencias y latencias. |
| `report_index_sizes_s08.py` | Índices de `chunks`: tipo (btree/gin/hnsw), tamaño, `idx_scan` y último uso. |
| `insert_synthetic_chunks_s08.py` | Inserta chunks sintéticos con embeddings **reales** (`count`, por defecto 100). Limpieza: `DELETE FROM documents WHERE document_type = 'synthetic_test';` |

Única adaptación respecto a estimator8: en `estimador` el esquema `Chunk` es estricto (`chunk_id` debe ser `BUD-AAAA-NNN::…`), así que el script sintético usa el nuevo `OpenAIEmbedder.embed_texts()` en vez de construir objetos `Chunk`.

### Snippets SQL (`scripts/sql_s08/`)

psql vive en el contenedor de Postgres, que no monta `scripts/`: redirigir el archivo o pegar bloques.

```bash
docker compose exec -T estimator-postgres psql -U estimator -d estimator < scripts/sql_s08/01_create_hnsw.sql
docker compose exec estimator-postgres psql -U estimator -d estimator     # interactivo
```

| Orden | Snippet | Qué hace |
|---|---|---|
| 1 | `01_create_hnsw.sql` | Índice HNSW `vector_cosine_ops` (`m=16`, `ef_construction=128`) |
| 2 | `02_test_antipatron.sql` | `<=>` frente a `<->` con `EXPLAIN ANALYZE`: con el operador equivocado Postgres ignora el índice sin avisar |
| 3 | `03_create_halfvec.sql` | Índice HNSW sobre `(embedding::halfvec(1536))` |
| 4 | `04_monitoring_queries.sql` | `pg_stat_user_indexes`, filas vivas/muertas y operator class de cada índice |
| 5 | `05_maintenance_cycle.sql` | `ANALYZE` → `VACUUM ANALYZE` → `REINDEX CONCURRENTLY` |
| 99 | `99_revert_live_session.sql` | Borra índices vectoriales, sintéticos extra y el `ef_search` global (`-v keep_synthetic=N`) |

Query de monitorización canónica:

```sql
SELECT indexrelname, idx_scan, last_idx_scan,
       pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE relname = 'chunks'
ORDER BY idx_scan DESC;
```

Un índice vectorial con `idx_scan = 0` después de servir búsquedas casi siempre significa que el operador de la query no coincide con su operator class. Ojo: el contador se actualiza con un pequeño retraso, así que dentro del mismo script psql puede seguir en 0 justo después de usarse.

### Tuning de Postgres

Va en `docker-compose.yml` (servicio `estimator-postgres`): `shm_size: 1gb` (las construcciones de índices en paralelo usan memoria compartida), `shared_buffers=512MB`, `effective_cache_size=1536MB`, `work_mem=64MB`, `maintenance_work_mem=512MB` (cabe un HNSW entero sin escribir a disco) y `max_parallel_maintenance_workers=2`. Son valores conservadores de desarrollo; en producción escalan con la RAM. `hnsw.ef_search` no se fija globalmente: se ajusta por transacción con `SET LOCAL` (lo hace el script de barrido).

### Resultados observados en este repo

Con los 60 chunks reales, el planner elige el seq scan incluso con el HNSW creado: con tan pocas filas es más barato, y la línea base ya es de ~3 ms. Para que el índice se use hay que engordar el corpus. Con 3.000 chunks sintéticos (≈ $0.002 de embeddings; estimator8 usa 30.000 antes del directo):

| Prueba | Resultado |
|---|---|
| Antipatrón (`02`) | `<=>` → `Index Scan using chunks_embedding_idx`, 1,8 ms · `<->` → `Seq Scan`, 20,5 ms, sin ningún aviso |
| Barrido `ef_search` | recall 0,92 con 10–40 (40 es el default de pgvector), 0,96 con 80–120, 1,0 con 200 (13 ms, frente a ~20 ms del seq scan exacto) |
| halfvec (`03` + `compare`) | índice de 12 MB frente a 24 MB; top-5 idéntico en 4 de 5 queries (24/25 resultados) |
| Mantenimiento (`05`) | `ANALYZE`, `VACUUM` y `REINDEX CONCURRENTLY` sin errores; `idx_scan` se conserva tras el reindex |

Después se ejecutó `99_revert_live_session.sql` y se borraron los sintéticos: la base de datos volvió a 17 documentos y 60 chunks, sin índice vectorial.

## Configuración de modelos en runtime

Los modelos (`PRIMARY_MODEL`, `FALLBACK_MODEL`, `CRITIC_MODEL`, `METADATA_EXTRACTOR_MODEL`, `COMPRESSION_MODEL`, `PROPOSITIONAL_CHUNKER_MODEL`, `CONTEXTUAL_CHUNKER_MODEL`) se pueden **cambiar en caliente** sin tocar `.env` ni recrear contenedores.

```
GET /api/v1/config/models
  → {"models": {KEY: {"effective", "default", "overridden"}},
     "available_models": [...], "embedding_model": "...", "embedding_model_note": "..."}

PUT /api/v1/config/models
  Body: {"models": {"PRIMARY_MODEL": "gpt-4o", "CRITIC_MODEL": null}}   # null = volver al .env
  → mismo shape que el GET
  422 key desconocida / modelo fuera de catálogo · 400 modelo sin API key · 503 Redis caído
```

Cómo funciona (`app/services/runtime_config.py`):

- Los overrides viven en un hash de Redis (`estimator:runtime_config`): sobreviven a `--reload` y reinicios, y todos los workers los ven al instante. `.env` sigue siendo la capa de valores por defecto. Si Redis cae, las lecturas vuelven a los valores del `.env` y las escrituras devuelven 503.
- El wrapper y el servicio resuelven el modelo **en cada llamada** (`LLMWrapper.primary_model` es una propiedad), así que el cambio se aplica en la siguiente petición. El catálogo (`AVAILABLE_MODELS`) se filtra por las API keys configuradas. El PUT es todo o nada: si una entrada no es válida, no se aplica ninguna.
- Con un override del primario activo no hay fallback automático de proveedor (misma semántica que `model_override`: llamada directa, sin Router).
- Las cachés se particionan por modelo: la exacta ya lo hacía y la semántica incluye ahora el modelo en su bucket, así que cambiar de modelo nunca sirve respuestas generadas por otro.
- `EMBEDDING_MODEL` queda fuera a propósito: cambiarlo invalidaría todos los vectores almacenados.

```bash
http PUT :8000/api/v1/config/models models:='{"PRIMARY_MODEL": "gpt-4o"}'
http PUT :8000/api/v1/config/models models:='{"PRIMARY_MODEL": null}'
```

## Sesión 9 — Pipeline RAG de extremo a extremo

Cierra el bucle *transcripción → estimación* sobre el almacén vectorial de la sesión 8. Todo vive en `app/generation/rag/` (el paquete `app/embedding_pipeline/` se reutiliza tal cual).

```
POST /v1/estimate/from-transcript   (X-API-Key = ESTIMATE_API_KEY, 10/min, idempotente)
  └→ app/generation/rag/estimator.py::estimate_from_transcript
       1. query_reformulator.reformulate_query    transcripción → EstimationQuery (REFORMULATION_MODEL)
       2. compose_search_text + embed              texto técnico corto en inglés, alineado con el corpus
       3. retrieval.pipeline.retrieve              k-NN filtrado (sector) + umbral; soft-fail → "insufficient"
       4. truncate_to_token_budget + build_context_block   chunks enteros dentro de <source id=…>
       5. generate_estimate                        Estimate con módulos → tareas en engineer-days (GENERATION_MODEL)
       6. validate_citations                       ids inventados → 1 reintento correctivo; si persiste, confidence="low"
       7. check_coherence                          "insufficient" sin números; 1 reparación, si no 502
```

- `POST /v1/retrieval/search` (X-API-Key = `RETRIEVAL_API_KEY`, 120/min): recuperación filtrada (`sectors`, `project_year_min/max`, `chunk_types`, `distance_threshold`). Sustituye al `POST /search` de la sesión 8, que se mantiene por compatibilidad.
- Las dos claves son independientes y se comparan en tiempo constante (`app/routers/security.py`). Sin clave en `.env`, el router responde 401.
- Rate limiting por API key con slowapi (`app/routers/rate_limiting.py`) y cabecera `X-Request-ID` de correlación en todas las respuestas (middleware en `app/main.py`).
- Idempotencia (`app/generation/rag/idempotency.py`): misma `idempotency_key` → misma estimación sin volver a pagar el LLM. Redis si está disponible, dict en memoria si no.
- `LLMWrapper.complete_structured` acepta ahora `model_override` y `reasoning_effort` (este último solo se envía a modelos de razonamiento: gpt-5, o1, o3, o4).

```bash
http POST :8000/v1/estimate/from-transcript X-API-Key:$ESTIMATE_API_KEY \
  transcript=@data/seed/transcripts/transcripcion_2025-01-15_acme.txt idempotency_key=acme-1
```

## Sesión 10 — Búsqueda híbrida y reranking (y cuánto compensan)

El problema: "similar" no es "relevante". El embedding acerca el *payout* de un marketplace de e-commerce a una pasarela de pagos fintech porque los dos hablan de pagos. Hay dos técnicas, cada una con su propio interruptor:

| Técnica | Qué hace | Dónde |
|---|---|---|
| **Búsqueda híbrida** | Añade una rama léxica (full-text de Postgres: `plainto_tsquery` + `ts_rank_cd` sobre la columna generada `content_tsv` con índice GIN) y la fusiona con la vectorial mediante **Reciprocal Rank Fusion**: `score = Σ 1/(k + rank)`, `k = RRF_K = 60`. RRF fusiona por posición, no por puntuación, porque distancia coseno y `ts_rank_cd` no son comparables. | migración `0003_session10_fts`, `ChunkStore.search_lexical`, `app/generation/rag/retrieval/fusion.py` |
| **Reranking** | *Recall-then-rerank*: recupera muchos candidatos (`RETRIEVAL_RECALL_TOP_K = 50`) y un **cross-encoder** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, multilingüe y apto para CPU) puntúa cada par (consulta, chunk) y se queda con los `RERANK_TOP_N = 5` mejores. | `app/generation/rag/retrieval/reranker.py`, `pipeline.py` |

`app/generation/rag/retrieval/pipeline.py::retrieve()` compone las cuatro configuraciones con el mismo contrato de salida (`RetrievalResult`). El modo se resuelve por precedencia: **campo de la petición → override en runtime → `.env`**.

```bash
# Por petición
http POST :8000/v1/retrieval/search X-API-Key:$RETRIEVAL_API_KEY \
  query_text="Real-time payments gateway with fraud detection" search_mode=hybrid rerank:=true

# En caliente para todo el servicio (también lo usa /v1/estimate/from-transcript)
http PUT :8000/api/v1/config/retrieval search_mode=hybrid rerank:=true
http PUT :8000/api/v1/config/retrieval search_mode:=null rerank:=null   # volver al .env
```

Los defaults (`RETRIEVAL_SEARCH_MODE=vector`, `RERANKER_ENABLED=false`) reproducen la línea base de la sesión 9. El modelo del cross-encoder se carga la primera vez que se reordena: el arranque y los tests no necesitan torch. Los pesos se guardan en el volumen `hf_cache`.

### Medir: ¿compensa?

```bash
uv run alembic upgrade head                        # 0003: columna content_tsv + índice GIN
uv run python scripts/query_examples.py            # ingesta el corpus (idempotente)
uv run python -m app.generation.rag.retrieval.verify_reranker # el modelo carga y ordena bien un par trivial
uv run python scripts/eval_retrieval_s10.py --output evals/retrieval_s10_report.md
```

`scripts/eval_retrieval_s10.py` pasa el golden set `evals/golden_retrieval.json` por las cuatro configuraciones. Son 5 consultas, cada una anotada a mano con sus presupuestos relevantes y con trampas "similares pero irrelevantes". El script informa de:

- **Calidad**: precision@5 (fracción del top-5 cuyo `budget_id` es relevante) y MRR (posición del primer relevante), con su diferencia respecto a la línea base A.
- **Coste**: latencia media y p95 de la recuperación, y el factor frente a A. El embedding de la consulta se calcula una sola vez y no entra en el tiempo, porque es igual en las cuatro configuraciones; se mide solo lo que añade cada técnica.
- Desglose por consulta y top-5 de presupuestos recuperados en cada configuración, con los relevantes marcados.

El informe generado se guarda en `evals/retrieval_s10_report.md`.

### Resultados observados en este repo

Corpus base (17 presupuestos, 60 chunks), 5 consultas y 3 ejecuciones cronometradas por consulta y configuración. El reranker corre en CPU en el host.

**Diferencia con la referencia `ai-engineering-session_10`: la rama léxica usa OR.** La referencia usa `plainto_tsquery`, que une todos los términos con AND. Con descripciones de proyecto (más de 10 términos), ningún chunk los contiene todos, así que la rama léxica devolvía **0 resultados en las 5 consultas** y B y D salían idénticas a A y C. `search_lexical` reescribe `&` como `|`: un chunk coincide si comparte cualquier término, y `ts_rank_cd` ordena primero los que coinciden en más. Ahora la rama léxica devuelve entre 11 y 35 candidatos por consulta.

| Config | Búsqueda | Rerank | Precision@5 | MRR | Latencia media | × A |
|---|---|---|---|---|---|---|
| A | Vector | No | 0,92 | 1,00 | 51 ms | 1,0× |
| B | Híbrida | No | 0,88 | 1,00 | 56 ms | 1,1× |
| C | Vector | Sí | 0,92 | 1,00 | 4.644 ms | 90× |
| D | Híbrida | Sí | 0,92 | 1,00 | 5.650 ms | 110× |

Lectura:

- **Con este corpus, ninguna de las dos técnicas mejora la precisión media.** La línea base ya está cerca del techo: el primer resultado siempre es relevante (MRR 1,0) y solo falla el quinto puesto en Q3 y Q4.
- **La híbrida empeora un poco (−0,04) y cuesta +5 ms.** En Q1 la rama léxica sube la migración de core bancario (BUD-2024-016, del mismo sector pero no anotada) por encima de BUD-2024-003 (1,00 → 0,80). En Q4 cambia una trampa por otra: la logística de almacén (BUD-2024-014) por la monitorización remota de pacientes (BUD-2024-010), que comparte palabras como *monitoring* e *ingestion*.
- **El reranking compensa ese error, pero no mejora la base.** C y D dan exactamente el mismo top-5. En Q4 sube un relevante en lugar de la trampa (0,80 → 1,00) y en Q1 hace el mismo cambio a BUD-2024-016 (1,00 → 0,80). Cuesta unas 100 veces más de latencia: ~5 s por consulta para reordenar 50 candidatos en CPU.
- **Contraste con la referencia.** `ai-engineering-session_10`, ejecutada con su propio código y su corpus, da 0,92 en las cuatro configuraciones. A y C coinciden consulta por consulta con estimador. B sale idéntica a A porque su rama léxica con AND devuelve 0 chunks, así que en la referencia la búsqueda híbrida nunca llega a participar.

### Conclusiones

Usaríamos la **configuración A (búsqueda vectorial, sin reranking)**, con las otras tres disponibles por petición o en caliente. Es la que tiene la mejor precisión (0,92, MRR 1,0: el primer resultado siempre es relevante) y la menor latencia (~50 ms). La búsqueda híbrida no compensa aquí: los presupuestos son textos cortos en inglés y muy distintos entre sí, y lo que añade la rama léxica son coincidencias de palabras sueltas (*monitoring*, *integration*) que meten presupuestos de otra funcionalidad y bajan la precisión a 0,88. **El reranking no justifica su latencia en este caso.** Su ganancia neta es cero (acierta en Q4 y falla en Q1) y cuesta ~90 veces más, unos 5 s por consulta en CPU. Ese coste parece asumible en `/v1/estimate/from-transcript`, donde la generación con gpt-5 ya tarda decenas de segundos, pero pagar 5 s por nada sigue sin tener sentido. En `/v1/retrieval/search`, que es interactivo, sería inaceptable. Además, en el flujo de estimación el filtro por sector que saca la reformulación ya bloquea el error típico que el enunciado quiere evitar: que se cuele un presupuesto de pagos fintech en una consulta de e-commerce. Esta decisión tiene dos límites que conviene dejar escritos. Con 5 consultas, cada cambio en el 5.º puesto mueve la media ±0,04, así que las diferencias medidas son pequeñas. Y fuera del golden set sí vimos esa confusión cuando la consulta no menciona el sector: para "Online store where customers pay by card…", la pasarela fintech BUD-2024-003 sale 2.ª y 3.ª. Por eso revisaríamos la decisión si el corpus crece o si aparecen transcripciones ambiguas sin sector claro, ampliando antes el golden set con esos casos. Si el reranking llegara a ganar, empezaríamos bajando `RETRIEVAL_RECALL_TOP_K` (por ejemplo a 20) para reducir su coste más o menos en proporción.