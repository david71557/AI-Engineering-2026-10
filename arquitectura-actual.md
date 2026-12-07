# Diagnóstico arquitectónico — Sesión 09 (pre-work)

Estado del servicio IA `estimador` al cierre de la Sesión 08, comportamiento observado al pasarle una
transcripción cruda, fallos concretos y propuesta de evolución hasta cerrar el bucle
transcripción → estimación fundamentada en presupuestos históricos.

> **Cómo está escrito.** Observaciones en español; comandos, payloads y nombres de campo en inglés.
> Toda la salida de la sección 2 es **real**: se ejecutó el 2026-12-07 contra el stack local
> (FastAPI + Postgres 16/pgvector 0.8.7 + Redis), con el corpus de `data/budgets_sample.json`
> ingestado (17 presupuestos → 60 chunks).

> **Nota de fidelidad.** El enunciado nombra los módulos de forma genérica (`ingest/`,
> `embedding_pipeline/`, `storage/`). Este documento describe los módulos **reales** del repo:
> `app/ingestion/` (pipeline batch offline), `app/embedding_pipeline/` (chunking, embedding, ingesta,
> retriever y `store/`) y `app/persistence/` (motores SQLAlchemy sync + async). Además, a diferencia
> del caso genérico, `estimador` **ya tiene** un camino transcripción → estimación (Sesión 5,
> `POST /sessions/{id}/estimate`). El hueco no es "no hay estimación", sino que **esa estimación no
> toca el almacén vectorial**.

---

## 1. Diagrama de la arquitectura actual

Tres capas. El servicio IA baja un nivel. Verde = implementado y conectado. El **borde amarillo**
marca dónde acaba cada camino. Hay **dos islas** dentro del servicio IA y **ninguna flecha las une**:
la isla de estimación (izquierda) nunca llama al retriever, y la isla RAG (derecha) termina en
`/search` devolviendo chunks.

```mermaid
flowchart TB
    subgraph FE["① Frontend"]
        ST["streamlit_app.py<br/>(formulario + chat por sesión)"]
    end

    subgraph BIZ["② Backend de negocio"]
        NB["No existe en este repo:<br/>Streamlit / curl llaman directo a FastAPI"]
    end

    subgraph AI["③ Servicio IA — estimador (FastAPI)"]
        direction TB

        subgraph API["Endpoints HTTP (app/routers · app/embedding_pipeline/*router)"]
            EpEst["POST /api/v1/estimate<br/>description ≤ 2000 chars"]
            EpSes["POST /sessions/{id}/estimate<br/>(+ /estimate-acb)<br/>transcript ≤ 80 000 chars"]
            EpIng["POST /embeddings/ingest"]
            EpSearch["POST /search"]
            EpCmp["POST /embeddings/compare"]
            EpRuns["POST /api/v1/ingestion/runs"]
        end

        subgraph EST["Isla A · estimación (Sesiones 2–5)"]
            Svc["services/estimation.py<br/>EstimationService (conductor)"]
            Guard["guardrails/<br/>input · output"]
            Cache["services/cache.py + cache/semantic.py<br/>(Redis: exact + semantic)"]
            Sess["sessions/<br/>metadata_extractor · compression · tier"]
            Prompt["prompts/ (Jinja2 versionado)<br/>tarifas fijas 500 €/día"]
            LLM["services/llm_wrapper.py<br/>Instructor → LLM"]
            ACB["services/boss.py · critic.py"]
        end

        subgraph RAG["Isla B · RAG (Sesiones 6–8)"]
            Ingest["ingestion/ (batch offline)<br/>catalog → loader → parser<br/>→ cleaning → PII → export"]
            Chunk["embedding_pipeline/chunker.py<br/>JSONStructuralChunker<br/>(1 chunk = 1 componente)"]
            Emb["embedding_pipeline/embedder.py<br/>text-embedding-3-small · 1536d"]
            IngSvc["embedding_pipeline/ingest_service.py<br/>1 transacción"]
            Retr["embedding_pipeline/retriever.py<br/>SemanticRetriever (k-NN)"]
            Store[("store/ + persistence/<br/>pgvector: documents 1─N chunks<br/>cosine &lt;=&gt; · seq scan · sin filtros")]
        end
    end

    ST -->|"JSON EstimationRequest"| EpEst
    ST -->|"multipart: transcript + adjuntos"| EpSes
    EpEst --> Svc
    EpSes --> Sess --> Svc
    Svc --> Guard
    Svc --> Cache
    Svc --> Prompt --> LLM
    EpSes -.-> ACB --> LLM
    LLM -->|"EstimationResult (fases, €, semanas)"| EpSes

    EpRuns --> Ingest
    EpIng -->|"Budget JSON"| IngSvc --> Chunk --> Emb
    IngSvc -->|"document + chunks + vectores"| Store
    EpSearch --> Retr
    Retr -->|"embed_one(query)"| Emb
    Retr -->|"k-NN coseno"| Store
    Store -->|"top-k chunks + distance"| Retr
    Retr -->|"SearchResponse: chunks, no estimación"| EpSearch

    classDef done fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px,color:#1b5e20;
    classDef edge fill:#fff8e1,stroke:#f9a825,stroke-width:3px,stroke-dasharray:4 3,color:#5d4037;
    classDef none fill:#f5f5f5,stroke:#9e9e9e,stroke-dasharray:3 3,color:#616161;

    class Svc,Guard,Cache,Sess,Prompt,LLM,ACB,Ingest,Chunk,Emb,IngSvc,Retr,Store,EpEst,EpIng,EpCmp,EpRuns,ST done;
    class EpSes,EpSearch edge;
    class NB none;
```

**Lectura del diagrama.** Cada isla funciona por separado:
- **Isla A** acepta una transcripción por `/sessions/{id}/estimate`, extrae metadata y genera una
  estimación con Instructor. Sus únicas fuentes son el texto de la conversación, unos ejemplos fijos
  y las tarifas del prompt.
- **Isla B** trocea, embebe y persiste presupuestos (`/embeddings/ingest`) y recupera los *k* chunks
  más cercanos a un texto (`/search`).

Los dos bordes amarillos son los finales de cada camino: `/sessions/.../estimate` devuelve una
estimación **sin fundamento histórico**, y `/search` devuelve **chunks sin estimación**.
`EstimationService` no importa ni recibe el `SemanticRetriever`. El prompt de estimación ya tiene un
hueco `<reference_projects>`, pero solo se rellena si quien llama lo envía a mano en el JSON.

---

## 2. Trace anotado de `02_ambiguous.txt`

Cliente: Casa Castaño, tienda gourmet física (2.854 caracteres de transcripción). Quiere "vender por
internet", "algo de puntos o un club" para fidelizar, "un panel" con pedidos, stock y gráficas, "que
la gente pague con tarjeta" y "un correo cuando alguien compra". Divaga (la tienda del 92, el primo
en Francia) y pide "decidme un número".

**Preparación (una vez):**

```bash
# Desde estimador/
docker compose up -d
# Ingesta idempotente del corpus (17 presupuestos; 409 = ya ingestado, re-ejecutar no duplica)
docker compose run --rm estimator python scripts/query_examples.py
```

**Trace** (script cliente en `examples/trace_s09.py`; no añade comportamiento al servicio):

```bash
# Desde la raíz del repo, con la API en :8000
export OPENAI_API_KEY=sk-...
uv run examples/trace_s09.py examples/transcripts/02_ambiguous.txt
```

### Paso 1 — Embeber la transcripción completa

No hay endpoint que devuelva el vector crudo (embeber ocurre dentro de `/search`), así que el script
llama a OpenAI con el mismo modelo que el servicio.

```text
STEP 1 — embedding of the full transcript
transcript      : examples\transcripts\02_ambiguous.txt
model           : text-embedding-3-small
dimensionality  : 1536
L2 norm         : 0.999691
first component : 0.006233
last component  : 0.019012
```

> **Comentario.** Un único vector de 1536 dimensiones resume toda la reunión: cinco intenciones
> distintas más el ruido conversacional. Representa "de qué se habló", no "qué hay que construir".
> La norma ≈ 1 confirma que el vector viene normalizado, así que la distancia coseno es directamente
> comparable entre consultas.

### Paso 2 — Búsqueda semántica (top-5)

```bash
curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d "$(jq -n --rawfile q examples/transcripts/02_ambiguous.txt '{query: $q, k: 5}')"
```

Resumen impreso por el script:

```text
STEP 2 — POST /search  (k=5, query = full transcript)
search_time_ms  : 559
results         : 5

  rank  chunk_id  distance  sector        budget_id       content
     1        49    0.6104  ecommerce     BUD-2024-005    [Project: Headless e-commerce storefront ...] Component: Product catalog API
     2        50    0.6158  ecommerce     BUD-2024-005    [Project: Headless e-commerce storefront ...] Component: Cart and checkout service
     3        51    0.6395  ecommerce     BUD-2024-005    [Project: Headless e-commerce storefront ...] Component: Personalized recommendations
     4        52    0.6405  ecommerce     BUD-2024-005    [Project: Headless e-commerce storefront ...] Component: Storefront PWA
     5        60    0.6432  ecommerce     BUD-2024-008    [Project: Fashion returns management and resale portal] Component: Returns portal
```

Respuesta cruda (el campo `query` repite la transcripción entera y se abrevia aquí; `results` va tal
cual):

```json
{
  "query": "<contenido completo de 02_ambiguous.txt, 2854 caracteres>",
  "k": 5,
  "search_time_ms": 559,
  "results": [
    {
      "chunk_id": 49, "document_id": 38, "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
      "distance": 0.6104461032179884,
      "metadata": {"year": 2024, "chunk_id": "BUD-2024-005::CATALOG-001", "budget_id": "BUD-2024-005", "complexity": "medium", "component_id": "CATALOG-001", "client_sector": "ecommerce", "estimated_hours": 150, "main_technology": "node"}
    },
    {
      "chunk_id": 50, "document_id": 38, "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Cart and checkout service\nDescription: Stateless cart service with promotion engine, tax calculation and a checkout orchestration that integrates the payment provider.\nTech stack: node, redis, postgresql\nComplexity: high\nEstimated hours: 140",
      "distance": 0.6158488650010163,
      "metadata": {"year": 2024, "chunk_id": "BUD-2024-005::CART-002", "budget_id": "BUD-2024-005", "complexity": "high", "component_id": "CART-002", "client_sector": "ecommerce", "estimated_hours": 140, "main_technology": "node"}
    },
    {
      "chunk_id": 51, "document_id": 38, "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Personalized recommendations\nDescription: Collaborative-filtering recommendations served from a feature store and exposed as a low-latency API for product and cart pages.\nTech stack: node, redis\nComplexity: medium\nEstimated hours: 110",
      "distance": 0.63953357027064,
      "metadata": {"year": 2024, "chunk_id": "BUD-2024-005::RECO-003", "budget_id": "BUD-2024-005", "complexity": "medium", "component_id": "RECO-003", "client_sector": "ecommerce", "estimated_hours": 110, "main_technology": "node"}
    },
    {
      "chunk_id": 52, "document_id": 38, "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Storefront PWA\nDescription: Progressive web app storefront consuming the headless APIs with server-side rendering for SEO.\nTech stack: next_js, react\nComplexity: low\nEstimated hours: 60",
      "distance": 0.6405134598639621,
      "metadata": {"year": 2024, "chunk_id": "BUD-2024-005::STORE-004", "budget_id": "BUD-2024-005", "complexity": "low", "component_id": "STORE-004", "client_sector": "ecommerce", "estimated_hours": 60, "main_technology": "node"}
    },
    {
      "chunk_id": 60, "document_id": 41, "chunk_type": "budget_component",
      "content": "[Project: Fashion returns management and resale portal]\n[Client sector: ecommerce | Year: 2023 | Main tech: dotnet]\n\nComponent: Returns portal\nDescription: Self-service returns portal with label generation, reason capture and automatic restock or resale routing.\nTech stack: dotnet, sqlserver\nComplexity: medium\nEstimated hours: 140",
      "distance": 0.6432174995124424,
      "metadata": {"year": 2023, "chunk_id": "BUD-2024-008::RET-001", "budget_id": "BUD-2024-008", "complexity": "medium", "component_id": "RET-001", "client_sector": "ecommerce", "estimated_hours": 140, "main_technology": "dotnet"}
    }
  ]
}
```

### Paso 3 — Lectura de los chunks devueltos

| # | Chunk (componente) | Presupuesto / sector | Distancia | ¿Relevante para Casa Castaño? |
|---|---|---|---|---|
| 1 | `CATALOG-001` Product catalog API · 150 h | `BUD-2024-005` (headless storefront, 460 h) / ecommerce | 0.6104 | **Parcial.** Necesita un catálogo, pero no GraphQL + Elasticsearch + multidivisa. |
| 2 | `CART-002` Cart and checkout · 140 h | `BUD-2024-005` / ecommerce | 0.6158 | **Sí en función, no en escala.** Es el "pagar con tarjeta" que pide, pero con motor de promociones e impuestos. |
| 3 | `RECO-003` Personalized recommendations · 110 h | `BUD-2024-005` / ecommerce | 0.6395 | **No.** No ha pedido recomendaciones; entra por arrastre del mismo proyecto. |
| 4 | `STORE-004` Storefront PWA · 60 h | `BUD-2024-005` / ecommerce | 0.6405 | **Parcial.** Una tienda web sí; PWA con SSR es más de lo necesario. |
| 5 | `RET-001` Returns portal · 140 h | `BUD-2024-008` (devoluciones de moda) / ecommerce | 0.6432 | **No.** No ha mencionado devoluciones. |

> **Comentario honesto.** El sector acierta (los cinco son `ecommerce`), pero el resultado es pobre
> para estimar:
> 1. **Un solo presupuesto acapara el top-5.** 4 de 5 chunks son de `BUD-2024-005`, una plataforma
>    headless de 460 h con recomendaciones por filtrado colaborativo: un orden de magnitud más
>    compleja que lo que necesita una tienda gourmet.
> 2. **El presupuesto que más se parece no aparece.** `BUD-2024-017` ("Bare-bones e-commerce MVP":
>    login, lista de productos, carrito, checkout con tarjeta, email de pedido y página de admin,
>    140 h en total) cubre casi literalmente lo que pide Rubén. Con `k=50` sus chunks salen en los
>    puestos 7, 8, 9, 10, 18 y 22, a distancias de 0.656–0.692: a solo ~0.045 del primer resultado.
> 3. **Distancias altas y comprimidas.** El top-5 cae en 0.610–0.643 (banda de 0.033). Como
>    referencia, la query en inglés técnico de `query_examples.py` ("REST API … JWT … financial
>    sector") obtiene 0.41 contra su presupuesto. Aquí ningún chunk destaca con claridad.
> 4. **Nadie cubre la fidelización.** Ningún presupuesto del corpus tiene puntos, club o loyalty; el
>    sistema no lo sabe ni lo señala.

### Comportamiento observado en los endpoints de estimación (complementario)

Para registrar el comportamiento completo con la transcripción cruda, se enviaron los 2.854
caracteres también a los dos endpoints que generan estimaciones:

| Llamada | Resultado |
|---|---|
| `POST /api/v1/estimate` (`description` = transcripción) | **422** `string_too_long`: "String should have at most 2000 characters". El endpoint principal no admite una transcripción real. |
| `POST /sessions` + `POST /sessions/{id}/estimate` (multipart `transcript=…`, `web_saas`, `medium`, `phases_table`) | **200** en 15,7 s · `gpt-4o-mini` · 0,0015 $. 8 fases, **16 semanas, 40.000 €**, `confidence_pct=70`. Incluye "user accounts & loyalty program" (7.500 €) y "analytics dashboard" (5.000 €). |

> **Comentario.** La estimación conversacional sale "razonable", pero **no menciona ningún
> presupuesto histórico** (ni `BUD-2024-017` ni ningún otro). Además, **cada fase cuesta exactamente
> semanas × 2.500 €**, que son los 500 €/día de desarrollador fijados en
> `prompts/conversation/v2/system.j2`: las cifras salen de la tarifa del prompt, no del histórico.
> Para comparar: el MVP histórico más parecido son 140 h (≈ 8.750 € a 62,50 €/h). La plataforma
> headless que domina el retrieval son 460 h (≈ 28.750 €). La estimación generada equivale a unas
> 640 h, y nada en la respuesta permite saber de dónde sale ni contra qué se calibró.

---

## 3. Diagnóstico: cinco fallos identificados

Todos anclados en la evidencia de la sección 2.

### Fallo 1 — Las dos islas no se tocan: la estimación no usa el almacén vectorial
- **Problema observado:** con la misma transcripción, `/search` devuelve presupuestos de ecommerce,
  pero `/sessions/{id}/estimate` genera 16 semanas / 40.000 € sin citar ninguno. Todas sus fases son
  semanas × 2.500 € (la tarifa del prompt).
- **Causa probable:** `EstimationService` (el conductor) no recibe ni llama al `SemanticRetriever`.
  El hueco `<reference_projects>` del prompt existe, pero solo se rellena desde el JSON de la
  petición (`EstimationRequest.reference_projects`, máximo 5, escrito a mano), nunca desde pgvector.
- **Propuesta de solución:** cablear **retrieval → augmentation** dentro del conductor: recuperar
  presupuestos, convertirlos al contrato de `reference_projects` y exigir en la salida qué
  presupuestos se usaron como referencia (trazabilidad).

### Fallo 2 — La transcripción entera se usa como query y se recupera el presupuesto equivocado
- **Problema observado:** el top-5 lo acapara `BUD-2024-005` (plataforma headless de 460 h), y el
  presupuesto que mejor encaja en alcance y escala, `BUD-2024-017` (MVP de 140 h), cae al puesto
  7–10, a ~0.045 de distancia del primero.
- **Causa probable:** no hay ninguna etapa entre la transcripción y `embed_one`. El vector es la
  media de cinco intenciones más ruido (la tienda del 92, el primo en Francia, "decidme un número"),
  así que gana el presupuesto con más vocabulario de e-commerce genérico, no el de alcance
  equivalente.
- **Propuesta de solución:** una etapa de **comprensión de query** que destile la transcripción en un
  brief estructurado (features, escala, sector, restricciones) y lance **una consulta por feature**
  en lugar de una consulta con todo mezclado.

### Fallo 3 — Desajuste de idioma y registro entre query y corpus
- **Problema observado:** la mejor distancia es 0.61, frente a 0.39–0.41 que obtienen queries en
  inglés técnico contra sus presupuestos (`output_examples.txt`, `/search` en la Sesión 8). Las cinco
  quedan en una banda de 0.033: ninguna destaca.
- **Causa probable:** la query es español coloquial ("que la gente pague con tarjeta", "un panel con
  el café") y el corpus es inglés técnico ("checkout orchestration that integrates the payment
  provider"). Con este trace no se puede separar cuánto se debe al idioma y cuánto al ruido del
  Fallo 2: es una hipótesis que hay que medir.
- **Propuesta de solución:** normalizar la consulta a una **spec canónica** en inglés técnico (mismo
  idioma y registro que el corpus) antes de embeber. Para validarlo: repetir el trace con la spec y
  comparar distancias y ranking.

### Fallo 4 — El resultado son componentes sueltos, sin totales ni diversidad
- **Problema observado:** cada hit es un componente ("Cart and checkout service · 140 h") sin el
  total de su presupuesto (460 h), y 4 de 5 vienen del mismo `budget_id`. Con esto no se puede
  anclar coste ni plazo; como mucho, una suma de piezas de proyectos distintos.
- **Causa probable:** `JSONStructuralChunker` genera un chunk por componente (bien para precisión) y
  no hay ningún paso posterior que reagrupe por presupuesto, adjunte sus totales o limite cuántos
  chunks aporta un mismo presupuesto.
- **Propuesta de solución:** un **ensamblador de contexto** que agrupe los hits por `budget_id`,
  adjunte los totales del presupuesto padre (horas, número de componentes, año) y aplique diversidad
  (p. ej. máximo 2 chunks por presupuesto).

### Fallo 5 — Sin umbral de relevancia ni detección de huecos de cobertura
- **Problema observado:** ningún presupuesto del corpus cubre fidelización (puntos, club, loyalty),
  pero `/search` devuelve igualmente 5 resultados, y la estimación conversacional presupuesta
  "loyalty program" (3 semanas, 7.500 €) sin ningún dato histórico y con `confidence_pct=70`.
- **Causa probable:** `k=5` fijo, sin distancia máxima. El sistema siempre recupera algo y nunca
  distingue "hay referencia" de "no hay referencia".
- **Propuesta de solución:** un **umbral de distancia por feature**. Las features sin referencia por
  debajo del umbral se marcan como "sin histórico" y se pasan así al generador, que debe bajar la
  confianza o declararlas fuera del histórico de forma explícita.

### Otros
- **Contrato de entrada:** `POST /api/v1/estimate` limita `description` a 2.000 caracteres y
  devuelve 422 con esta transcripción (2.854). Solo `/sessions` admite transcripciones (80.000). El
  flujo RAG debe entrar por el camino que acepta transcripciones reales.
- **Coherencia interna de la estimación:** el resumen habla de 4 personas (diseño, 2 full-stack, QA),
  pero el coste equivale a una sola persona a 500 €/día. Esto no es de RAG, pero refuerza que las
  cifras no están calibradas.
- **Sin filtro por metadata:** en este trace no ha hecho falta (los cinco hits son `ecommerce`),
  pero `ChunkStore.search` no admite `WHERE`. El corpus tiene "Merchant dashboard" (pagos),
  "Care team dashboard" (salud) y "SCADA dashboard" (industria): una query con "panel" o "dashboard"
  de otro cliente puede traer chunks de sectores ajenos. No lo hemos medido aún.
- **Sin índice vectorial:** seq scan de ~3 ms con 60 chunks. Es latencia a escala, no calidad; ya
  medido en el material del directo de la Sesión 8.

---

## 4. Propuesta de evolución arquitectónica

Las mismas tres capas. Se añaden **cuatro cajas nuevas** (rojo) que tienden el puente entre las dos
islas. Todo lo verde se reutiliza tal cual.

```mermaid
flowchart TB
    subgraph FE["① Frontend"]
        ST["streamlit_app.py"]
    end
    subgraph BIZ["② Backend de negocio"]
        NB["(sin cambios: llamada directa)"]
    end

    subgraph AI["③ Servicio IA — estimador (FastAPI)"]
        direction TB
        EpSes["POST /sessions/{id}/estimate<br/>(transcripción ≤ 80 000)"]

        QU["🆕 Query Understanding<br/>transcripción → brief estructurado<br/>(features[], escala, sector) +<br/>spec canónica EN por feature<br/>(extiende sessions/metadata_extractor)"]
        MR["🆕 Retriever por feature<br/>1 búsqueda por feature · filtro sector<br/>· umbral de distancia<br/>(extiende SemanticRetriever)"]
        Emb["embedder.py<br/>(reutilizado)"]
        Store[("pgvector store<br/>(reutilizado)")]
        ASM["🆕 Context Assembler<br/>agrupa por budget_id + totales<br/>· diversidad · features sin histórico<br/>→ reference_projects (h → €, semanas)"]
        GEN["🆕 Generación fundamentada<br/>EstimationService + prompt con<br/>&lt;reference_projects&gt; rellenado<br/>· salida cita budget_ids usados"]
        LLM["llm_wrapper (Instructor)<br/>(reutilizado)"]
        OUT["EstimationResult<br/>+ referencias + features sin histórico"]
    end

    ST -->|"transcript"| EpSes --> QU
    QU -->|"brief + queries EN"| MR
    MR -->|"embed_one por feature"| Emb
    MR -->|"WHERE sector · k-NN coseno"| Store
    Store -->|"chunks + distance"| MR
    MR -->|"hits por feature (o 'sin referencia')"| ASM
    ASM -->|"presupuestos con totales"| GEN
    GEN --> LLM -->|"estimación validada"| OUT --> ST

    classDef done fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px,color:#1b5e20;
    classDef new fill:#ffebee,stroke:#c62828,stroke-width:2px,color:#b71c1c;
    class EpSes,Emb,Store,LLM,ST done;
    class QU,MR,ASM,GEN new;
```

**Responsabilidades y flujo.**
- **Query Understanding** convierte la transcripción en un brief (features, escala, sector) y en una
  consulta en inglés técnico por feature. Ataca los Fallos 2 y 3, y extiende el
  `metadata_extractor` que ya existe.
- **Retriever por feature** lanza una búsqueda por feature, filtra por sector y aplica un umbral de
  distancia, de modo que una feature sin referencia sale marcada como tal (Fallo 5).
- **Context Assembler** agrupa los hits por presupuesto, adjunta sus totales, limita cuántos chunks
  aporta cada presupuesto y los traduce al contrato `reference_projects` (horas → €/semanas)
  (Fallo 4).
- **Generación fundamentada** rellena el hueco `<reference_projects>` que el prompt ya tiene y exige
  citar los `budget_id` usados (Fallo 1).

**La pieza más crítica es Query Understanding.** El trace demuestra que, si hoy se conectara el
retriever al generador tal cual, la estimación de una tienda gourmet se anclaría en una plataforma
headless de 460 h con recomendaciones, mientras el MVP de 140 h que encaja queda fuera del top-5.
Cablear la generación sin arreglar la consulta solo haría más convincente una referencia equivocada.
