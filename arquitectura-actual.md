# Diagnóstico arquitectónico — Sesión 09 (pre-work)

Estado del servicio IA `estimador` al cierre de Sesión 08, comportamiento observado al pasarle una
transcripción cruda, fallos concretos y propuesta de evolución hasta cerrar el bucle
transcripción → estimación.

> **Cómo está escrito este documento.** Las observaciones van en español; los comandos, payloads y
> nombres de campo van en inglés. La salida de la sección 2 es real (stack local, corpus de
> `data/budgets_sample.json` ingestado: 17 presupuestos → 60 chunks).

> **Nota de fidelidad.** El enunciado usa nombres genéricos (`ingest/`, `embedding_pipeline/`,
> `storage/`). Este documento describe los módulos reales del repo: `app/ingestion/` (pipeline batch
> offline), `app/embedding_pipeline/` (chunker, embedder, ingest service, retriever, `store/`) y
> `app/persistence/`. A diferencia del caso genérico, `estimador` ya tiene un camino transcripción →
> estimación (Sesión 5, `POST /sessions/{id}/estimate`), pero **no usa el almacén vectorial**.

---

## 1. Diagrama de la arquitectura actual (cierre S08)

Tres capas. El servicio IA está bajado un nivel. El **borde amarillo** marca dónde acaba cada
camino: hay **dos islas** que no se conectan entre sí.

```mermaid
flowchart TB
    subgraph FE["① Frontend"]
        UI["streamlit_app.py"]
    end

    subgraph BIZ["② Backend de negocio"]
        NB["No existe en este repo<br/>(Streamlit llama directo a FastAPI)"]
    end

    subgraph AI["③ Servicio IA — estimador (FastAPI)"]
        direction TB

        subgraph EST["Isla A · estimación (S02–S05)"]
            EpSes["POST /sessions/{id}/estimate<br/>POST /api/v1/estimate"]
            Svc["services/estimation.py<br/>EstimationService<br/>(guardrails · caché · prompts)"]
            LLM["llm_wrapper.py<br/>Instructor → LLM"]
        end

        subgraph RAG["Isla B · RAG (S06–S08)"]
            OFF["ingestion/<br/>(batch offline)"]
            EpIngest["POST /embeddings/ingest"]
            EpSearch["POST /search"]
            Chunk["chunker.py<br/>1 chunk = 1 componente"]
            Embed["embedder.py<br/>text-embedding-3-small · 1536d"]
            Store[("store/ — pgvector<br/>documents + chunks<br/>cosine &lt;=&gt; · sin índice")]
            Retr["retriever.py<br/>SemanticRetriever (k-NN)"]
        end
    end

    UI --> EpSes --> Svc --> LLM
    LLM -->|"estimación sin presupuestos históricos"| EpSes

    EpIngest --> Chunk --> Embed --> Store
    EpSearch --> Retr
    Retr -->|"embed_one(query)"| Embed
    Retr -->|"k-NN cosine"| Store
    Retr -->|"top-k chunks + distance"| EpSearch

    classDef done fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px;
    classDef edge fill:#fff8e1,stroke:#f9a825,stroke-width:3px,stroke-dasharray:4 3;
    classDef none fill:#f5f5f5,stroke:#9e9e9e,stroke-dasharray:3 3;

    class OFF,Chunk,Embed,Store,Retr,EpIngest,Svc,LLM,UI done;
    class EpSes,EpSearch edge;
    class NB none;
```

**Lectura del diagrama.** La **isla A** recibe una transcripción y genera una estimación con el LLM,
pero solo con el texto, unos ejemplos fijos y las tarifas del prompt. La **isla B** trocea, embebe y
persiste presupuestos, y `/search` devuelve los *k* chunks más cercanos. Ninguna flecha une las dos:
`EstimationService` no llama al retriever, así que `/search` termina en chunks y la estimación
termina sin fundamento histórico.

---

## 2. Trace anotado de `02_ambiguous.txt`

Cliente: Casa Castaño, tienda gourmet física que quiere "vender por internet", "algo de puntos o un
club", "un panel" de pedidos y stock, "que la gente pague con tarjeta" y "un correo al comprar".
Divaga y solo un par de frases dan pistas concretas.

**Preparación (una vez).** Desde la raíz del repo, en PowerShell (el entorno donde se ejecutó):

```powershell
cd estimador
docker compose up -d
# Ingesta idempotente del corpus: 17 presupuestos → 60 chunks (409 = ya ingestado, no duplica)
docker compose run --rm estimator python scripts/query_examples.py
cd ..
```

### Paso 1 — Embeber la transcripción completa

No hay endpoint que devuelva el vector crudo (embeber ocurre *dentro* de `/search`), así que el
script cliente `examples/trace_s09.py` llama directamente a OpenAI con el mismo modelo que usa el
módulo de embeddings del servicio (`app/embedding_pipeline/embedder.py`). No añade comportamiento al
servicio.

```powershell
$env:OPENAI_API_KEY = "sk-..."
uv run examples/trace_s09.py examples/transcripts/02_ambiguous.txt
```

Salida (bloque `STEP 1`):

```text
STEP 1 — embedding of the full transcript
transcript      : examples\transcripts\02_ambiguous.txt
model           : text-embedding-3-small
dimensionality  : 1536
L2 norm         : 1.000350
first component : 0.006248
last component  : 0.019028
```

> **Comentario.** Un único vector de 1536 dimensiones resume toda la reunión: vender online,
> fidelización, panel de control, pago con tarjeta, correo de confirmación y el ruido (la tienda del
> 92, el primo en Francia). Representa "de qué se habló", no "qué hay que construir". La norma ≈ 1
> confirma que viene normalizado. Las componentes cambian en la 4.ª cifra decimal entre ejecuciones
> (una ejecución anterior dio 0.006233 / 0.019012): los embeddings de OpenAI no son deterministas bit
> a bit, aunque el ranking del paso 2 no cambia.

### Paso 2 — Búsqueda semántica (`POST /search`, k=5)

`/search` recibe la transcripción (así se implementó en S08: embebe dentro con el mismo modelo y
ordena por distancia coseno, menor = más parecido). El mismo script imprime el resumen del bloque
`STEP 2`; para la respuesta cruda, la llamada directa con `curl` + `jq`:

```powershell
# PowerShell 5.1: sin esto, el pipe hacia curl.exe estropea acentos y ñ
$OutputEncoding = [Text.UTF8Encoding]::new($false)
jq -n --rawfile q examples/transcripts/02_ambiguous.txt '{query: $q, k: 5}' |
  curl.exe -s -X POST http://localhost:8000/search -H "Content-Type: application/json" --data-binary "@-"
```

Respuesta cruda. Solo se abrevia `query`, que repite la transcripción entera; el servidor la devuelve
sin el salto de línea final porque `SearchRequest` usa `str_strip_whitespace=True`. `results` va tal
cual:

```json
{
  "query": "<transcripción completa de 02_ambiguous.txt>",
  "k": 5,
  "search_time_ms": 288,
  "results": [
    {
      "chunk_id": 49,
      "document_id": 38,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
      "distance": 0.6104985847335825,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::CATALOG-001",
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "component_id": "CATALOG-001",
        "client_sector": "ecommerce",
        "estimated_hours": 150,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 50,
      "document_id": 38,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Cart and checkout service\nDescription: Stateless cart service with promotion engine, tax calculation and a checkout orchestration that integrates the payment provider.\nTech stack: node, redis, postgresql\nComplexity: high\nEstimated hours: 140",
      "distance": 0.6159037042897327,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::CART-002",
        "budget_id": "BUD-2024-005",
        "complexity": "high",
        "component_id": "CART-002",
        "client_sector": "ecommerce",
        "estimated_hours": 140,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 51,
      "document_id": 38,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Personalized recommendations\nDescription: Collaborative-filtering recommendations served from a feature store and exposed as a low-latency API for product and cart pages.\nTech stack: node, redis\nComplexity: medium\nEstimated hours: 110",
      "distance": 0.6395902175084428,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::RECO-003",
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "component_id": "RECO-003",
        "client_sector": "ecommerce",
        "estimated_hours": 110,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 52,
      "document_id": 38,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Storefront PWA\nDescription: Progressive web app storefront consuming the headless APIs with server-side rendering for SEO.\nTech stack: next_js, react\nComplexity: low\nEstimated hours: 60",
      "distance": 0.6405595579269487,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::STORE-004",
        "budget_id": "BUD-2024-005",
        "complexity": "low",
        "component_id": "STORE-004",
        "client_sector": "ecommerce",
        "estimated_hours": 60,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 60,
      "document_id": 41,
      "chunk_type": "budget_component",
      "content": "[Project: Fashion returns management and resale portal]\n[Client sector: ecommerce | Year: 2023 | Main tech: dotnet]\n\nComponent: Returns portal\nDescription: Self-service returns portal with label generation, reason capture and automatic restock or resale routing.\nTech stack: dotnet, sqlserver\nComplexity: medium\nEstimated hours: 140",
      "distance": 0.6432885010957684,
      "metadata": {
        "year": 2023,
        "chunk_id": "BUD-2024-008::RET-001",
        "budget_id": "BUD-2024-008",
        "complexity": "medium",
        "component_id": "RET-001",
        "client_sector": "ecommerce",
        "estimated_hours": 140,
        "main_technology": "dotnet"
      }
    }
  ]
}
```

> **Comentario.** Los cinco chunks están en una banda estrecha de distancias (0.6105–0.6433) y todos
> son de `ecommerce`: el sector lo acierta, pero ningún resultado destaca con claridad. Como
> referencia, una query en inglés técnico de `query_examples.py` obtiene ~0.41 contra su presupuesto.

### Paso 3 — Lectura de los chunks devueltos

| # | chunk (componente) | budget_id / sector | distancia | ¿Relevante para el cliente? |
|---|--------------------|--------------------|-----------|------------------------------|
| 1 | `CATALOG-001` Product catalog API (150 h) | `BUD-2024-005` Headless e-commerce storefront / ecommerce | 0.6105 | Parcial — necesita catálogo, pero GraphQL + Elasticsearch + multidivisa es sobredimensionado. |
| 2 | `CART-002` Cart and checkout service (140 h) | `BUD-2024-005` / ecommerce | 0.6159 | **Sí, parcial** — es el pago con tarjeta que pide, pero con motor de promociones e impuestos. |
| 3 | `RECO-003` Personalized recommendations (110 h) | `BUD-2024-005` / ecommerce | 0.6396 | No — no ha pedido recomendaciones; entra por ser del mismo proyecto. |
| 4 | `STORE-004` Storefront PWA (60 h) | `BUD-2024-005` / ecommerce | 0.6406 | Parcial — tienda web sí; PWA con SSR para SEO es más de lo que necesita. |
| 5 | `RET-001` Returns portal (140 h) | `BUD-2024-008` Fashion returns and resale / ecommerce | 0.6433 | No — no ha mencionado devoluciones. |

> **Comentario honesto.** El sector acierta, pero el resultado no sirve para estimar:
> 1. **Un solo presupuesto acapara el top-5.** 4 de 5 chunks son de `BUD-2024-005`, una plataforma
>    headless de 460 h, mucho más grande que lo que necesita una tienda gourmet.
> 2. **El presupuesto que mejor encaja no aparece.** `BUD-2024-017` (MVP de e-commerce: productos,
>    carrito, checkout con tarjeta, email de pedido y admin; 140 h) queda en los puestos 7–10 con
>    `k=50`.
> 3. **Distancias altas y comprimidas.** Los cinco caen entre 0.610 y 0.643: ningún chunk destaca.
> 4. **Nadie cubre la fidelización.** Ningún presupuesto del corpus tiene puntos o club.
>
> Además, con la misma transcripción `POST /api/v1/estimate` responde **422** (2.854 caracteres >
> 2.000), y `POST /sessions/{id}/estimate` devuelve 16 semanas / 40.000 € **sin citar ningún
> presupuesto**: cada fase es semanas × 2.500 €, la tarifa fija del prompt.

---

## 3. Diagnóstico: cinco fallos identificados

Todos anclados al trace de la sección 2.

### Fallo 1 — La estimación no usa el almacén vectorial
- **Problema observado:** `/sessions/{id}/estimate` devuelve 16 semanas / 40.000 € sin mencionar
  ningún presupuesto; sus cifras son semanas × 2.500 € (tarifa del prompt).
- **Causa probable:** `EstimationService` no recibe ni llama al `SemanticRetriever`. El prompt tiene
  un hueco `<reference_projects>`, pero solo se rellena si el cliente lo envía a mano.
- **Propuesta de solución:** cablear retrieval + augmentation dentro del conductor y exigir que la
  estimación cite los presupuestos usados.

### Fallo 2 — La transcripción se usa como query y recupera el presupuesto equivocado
- **Problema observado:** `BUD-2024-005` (460 h) acapara el top-5 y `BUD-2024-017` (MVP de 140 h,
  el que encaja) queda en los puestos 7–10.
- **Causa probable:** no hay ninguna etapa entre la transcripción y `embed_one`: se embebe el texto
  crudo, media de cinco intenciones más ruido.
- **Propuesta de solución:** una etapa de **comprensión de query** que destile la transcripción en
  un brief estructurado (features, escala, sector) antes de recuperar.

### Fallo 3 — Desajuste de idioma y registro entre query y corpus
- **Problema observado:** la mejor distancia es 0.61, frente a ~0.41 de las queries en inglés técnico
  de `query_examples.py`; los cinco resultados quedan en una banda de 0.033.
- **Causa probable:** la query es español coloquial y el corpus es inglés técnico; no hay ninguna
  normalización del lado de la query.
- **Propuesta de solución:** reformular la query a una spec canónica en inglés técnico antes de
  embeber (encaja con la etapa del Fallo 2).

### Fallo 4 — Componentes sueltos, sin totales del presupuesto
- **Problema observado:** cada hit es un componente ("Cart and checkout service · 140 h") sin el
  total de su presupuesto, y 4 de 5 vienen del mismo `budget_id`.
- **Causa probable:** el chunker genera un chunk por componente y no hay ningún paso que reagrupe
  por presupuesto ni limite cuántos chunks aporta cada uno.
- **Propuesta de solución:** un **ensamblador de contexto** que agrupe por `budget_id`, adjunte los
  totales del presupuesto padre y aplique diversidad.

### Fallo 5 — Sin umbral de relevancia
- **Problema observado:** no hay presupuestos de fidelización, pero `/search` devuelve igualmente 5
  resultados, y la estimación incluye la fase "Implementation — user accounts & loyalty program"
  (3 semanas / 7.500 €) sin ningún dato histórico detrás.
- **Causa probable:** `k=5` fijo, sin distancia máxima: siempre se recupera algo.
- **Propuesta de solución:** un umbral de distancia que marque las features "sin histórico" para que
  la generación lo tenga en cuenta.

### Otros (menor prioridad)
- **`/api/v1/estimate` limita la entrada a 2.000 caracteres** (`EstimationRequest.description`,
  `app/schemas/estimation.py:50`): `02_ambiguous.txt` (2.854) ya da 422, y una transcripción real no cabe.
- **Sin filtro por metadata:** `ChunkStore.search` no admite `WHERE`; aquí no ha hecho falta (todo
  `ecommerce`), pero con otro cliente puede mezclar sectores.
- **Sin índice vectorial (HNSW):** scan secuencial; es latencia a escala, no calidad, e irrelevante
  con 60 chunks.

---

## 4. Propuesta de evolución arquitectónica

Mismas tres capas y mismas cajas que en la sección 1. Lo **verde** ya existe y se reutiliza tal
cual. Lo **rojo con 🆕** es nuevo. Las **flechas gruesas** son las conexiones nuevas que unen las dos
islas.

```mermaid
flowchart TB
    subgraph FE["① Frontend"]
        UI["streamlit_app.py"]
    end

    subgraph BIZ["② Backend de negocio"]
        NB["No existe en este repo<br/>(sin cambios)"]
    end

    subgraph AI["③ Servicio IA — estimador (FastAPI)"]
        direction TB

        EpSes["POST /sessions/{id}/estimate<br/>(transcripción cruda)"]

        subgraph NEW["🆕 Pipeline transcripción → estimación"]
            QU["🆕 Query Understanding<br/>transcripción → brief estructurado<br/>(features, escala, sector)<br/>+ 1 query canónica EN por feature"]
            Asm["🆕 Context Assembler<br/>agrupa por budget_id · totales h/€<br/>diversidad · marca 'sin histórico'"]
        end

        subgraph EST["Isla A · estimación"]
            Svc["services/estimation.py<br/>EstimationService<br/>(ahora recibe reference_projects)"]
            LLM["llm_wrapper.py<br/>Instructor → LLM"]
        end

        subgraph RAG["Isla B · RAG"]
            OFF["ingestion/ (batch offline)"]
            EpIngest["POST /embeddings/ingest"]
            EpSearch["POST /search"]
            Chunk["chunker.py"]
            Embed["embedder.py"]
            Store[("store/ — pgvector")]
            Retr["retriever.py<br/>SemanticRetriever<br/>🆕 + filtro sector + umbral"]
        end
    end

    UI --> EpSes
    EpSes ==>|"transcripción"| QU
    QU ==>|"queries por feature + sector"| Retr
    Retr -->|"embed_one(query)"| Embed
    Retr -->|"WHERE sector · k-NN cosine"| Store
    Retr ==>|"chunks + distance (≤ umbral)"| Asm
    Asm ==>|"reference_projects + features sin histórico"| Svc
    QU ==>|"brief"| Svc
    Svc --> LLM
    LLM -->|"EstimationResult que cita budget_id"| EpSes --> UI

    EpIngest --> Chunk --> Embed --> Store
    EpSearch --> Retr

    classDef done fill:#e8f5e9,stroke:#2e7d32,stroke-width:1px;
    classDef new fill:#ffebee,stroke:#c62828,stroke-width:2px;
    classDef none fill:#f5f5f5,stroke:#9e9e9e,stroke-dasharray:3 3;

    class UI,EpSes,Svc,LLM,OFF,EpIngest,EpSearch,Chunk,Embed,Store done;
    class QU,Asm,Retr new;
    class NB none;
```

**Responsabilidades y flujo.** *Query Understanding* convierte la transcripción en un **brief**
(features, escala, sector) y en una query canónica en inglés técnico por feature (Fallos 2 y 3). El
*SemanticRetriever* ampliado recibe esas queries, filtra por sector y devuelve solo los **chunks con
distancia** bajo el umbral (Fallo 5). El *Context Assembler* agrupa esos chunks por `budget_id`,
añade los totales de horas y coste, y entrega `reference_projects` más la lista de features **sin
histórico** (Fallo 4). `EstimationService` ya existe: solo pasa a recibir el brief y ese contexto, y
devuelve un `EstimationResult` que cita sus presupuestos (Fallo 1). **La pieza más crítica es *Query
Understanding*:** si hoy se conectara el retriever con la estimación, el trace la anclaría en la
plataforma de 460 h, y el MVP de 140 h que encaja quedaría fuera del top-5. Sin una buena query,
mejorar la generación solo hace más convincente una referencia equivocada.
