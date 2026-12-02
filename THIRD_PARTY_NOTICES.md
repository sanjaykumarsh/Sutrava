# Third-party software and models

Sutrava's own code is under the Apache License 2.0 (see [LICENSE](LICENSE)). It builds on the projects below, each under
its own licence. This list is for information; the licence that ships with each project is the one that applies.

## Bundled into the console image

These files are copied into the admin image and served by the console.

| Project | Version | Licence |
|---|---|---|
| three.js | 0.187.0 | MIT |
| PDF.js (`pdfjs-dist`) | 6.5.438 | Apache-2.0 |
| Swagger UI (`swagger-ui-dist`) | 5.35.0 | Apache-2.0 |
| marked | 18.2.1 | MIT |
| DOMPurify | 3.4.18 | MPL-2.0 or Apache-2.0 |
| htmx | 4.0.1 | 0BSD |
| Lucide icons (`lucide-static`) | 1.73.0 | ISC |
| Inter font (`@fontsource-variable/inter`) | 5.3.0 | SIL Open Font License 1.1 |
| Tailwind CSS, daisyUI (build only) | 4.3.5, 5.8.1 | MIT |

Python packages are listed with exact versions in `admin/requirements.txt` and `guard/requirements.txt`.

## Models downloaded on first start

These models aren't stored in this repository. They're downloaded from their publishers when the stack first starts.

| Model | Used for | Licence |
|---|---|---|
| `bge-m3` (BAAI, via Ollama) | Embeddings | MIT |
| `granite4.2:3b` (IBM, via Ollama) | Local answers (first choice) | Apache-2.0 |
| `qwen3.5:4b` (Qwen, via Ollama) | Local answers (backup) | Apache-2.0 |
| `onnx-community/bge-reranker-v2-m3-ONNX` (from BAAI `bge-reranker-v2-m3`) | Reranking | Apache-2.0 |
| `protectai/deberta-v3-base-prompt-injection-v2` | Prompt-injection scoring | Apache-2.0 |
| `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (from MoritzLaurer) | Answer checking | MIT |
| spaCy `en_core_web_sm` 3.8.0 | Name detection for redaction | MIT |

## Services run by Docker Compose

These container images are pulled from their publishers; Sutrava doesn't redistribute them.

| Image | Licence |
|---|---|
| `pgvector/pgvector` (PostgreSQL + pgvector) | PostgreSQL License |
| `redis` 8 | Your choice of AGPL-3.0, RSALv2 or SSPLv1 |
| `cgr.dev/chainguard/minio` (MinIO) | AGPL-3.0 |
| `ollama/ollama` | MIT |
| `docling-serve` (Docling) | MIT |
| `apache/apisix` | Apache-2.0 |

Cloud models (Gemini, and models reached through OpenRouter) are used through their providers' APIs, under each
provider's terms.
