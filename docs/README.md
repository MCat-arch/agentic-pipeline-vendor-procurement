# Procurement Recommender — Agent Documentation Hub

Dokumentasi ini adalah spesifikasi teknis resmi yang dipecah dari [plan.md](../plan.md) untuk digunakan oleh coding agent dan tim pengembang (AI Engineer, Data Scientist, Fullstack Developer).

## Peta Dokumen

| Dokumen | Fokus | Kapan Harus Dibaca |
| :--- | :--- | :--- |
| [00-architecture-and-boundaries.md](./00-architecture-and-boundaries.md) | Prinsip arsitektur, pembagian peran Python vs LangGraph vs Gemini, security guardrails, dan struktur folder | **Wajib dibaca pertama** sebelum membuat modul apa pun |
| [01-data-contracts-and-mongodb.md](./01-data-contracts-and-mongodb.md) | Pydantic v2 schemas, status enums, koleksi MongoDB, indeks `2dsphere`, dan aturan *freshness* | Fase 1 & Fase 2 (Fondasi, API schemas, Repositories) |
| [02-ml-models-spec.md](./02-ml-models-spec.md) | Kontrak Model 1 (Curation `.joblib`), Model 2 (Ranking), normalisasi fitur, dan *ranking freeze invariant* | Fase 3, 4, & 5 (ML Service, Curation, Ranking) |
| [03-langgraph-workflow.md](./03-langgraph-workflow.md) | `ProcurementState`, daftar node, *conditional edges* (termasuk loop fallback pasca-kurasi), dan diagram alur | Fase 4, 5, & 7 (LangGraph orchestration) |
| [04-enrichment-tools-and-prompts.md](./04-enrichment-tools-and-prompts.md) | *Staged parallel enrichment*, tools gratis (`ddgs`, `httpx`, `trafilatura`, Nominatim), *shipping adapter*, `quota_manager`, dan prompt Gemini | Fase 6 & 7 (Enrichment, Tools, Agents, Shipping) |
| [05-api-testing-and-deployment.md](./05-api-testing-and-deployment.md) | Endpoint FastAPI, mode sync vs async (`202`), matriks testing wajib, HF Spaces deployment, dan roadmap 8 fase | Fase 1 & Fase 8 (API, Testing, Deployment) |
| [06-deployment-and-integration-checklist.md](./06-deployment-and-integration-checklist.md) | Checklist operasional deploy Space, provisioning Atlas, Secrets, acceptance test live, dan integrasi main backend | Sebelum deploy Space dan saat serah terima ke tim main backend |

## Aturan Kerja untuk Coding Agent

1. **Jangan melanggar batasan peran:** LLM (Gemini) **tidak boleh** menghitung skor ranking, mengubah urutan vendor terpilih, atau memanggil shipping API secara bebas.
2. **Jangan mengarang data atau kontrak:** Gunakan tepat nama field dan enum pada [01-data-contracts-and-mongodb.md](./01-data-contracts-and-mongodb.md). Jika ada field opsional tidak tersedia, kembalikan `null` atau status eksplisit (`not_found`, `skipped`, `unavailable`), bukan nilai asumsi.
3. **Kerjakan bertahap:** Fondasi schema, database, dan pipeline deterministik (retrieval + Model 1 + Model 2) harus stabil sebelum mengintegrasikan enrichment dan Gemini synthesis.
4. **Cek `[TBD]`:** Beberapa konfigurasi provider eksternal (seperti vendor API pengiriman final) sengaja memakai pola adapter agar dapat dikembangkan tanpa memblokir pipeline utama.
