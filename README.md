# VakSetu Final Year Project

This repository contains the documentation, source code, reports, presentations, datasets, and research references produced for the **VakSetu** Indian Sign Language (ISL) assistive learning platform.

## Repository Structure

```text
.
|-- sem7/                    Semester 7 work
|   |-- CODE/                Prototypes and experimental implementations
|   |-- sem7_review1/
|   |-- sem7_review2/
|   |-- sem7_review3/
|   `-- sem7_viva/
|-- sem8/                    Semester 8 work
|   |-- CODE/                Integrated VakSetu implementation and setup guide
|   |-- sem8_review4/
|   |-- sem8_review5/
|   |-- sem8_review6/
|   `-- sem8_viva/
`-- RESEARCH_PAPERS_REFFERED/
                             Research papers referenced during development
```

## About VakSetu

VakSetu is a real-time ISL learning and translation platform. The integrated system combines a Next.js frontend, a FastAPI sign-to-text service, a CTC-based continuous sign-language recognition service, and a PostgreSQL/Supabase data layer.

Key areas include:

- Real-time hand and pose landmark capture
- Sign-to-text and continuous sign-language recognition
- ISL dictionary and fingerspelling resources
- Text-to-gloss and text-to-sign output
- Speech transcription and language translation
- Gamified quizzes, communities, and leaderboards

## Integrated Source Code

The main Semester 8 implementation is in:

```text
sem8/CODE/vaksetu_source_code/vaksetu_source_code/
```

It contains:

| Component | Location | Purpose |
| --- | --- | --- |
| Frontend | `frontend/` | Next.js application and user interface |
| Sign-to-text API | `backend/sign_to_text_module/` | WebSocket and REST sign recognition service |
| CTC API | `backend/ctc_api/` | Continuous sign-language recognition with CTC |

## Setup

Start with the repository setup guide:

- [`sem8/CODE/SETUP_GUIDE.md`](sem8/CODE/SETUP_GUIDE.md)

The guide documents system architecture, environment variables, ports, database setup, and startup commands. Component-specific instructions are also available:

- [`sem8/CODE/vaksetu_source_code/vaksetu_source_code/frontend/README.md`](sem8/CODE/vaksetu_source_code/vaksetu_source_code/frontend/README.md)
- [`sem8/CODE/vaksetu_source_code/vaksetu_source_code/backend/sign_to_text_module/README.md`](sem8/CODE/vaksetu_source_code/vaksetu_source_code/backend/sign_to_text_module/README.md)
- [`sem8/CODE/vaksetu_source_code/vaksetu_source_code/backend/ctc_api/README.md`](sem8/CODE/vaksetu_source_code/vaksetu_source_code/backend/ctc_api/README.md)

## Reports and Presentations

Semester 7 reports and presentations are under [`sem7/`](sem7/). Semester 8 review reports and the final viva materials are under [`sem8/`](sem8/), including:

- Review 4 through Review 6 reports and presentations
- Final year project report
- Final presentation
- Individual work summaries
