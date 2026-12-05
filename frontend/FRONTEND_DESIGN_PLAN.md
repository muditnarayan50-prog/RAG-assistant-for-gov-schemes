# Government Schemes Assistant — React Frontend Design Plan

**Date:** 5 December 2026  
**Status:** Design and implementation plan; no frontend code has been created  
**Requested project location:** `frontend/` (create after switching out of Plan mode)  
**Temporary plan location:** `C:\Users\mudit\.opencode\plan\2026-12-05-government-schemes-react-frontend-design.md`  
**Implementation branch:** Create `feature/react-frontend` before implementation  
**Deployment target:** Local-only desktop and mobile browser use

---

## 1. Purpose

Create a polished, accessible React interface for the Government Schemes RAG Assistant without changing the validated retrieval, discovery, citation, abstention, or LLM behavior.

The interface must improve the project's presentation for academic evaluation while remaining a genuine working product. Its quality should come from clear information hierarchy, useful source inspection, thoughtful interaction states, bilingual readability, and a deliberate visual identity—not decorative effects.

### 1.1 User and task

**Primary user:** A citizen looking for scheme information or scheme options, using a local browser.

**Two principal jobs:**

1. Ask a specific question about one or more named schemes and understand the cited answer.
2. Ask a broad beneficiary/topic question and browse up to ten distinct schemes.

**Secondary user:** An evaluator inspecting the application for technical quality, privacy, evidence traceability, and responsible failure behavior.

### 1.2 Success criteria

- The application remains entirely local unless the user explicitly selects Groq.
- The existing Python answer pipeline remains the source of truth.
- Streamlit remains functional until React reaches feature parity.
- Named, comparison, broad discovery, ambiguous, and abstention behavior are unchanged.
- All existing Python tests pass without changing their expectations for the UI work.
- The UI is usable at 360 px mobile width and comfortable at 1440 px desktop width.
- English and Devanagari text remain readable, including long scheme names.
- All primary actions work with keyboard alone.
- Visual checks cover direct answers, discovery, sources, settings, loading, errors, and abstention.

---

## 2. Goals and Non-Goals

### 2.1 Goals

- A modern, distinctive, professional product interface.
- Clear distinction between direct answers and scheme discovery.
- Citations as navigable evidence, not merely appended numbers.
- A clean source-reading experience alongside the answer.
- Responsive layouts for desktop, tablet, and mobile.
- Proper loading, empty, error, abstention, and cloud-warning states.
- Accessible controls, focus, contrast, motion, and screen-reader announcements.
- One-command local startup for the final version.
- Frontend component tests and end-to-end browser tests.
- No unnecessary redesign of the RAG backend.

### 2.2 Non-goals

- User accounts, authentication, cloud synchronization, or public deployment.
- Analytics, external trackers, advertisements, or remote personalization.
- A marketing landing page or decorative dashboard.
- Rewriting retrieval, reranking, discovery, or citation algorithms.
- Introducing a database for question history.
- Requiring the optional Uizze MCP service or a paid design service.
- Replacing Streamlit before React is verified.
- Streaming unvalidated generated text as if it were the final answer.
- Adding native desktop packaging, Electron, Tauri, or Next.js.

---

## 3. Chosen Architecture

### 3.1 Stack

| Concern | Choice | Reason |
|---|---|---|
| Frontend | React + TypeScript + Vite | Lightweight SPA, full UI control, suitable for localhost |
| UI styling | Tailwind CSS with semantic CSS variables | Fast, consistent implementation of the design system |
| Accessible components | shadcn/ui patterns with Radix primitives | Accessible dialogs, selects, tabs, tooltips, and focus behavior |
| Icons | Lucide React | Consistent, familiar interface icons |
| API | FastAPI + Uvicorn | Thin Python adapter around existing backend |
| Request handling | TanStack Query + AbortController | Request state, cancellation, retry control, typed errors |
| Schema validation | Pydantic v2 on the API boundary | Explicit serialized contracts for the UI |
| Unit/component tests | Vitest + React Testing Library + user-event | Behavior-focused frontend tests |
| Accessibility tests | axe-core integration and manual keyboard checks | Automated and human accessibility evidence |
| End-to-end tests | Playwright | Real backend and browser flows |
| Formatting/linting | ESLint + Prettier | Consistent TypeScript/CSS conventions |

### 3.2 Process model

Development:

```text
React/Vite development server :5173
              |
              | /api/*
              v
FastAPI backend :8000
              |
              +-- Existing AnswerGenerator
              +-- Existing resolver, retrieval, discovery, and validation
              +-- Local FAISS/index artifacts
              +-- Ollama or explicitly selected Groq
```

Production/local demo:

```text
One local address :8000
              |
              +-- FastAPI serves frontend/dist
              +-- /api/* serves typed answer endpoints
              +-- Existing local RAG pipeline
```

The Vite development server proxies `/api` to FastAPI. The built frontend is static and can be served by FastAPI, eliminating the need for two manually started services during a demonstration.

### 3.3 Preserve existing progress

- Do not move or rewrite `answer.py`, `retrieve.py`, `discover.py`, `resolve.py`, `llm.py`, or evaluation logic as part of the visual migration.
- Add a thin `api.py` adapter at the project root.
- Cache one `AnswerGenerator` per provider at API startup, matching Streamlit's current reuse pattern.
- Do not mutate global `config.yaml` for a request. Pass provider selection to the cached generator for that provider.
- Serialize the existing `AnswerResult`; do not reimplement citation or discovery rules in TypeScript.
- Keep `app.py` and its Streamlit workflow available as a fallback.
- Add new tests; do not change existing retrieval tests to accommodate the frontend.

---

## 4. Visual Direction

### 4.1 Concept: evidence-led civic workspace

The visual direction is a **quiet civic workspace organized around evidence**. It should feel approachable and trustworthy, but not bureaucratic, patriotic-themed, or like a generic AI chatbot.

The interface is task-first, not a landing page. Its memorable quality is the relationship between an answer and its evidence: citations visibly lead to source passages, and broad results read as useful scheme options rather than a wall of generated text.

This plan chooses the restrained, familiar product-UI direction rather than a high-concept visual redesign. That is appropriate for an Operate-mode surface and reduces migration risk.

### 4.2 What the design deliberately avoids

- No government-portal imitation or dense navigation header.
- No tricolor decoration as a substitute for visual identity.
- No generic purple/blue AI gradients or glowing robot imagery.
- No large decorative hero before the question form.
- No fake statistics, accuracy claims, testimonial cards, or dashboard charts.
- No excessive glassmorphism, shadows, or floating rounded cards.
- No flashing animations during a long local model call.
- No technical metric presented as a simple guarantee of truth.

### 4.3 Color strategy: restrained civic blue-green

Use a cool, lightly tinted workspace with a deep indigo navigation shell, a warm off-white reading surface, and teal reserved for evidence/source relationships. State colors remain distinct from brand colors.

| Token | Proposed value | Use |
|---|---|---|
| `--shell` | `#182B49` | Deep indigo top navigation and active navigation context |
| `--canvas` | `#F4F7F9` | Main application background |
| `--surface` | `#FFFFFF` | Answer, forms, source panel, and dialogs |
| `--ink` | `#17263A` | Primary text |
| `--muted` | `#53657A` | Secondary text; verify contrast on each surface |
| `--line` | `#D7E0E7` | Borders, separators, input outlines |
| `--primary` | `#2855A6` | Primary action, focus, and active selection |
| `--evidence` | `#087A72` | Citation markers and source relationships |
| `--evidence-soft` | `#E7F4F2` | Active citation/source highlight |
| `--primary-soft` | `#EAF0FA` | Selected controls and informational backgrounds |
| `--warning` | `#A55306` | Cloud warning and degraded-state communication |
| `--danger` | `#B42332` | Errors; never as the only error indicator |

These values are starting tokens, not an accessibility claim. All text/background and control-state combinations must be measured for WCAG AA contrast.

### 4.4 Typography

**UI and reading font:** `Source Sans 3`, with system fallbacks.

- Reliable Devanagari support and readable UI forms.
- 400 body, 600 emphasis, 700 key headings.
- Base text 16 px with 1.55–1.65 line height.
- Headings use a restrained 1.2 modular scale; no oversized marketing typography.
- Answer paragraphs are constrained to approximately 65–75 characters per line.
- Long scheme names wrap naturally; no truncation that prevents identification.

**Source identifiers:** system monospace, used only for citation keys, slugs, or diagnostic IDs—not for general UI labels.

**Numbers and confidence:** Use tabular figures only where alignment is useful. Do not present dense similarity scores as “accuracy.”

Font delivery should be local/self-hosted for the final build. Remote font loading is not required.

### 4.5 Shape, spacing, and elevation

- 4 px base spacing scale; common gaps 8, 12, 16, 24, 32, and 48 px.
- 12 px radius for panels, 8 px for inputs and buttons, 6 px for small tags.
- 1 px borders define grouping; shadows are reserved for overlays and elevated source dialogs.
- Do not put every small section inside another rounded card.
- Maximum main reading width: approximately 1440 px including source rail.
- Desktop content gutter: 32–40 px; mobile: 16 px.

### 4.6 Signature interaction: evidence linking

The one distinctive interaction is **synchronized evidence navigation**:

1. User selects a citation in a direct answer.
2. The corresponding source becomes active in the source rail.
3. On mobile, a bottom sheet opens to the selected source.
4. Selecting a source highlights its citation references in the answer.
5. Selecting a discovery-card citation opens the relevant source directly.

This interaction makes evidence exploration visible and useful without decorative motion.

### 4.7 Motion

- 160–220 ms transitions for tabs, source selection, and overlay entry/exit.
- Source highlight is a gentle background transition, not a pulse loop.
- No orchestrated page-load animation.
- No animated gradient, bouncing logo, or perpetual shimmer.
- Skeleton placeholders may use a subtle static/very slow treatment and must not delay reading.
- Respect `prefers-reduced-motion`; reduce nonessential transitions to near-instant.

---

## 5. Information Architecture

### 5.1 Top navigation

Left:

- Product name: **Scheme Assistant**
- Short supporting text: **Answers grounded in official scheme information**

Right:

- **Ask** — active workspace.
- **How it works** — a short dialog explaining retrieval, citations, and limitations.
- **Local & private** status indicator or **Cloud mode** warning indicator.
- Settings button.

No account controls, marketing links, or external navigation are needed.

### 5.2 Initial workspace

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Scheme Assistant                       How it works   Local   Settings │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  What would you like to know?                                           │
│  Ask about a scheme, or explore options for a beneficiary group.        │
│                                                                         │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ Your question                                                     │  │
│  │ What schemes help senior citizens?                                │  │
│  │                                                                  │  │
│  │ English ▾     Brief / Detailed                     Find answer →  │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                                                         │
│  Try an example                                                        │
│  [Benefits of PM-KISAN] [Schemes for senior citizens] [Hindi example]   │
│                                                                         │
│  Answers come from your local scheme index. Check eligibility and dates  │
│  against the linked official source before applying.                    │
└─────────────────────────────────────────────────────────────────────────┘
```

The form is the focal point. No decorative illustration is required.

### 5.3 Desktop answered workspace

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Scheme Assistant                       How it works   Local   Settings │
├─────────────────────────────────────────────────────────────────────────┤
│ Question summary                                        New question    │
│                                                                         │
│ ┌────────────────────────────── Answer ───────────────┐ ┌─ Sources ──┐ │
│ │ Answer or discovery result                           │ │ [1] PM...  │ │
│ │                                                      │ │ [2] ...    │ │
│ │ Grounded response with linked [1] citations.         │ │            │ │
│ │                                                      │ │            │ │
│ ├──────────────────────────────────────────────────────┤ │            │ │
│ │ Evidence available · Local provider   Answer details │ │            │ │
│ └──────────────────────────────────────────────────────┘ └────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

Suggested grid at 1280 px and above: `minmax(0, 1fr) 340px`, 24 px gap. The answer stays primary; the source rail scrolls independently only if doing so does not introduce nested-scroll accessibility problems. Otherwise, normal document scrolling with a sticky source header is sufficient.

### 5.4 Direct-answer view

Content order:

1. Small status label: **Answer** or **Comparison**.
2. Generated answer in readable prose.
3. Inline citation buttons using `[1]`, `[2]`, etc.
4. Source count and provider status.
5. Collapsed **Answer details** disclosure with technical metadata.

Do not expose “Best Score,” “Chunks Retrieved,” and provider as large dashboard metrics. They are secondary diagnostic information.

### 5.5 Discovery view

Content order:

1. Heading: **Scheme options**
2. Explanation: “These schemes were retrieved from your local index. Review the linked details to confirm relevance and eligibility.”
3. Optional local-only filters: **All locations**, **Central**, **State**, and text search within results.
4. Up to ten scheme cards in a single-column reading list, or a two-column grid only when content remains readable.
5. Explicit count: **10 schemes found**, never “all schemes.”

Card anatomy:

```text
┌─────────────────────────────────────────────────────────────────────┐
│ Scheme name                                              Central   │
│ Relevant section: Benefits                                          │
│ Official scheme information                                  [1] ↗ │
└─────────────────────────────────────────────────────────────────────┘
```

- Card title is the dominant text.
- State/level appears as a plain label or quiet badge.
- Citation is clearly associated with that scheme only.
- Cards do not invent benefit summaries, eligibility matches, or application status.
- Filters operate on the already returned schemes and never imply a new backend search.
- Empty filter results say how to reset filters.

### 5.6 Abstention view

Use a bordered informational panel, not a red failure screen.

Title: **We could not find enough supporting information**

Body: “Try naming a scheme or asking about its benefits, eligibility, documents, or application process. You can also check the official myScheme website.”

Actions:

- **Edit question**
- **Browse myScheme** (clearly external)
- Optional **Answer details** for the abstention reason

Preserve the exact backend abstention text in a small quoted/localized response area when appropriate; do not silently replace “नहीं मिला” with an English-only result for Hindi mode.

### 5.7 Settings

Use a dialog on desktop and a sheet on mobile.

Controls:

- Language: English / Hindi.
- Answer detail: Brief / Detailed.
- Provider: Local Ollama / Groq only when configured.
- Source links: official-source explanation.
- Privacy note.

Settings are explicit before submission. A provider change must not alter an already displayed answer's provider metadata.

Cloud selection displays:

> Cloud mode sends your question and retrieved passages to Groq. Do not enter sensitive or personal information.

Cloud mode requires explicit user selection and is never the default.

### 5.8 How-it-works panel

Explain in plain language:

1. The assistant searches the local scheme index.
2. It answers from the strongest retrieved passages.
3. Citations link to the passages used.
4. It may say “not found” when support is weak.
5. The information is not an official eligibility decision.

Include a small architecture summary for evaluators, without adding a separate heavy dashboard.

---

## 6. Interaction and State Design

### 6.1 Submission states

| State | UI behavior |
|---|---|
| Idle | Question form and examples visible |
| Invalid input | Inline message; focus remains in question field |
| Submitting | Submit button disabled; **Stop** available |
| Resolving/retrieving | Progress text and restrained answer skeleton |
| Generating | Clearly indicate local generation may take time |
| Validating | Final citation checks before presenting answer |
| Success | Answer/discovery and citations displayed |
| Abstained | Informational abstention panel with next actions |
| API failure | Actionable error with Retry and original question preserved |
| Model missing | Explain the configured Ollama model/service requirement |
| Offline/misconfigured index | Explain missing/stale artifact without exposing a traceback |
| Cancelled | Restore editable question; no success state shown |

Progress labels are informative phases, not fabricated percentage completion. If the backend does not expose real progress events, label the state generically as “Searching and preparing your answer…” rather than pretending to know the current internal phase.

### 6.2 Form behavior

- `textarea` supports multiline questions and grows within a sensible limit.
- Ctrl/Cmd+Enter submits; plain Enter creates a newline. The primary button always works.
- Preserve question after errors and abstention.
- **New question** resets the workspace after confirmation only if content would be lost.
- Example chips populate the question; they do not unexpectedly submit it.
- Input is trimmed and limited to a documented length shared by API and UI.

### 6.3 Request lifecycle

- One active answer request at a time.
- New submission cancels the previous fetch or requires explicit confirmation to stop it.
- Ignore stale responses using request IDs or abort signals.
- No client-side retry loop against the local LLM.
- Backend errors use typed error codes and safe, user-readable messages.
- Technical error details may be logged locally, never secrets or `.env` contents.

### 6.4 Citation behavior

- Citations are real buttons/links with accessible names such as “View source 1, PM-KISAN Benefits.”
- A source link to the official URL opens in a new tab with `rel="noreferrer"` and an external-link indicator.
- The citation button opens/highlights the local source first; the official link is a separate explicit action.
- Keyboard focus moves appropriately when opening/closing the mobile source sheet.
- Long source text is scrollable within its region and includes scheme, section, URL, retrieval date, and dense score under details.

### 6.5 Session persistence

Version 1 stores only:

- Selected language and detail mode.
- Whether the privacy explanation has been dismissed (never whether cloud was approved).
- Optional most recent question/result in memory only.

Do not persist questions to localStorage by default. Provider resets to local on reload. No history feature is required for this migration.

---

## 7. Responsive Design

### 7.1 Breakpoints

Use content-driven breakpoints, approximately:

- **360–767 px:** single column, compact header, source bottom sheet.
- **768–1199 px:** single-column answer with sources below or toggleable side panel.
- **1200 px and above:** answer plus 320–360 px source rail.

### 7.2 Mobile behavior

- Minimum 44×44 px touch targets for primary controls.
- Form actions stack or wrap without crowding.
- Header keeps product identity, privacy status, and settings accessible.
- Source button remains easy to reach after the answer; do not use a permanently obscuring bottom bar.
- Dialogs become bottom sheets with safe-area padding.
- Discovery cards remain single-column.
- Long Hindi scheme names and URLs wrap without horizontal page overflow.
- No horizontal scrolling for ordinary content; code/diagnostic IDs may scroll locally if unavoidable.

---

## 8. Accessibility Requirements

Target WCAG 2.2 AA for the new interface.

- Semantic `header`, `main`, `form`, `section`, `aside`, and headings.
- One meaningful `h1` per workspace state.
- Every form control has a persistent visible label.
- Visible focus indicators with sufficient contrast.
- Logical DOM/tab order independent of source-rail visual placement.
- Radix focus trapping and focus restoration for dialogs/sheets.
- `aria-live="polite"` for progress and successful answer arrival; avoid announcing entire long answers repeatedly.
- Errors associated with their fields using `aria-describedby`.
- Color never the only indicator for error, selection, or privacy state.
- All icon-only buttons have accessible names and tooltips.
- Source citation buttons have descriptive labels, not bare `[1]` to screen readers.
- Text remains usable at 200% zoom.
- Reduced-motion preference respected.
- Manual checks with keyboard and at least one screen reader if available.
- Hindi content uses appropriate `lang="hi"` annotations where the selected language differs from the page default.

---

## 9. Frontend Structure

After implementation begins, create:

```text
frontend/
  FRONTEND_DESIGN_PLAN.md       # approved copy of this design plan
  index.html
  package.json
  package-lock.json
  tsconfig.json
  vite.config.ts
  eslint.config.js
  prettier.config.json
  src/
    main.tsx
    App.tsx
    styles/
      globals.css
      tokens.css
      fonts.css
    components/
      layout/
        AppHeader.tsx
        Workspace.tsx
      question/
        QuestionForm.tsx
        ExampleQuestions.tsx
        DetailSelector.tsx
      answer/
        AnswerWorkspace.tsx
        DirectAnswer.tsx
        DiscoveryResults.tsx
        SchemeCard.tsx
        AbstentionState.tsx
        AnswerDetails.tsx
        ProgressState.tsx
        ErrorState.tsx
      sources/
        CitationButton.tsx
        SourceRail.tsx
        SourceItem.tsx
        SourceSheet.tsx
      settings/
        SettingsDialog.tsx
        ProviderStatus.tsx
        HowItWorksDialog.tsx
      ui/                       # small shadcn/Radix primitives only as needed
    hooks/
      useAnswer.ts
      useSourceSelection.ts
      useLocalPreferences.ts
    lib/
      api.ts
      schemas.ts
      errors.ts
      format.ts
    types/
      answer.ts
    test/
      setup.ts
      fixtures.ts
    assets/
      fonts/
  tests/
    question-form.test.tsx
    direct-answer.test.tsx
    discovery-results.test.tsx
    source-selection.test.tsx
    settings.test.tsx
    states.test.tsx
  e2e/
    answer-flows.spec.ts
    accessibility.spec.ts
    responsive.spec.ts
  public/
    favicon.svg
```

Keep components presentational where possible. `useAnswer` owns request state; source selection owns only UI state. Do not duplicate RAG rules in the frontend.

---

## 10. API Contract

### 10.1 Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service readiness and safe configuration status |
| `GET` | `/api/capabilities` | Languages, detail modes, available providers, max input length |
| `POST` | `/api/answers` | Submit question and receive one complete validated `AnswerResult` |
| `GET` | `/api/sources/{citation_id}` | Optional later source-passage lookup if not included initially |
| `GET` | `/` | Built React application in local production mode |

Version 1 should use a normal request/response POST, not SSE. SSE can be added later only when real progress or validated streaming behavior exists.

### 10.2 Request

```json
{
  "question": "What schemes help senior citizens?",
  "language": "English",
  "detail": "brief",
  "provider": "local"
}
```

Validation:

- Question is non-empty after trimming and within a documented maximum.
- Language is `English` or `Hindi`.
- Detail is `brief` or `detailed`.
- Provider is `local` or an actually available `groq` provider.
- Invalid requests receive a structured 422 response.

### 10.3 Response envelope

```json
{
  "request_id": "generated-locally",
  "answer": {
    "text": "...",
    "answer_mode": "direct",
    "abstained": false,
    "abstain_reason": null,
    "best_score": 0.71,
    "retrieved_chunks": 8,
    "provider": "local",
    "language": "English",
    "resolved_question": {
      "question_type": "named_scheme",
      "slug": "pm-kisan",
      "candidate_slugs": [],
      "matched_tags": {},
      "raw_match": "pm-kisan"
    },
    "citations": [
      {
        "index": 1,
        "slug": "pm-kisan",
        "scheme": "PM-KISAN",
        "section": "Benefits",
        "level": "Central",
        "state": null,
        "url": "https://...",
        "retrieved": "2026-...",
        "score": 0.71,
        "text": "Optional source passage text..."
      }
    ],
    "discovered_schemes": []
  }
}
```

Source text is optional in the current `AnswerResult`; if the UI requires full source passages, add it at the API adapter from already retrieved context or introduce a separate lookup. Do not fabricate source text or rerun retrieval with different settings solely to populate the panel.

For discovery, serialize the existing discovered-scheme metadata, including slug, name, state/level, score, sections, URL, retrieval date, and associated passages/citation numbers. The frontend must not infer citations from Markdown alone when structured relationships are available.

### 10.4 Errors

```json
{
  "error": {
    "code": "model_unavailable",
    "message": "The local Ollama model is unavailable. Start Ollama and try again.",
    "request_id": "..."
  }
}
```

Use safe error categories for invalid input, provider unavailable, missing index, stale artifacts, generation failure, timeout, and internal error. Do not return raw API keys, environment contents, stack traces, or local absolute paths to the browser.

### 10.5 Local security

- Bind FastAPI to `127.0.0.1`, not `0.0.0.0`, by default.
- CORS development origin limited to the Vite localhost port.
- Do not expose `/api/config` with secrets or arbitrary file paths.
- No endpoint may accept arbitrary provider base URLs or model paths from the browser.
- Treat generated answer Markdown as untrusted: support a restricted subset, disallow raw HTML, and validate external link protocols.
- Use sensible API request/body limits and explicit generation timeout handling.

---

## 11. Copy and Terminology

Use citizen-facing terms:

- **Find answer**, not “Execute RAG pipeline.”
- **Sources**, not “Context chunks.”
- **Scheme options**, not “Global semantic candidates.”
- **Local & private**, only when local provider is selected.
- **Cloud mode**, with a visible privacy warning.
- **Answer details**, for provider, similarity, and diagnostic data.
- **We could not find enough supporting information**, not “Hallucination prevented.”

Avoid unqualified claims such as:

- “100% accurate”
- “Verified eligibility”
- “All government schemes”
- “Hallucination-free”
- “Official government assistant”

Include the disclaimer near the response/source area:

> Use the linked official source to confirm current eligibility, benefits, and application requirements.

---

## 12. Implementation Phases

### Phase 0 — Baseline and safety

1. Create `feature/react-frontend` from `main`.
2. Record the current backend test result and Streamlit behavior.
3. Create `frontend/` and place this approved plan at `frontend/FRONTEND_DESIGN_PLAN.md`.
4. Confirm `.agents/`, `skills-lock.json`, design tools, scratch scripts, and screenshots remain untracked.
5. Do not commit or push without explicit approval.

**Exit:** Existing application behavior is documented and unchanged.

### Phase 1 — Typed API adapter

1. Add FastAPI/Uvicorn dependencies through the project's dependency management.
2. Implement `/api/health`, `/api/capabilities`, and `/api/answers`.
3. Serialize all existing `AnswerResult` fields needed by the UI.
4. Add safe error mapping and localhost-only server configuration.
5. Test direct, comparison, discovery, low-score, invalid-citation, model-not-found, and provider-error paths using mocks.
6. Verify existing Python tests still pass.

**Exit:** React can consume exactly the same behavior as Streamlit.

### Phase 2 — Frontend foundation

1. Scaffold React/TypeScript/Vite inside `frontend/` only.
2. Configure Tailwind, semantic tokens, local fonts, linting, formatting, Vitest, and Playwright.
3. Implement header, workspace shell, responsive container, buttons, form controls, dialogs, and focus styles.
4. Add typed API client, capabilities loading, error model, and request cancellation.
5. Build initial question form and settings with mock responses first.

**Exit:** Shell and controls are responsive, keyboard-usable, and tested without invoking the RAG backend.

### Phase 3 — Answer experiences

1. Implement direct-answer renderer with restricted Markdown and inline citation mapping.
2. Implement source rail, source sheet, and synchronized citation highlighting.
3. Implement discovery cards and client-only filtering.
4. Implement abstention, loading, error, cancellation, and empty states.
5. Implement answer details and provider/privacy indicators.
6. Preserve question and settings correctly through state changes.

**Exit:** Every existing Streamlit capability has a React equivalent.

### Phase 4 — Local packaging

1. Add FastAPI static-file serving for `frontend/dist`.
2. Add a local startup command/script that builds or checks the frontend and starts one server.
3. Keep `streamlit run app.py` documented as the fallback.
4. Verify restart, cache behavior, and no public network binding.

**Exit:** One local URL serves the complete application.

### Phase 5 — Verification and visual refinement

1. Run Python and frontend unit/component suites.
2. Run Playwright against real backend paths.
3. Capture and inspect desktop/tablet/mobile states.
4. Test long English/Hindi text, missing sources, 10-scheme discovery, and errors.
5. Run accessibility checks and manual keyboard review.
6. Refine visual issues from screenshots in batches, not by guesswork.
7. Compare behavior against Streamlit for the same questions.

**Exit:** Functional parity, visual quality, and regression evidence are documented.

---

## 13. Verification Matrix

| Scenario | Expected frontend result | Backend behavior |
|---|---|---|
| Benefits of PM-KISAN | Focused direct answer and scoped sources | Named retrieval/reranking unchanged |
| Compare two schemes | Direct comparison with allowed sources only | Comparison scope unchanged |
| Senior-citizen schemes | Up to ten distinct cards with valid citations | Deterministic discovery unchanged |
| Disability assistance in English/Hindi | Proper language rendering and discovery sources | Existing broad routing unchanged |
| Sukanya or low-evidence case | Informative abstention, no invented schemes | Abstention preserved |
| Invalid/missing citation | Abstention/error, not unsupported answer | Existing validation preserved |
| Local Ollama unavailable | Actionable local-model error, question retained | No silent cloud fallback |
| Groq selected | Warning before submission and cloud status | Only explicit provider change |
| Cancel during generation | Request cancelled/stale response ignored | No false success state |
| Repeated submissions | Latest request only, no duplicated answers | Generator reuse preserved |
| Narrow mobile viewport | No overflow; source sheet works | No backend change |
| Keyboard-only flow | Complete form, citations, settings, and dismissal | No backend change |

Run:

```powershell
C:\Python313\python.exe -m pytest -q --ignore=scratch
```

And, from `frontend/` after scaffolding:

```powershell
npm run lint
npm run typecheck
npm test -- --run
npm run build
npx playwright test
```

Do not claim parity until the real backend flows have been exercised, not just mocked frontend tests.

---

## 14. Performance Budget

- No large UI framework beyond the selected component primitives.
- No charting, animation, or 3D dependency.
- Lazy-load nonessential dialogs and source-sheet code if useful.
- Self-host subsetted font files with sensible fallbacks.
- Avoid rerendering all discovery cards for citation hover; update selection only.
- Keep initial compressed frontend assets modest; measure the actual production build.
- Reuse backend model/generator instances rather than loading them per request.
- Never use frontend animations to disguise slow generation; communicate the state honestly.

---

## 15. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| UI work accidentally changes RAG behavior | Thin API adapter, existing tests, Streamlit comparison |
| Existing citations lack full source text in response | Extend adapter/structured lookup deliberately; never fabricate passages |
| Too many design skills produce conflicting direction | Use this plan as the single approved visual contract; skills inform checks only |
| Local app exposed to the network | Bind to `127.0.0.1`, narrow CORS, no secrets endpoint |
| Generated Markdown introduces HTML/link risk | Restricted renderer, no raw HTML, protocol allowlist |
| Long local generation feels frozen | Clear progress, Stop action, retained question, no fake percentages |
| Responsive source panel becomes awkward | Desktop rail and mobile sheet, tested with long citations |
| Design becomes generic card dashboard | Task-first shell, restrained panels, evidence linking as the signature |
| Hindi text overflows or uses poor fallback | Devanagari-capable font and explicit long-content tests |
| Skills/tools are uploaded accidentally | Keep `.agents/`, tool artifacts, and lockfile untracked; review staged files |
| Migration delays evaluation/presentation | Phased delivery; Streamlit remains usable throughout |

---

## 16. Deliverables

- `frontend/` containing the entire React/TypeScript frontend codebase.
- `frontend/FRONTEND_DESIGN_PLAN.md` with the approved version of this plan.
- Thin FastAPI adapter and its Python tests.
- Responsive application shell, question form, settings, direct answers, discovery cards, and source inspection.
- Component and end-to-end tests.
- Local one-command startup workflow.
- Screenshots covering core desktop/mobile states.
- Verification summary comparing Streamlit and React behavior.
- Existing Streamlit application retained as a fallback.

---

## 17. Approval and Immediate Next Step

This document records the agreed architecture and a proposed visual system. It does not authorize changes in Plan mode.

After reviewing it:

1. Switch out of Plan mode.
2. Create the `frontend/` directory.
3. Copy this document to `frontend/FRONTEND_DESIGN_PLAN.md`.
4. Create `feature/react-frontend`.
5. Begin with Phase 0 and Phase 1, keeping the RAG pipeline and Streamlit fallback intact.

No frontend folder or application code has been created by this planning task.
