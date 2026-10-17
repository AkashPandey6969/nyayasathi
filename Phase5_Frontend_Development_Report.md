# Phase 5 — Frontend User Interface & Client Experience Report

### NyayaSathi: Domain-Based Legal Assistant in Context of Nepal
**Degree:** Final Year Project (TU IOE BCT IV/II)  
**Team:** Akash Pandey (SEC079BCT005) · Arati Paudel (SEC079BCT008) · Mohit Bhatta (SEC079BCT020) · Shristi Shahi (SEC079BCT030)  
**Target Semester:** 2026 – 2027  
**Deliverable Module:** `frontend/` (React.js Single Page Application, Vite, Bilingual UI, Citation Rendering)

---

## 1. Executive Summary & Objectives

Phase 5 delivers a modern, high-performance, and accessible web interface designed specifically for citizens, legal researchers, and law students in Nepal. Traditional legal search in Nepal is hindered by complex legal jargon, inaccessible gazettes, and lack of bilingual interfaces. The frontend of NyayaSathi addresses this by providing:

1. **Native Bilingual Experience:** Real-time, one-click switching between Nepali (`नेपाली`) and English (`English`) across all UI elements, labels, place-holders, and sample questions.
2. **Typography for Devanagari:** Optimized rendering using *Noto Sans Devanagari* and *Inter* font stacks, ensuring diacritics, halanta, and conjunct ligatures render with zero clipping.
3. **Strict Citation Transparency:** Interactive statutory citation cards displaying the governing Act, Chapter, and Section (`दफा`) below each answer to completely eliminate black-box LLM hallucinations.
4. **Dual Hallucination Guard Telemetry:** Visual indicators for Pre-LLM vector relevance scores ($\ge 60\%$) and Post-LLM semantic drift warning badges.
5. **Session Management & Transcript Export:** Sidebar session history, conversation switching, and one-click export of consultations as formatted text transcripts.
6. **Integrated Expert Feedback Capture:** Built-in Likert scoring (👍 / 👎) with qualitative comment input directly wired to the Phase 7 evaluation database.

---

## 2. Frontend Architecture & Technology Stack

The client is built using modern React architecture, bundled with Vite for fast HMR (Hot Module Replacement) and minimal bundle size.

```
+--------------------------------------------------------------------------------+
|                             NyayaSathi React Client                            |
+--------------------------------------------------------------------------------+
|  [Sidebar Navigation]         [Main Consultation Workspace]                    |
|  - New Session Button         - Header: Brand, Language Toggle, Export         |
|  - Chronological History      - Domain Pill Filter Bar (Auto/Criminal/Civil/Land)|
|  - System Health Indicator    - Welcome Hero & Interactive Sample Prompts      |
|  - Clear History Option       - Conversation Message Stream:                   |
|                                 * User Query Bubble                            |
|                                 * Assistant Answer Body                        |
|                                 * Verified Citation Cards (Act, Chapter, Dafa) |
|                                 * Guard Telemetry (Cosine %, Latency ms)       |
|                                 * Interactive Feedback (Thumbs Up/Down)        |
|                               - Sticky Chat Input Bar & Legal Disclaimer       |
+--------------------------------------------------------------------------------+
                                       │
                                       ▼ HTTP / JSON
+--------------------------------------------------------------------------------+
|                       FastAPI Gateway (http://localhost:8000)                  |
+--------------------------------------------------------------------------------+
```

### Technology Matrix:
* **Core Framework:** React 19.x (Functional components, React Hooks: `useState`, `useEffect`, `useRef`).
* **Build Tooling:** Vite 6.x (ESBuild compilation, sub-second cold starts).
* **Iconography:** `lucide-react` (Clean, lightweight SVG vector icons: `Scale`, `Globe`, `ShieldCheck`, `BookOpen`, `ThumbsUp`, `Download`).
* **Design & Styling:** Custom Vanilla CSS Design System with CSS Custom Properties (Variables), glassmorphism, flexbox/grid responsive layouts, and zero heavy external styling frameworks.
* **Typography:** Google Fonts (`Inter` for Latin scripts; `Noto Sans Devanagari` for high-legibility Devanagari glyphs).
* **API Integration:** Native asynchronous `fetch()` API with proxying to backend (`/api/*`).

---

## 3. Directory Layout & Key Files

The frontend application is structured inside the `frontend/` directory:

```
dataset/
├── frontend/
│   ├── public/
│   │   ├── favicon.svg          # Scales of Justice SVG favicon
│   │   └── icons.svg            # Static SVG asset collection
│   ├── src/
│   │   ├── assets/
│   │   │   └── hero.png         # Project hero logo asset
│   │   ├── App.jsx              # Core application logic, UI state, rendering, event handling
│   │   ├── App.css              # Component-specific styles and micro-animations
│   │   ├── index.css            # Global CSS variables, reset, typography, and theme tokens
│   │   └── main.jsx             # React DOM entry point
│   ├── index.html               # HTML5 shell with Google Font imports and metadata
│   ├── package.json             # NPM dependencies and build scripts
│   ├── vite.config.js           # Vite dev server and proxy configuration
│   └── README.md                # Frontend setup guide
```

---

## 4. In-Depth Component & Feature Implementation

### 4.1 Native Bilingual Localization Engine (`TRANSLATIONS`)
Rather than relying on runtime translation APIs (which introduce translation latency and inaccuracy for legal terminology), the frontend implements a deterministic dictionary engine:

* **Structure:** A centralized `TRANSLATIONS` constant containing complete language objects for `ne` (Devanagari Nepali) and `en` (English).
* **Covered Scope:**
  * Application titles and subtitles (*न्यायसाथी: नेपालको कानुनी सहायक* vs *NyayaSathi: Nepalese Legal AI Assistant*).
  * Domain selection tabs (*स्वतः पहिचान*, *फौजदारी*, *देवानी/पारिवारिक*, *भूमिसम्बन्धी*).
  * Interactive starter prompt cards.
  * System alerts, loading messages (*नेपाल कानुनको दफा र अनुसूचीहरू खोज्दै...*), error states, and disclaimers.
* **State Persistence:** User language choice is maintained in React state and synchronized with document title metadata.

### 4.2 Strict Statutory Citation Cards
To fulfill the project's core requirement of **Zero Citation Hallucination**, citations are not rendered as raw LLM text. Instead, they are parsed from the API's structured `citations` payload and rendered as dedicated UI cards:

* **Visual Design:** Distinct bordered containers featuring the `BookOpen` icon.
* **Metadata Fields Rendered:**
  * **Act Name:** e.g., *मुलुकी अपराध संहिता ऐन, २०७४* (National Penal Code, 2017).
  * **Chapter (`परिच्छेद`):** e.g., *परिच्छेद १७: चोरी तथा डाँका सम्बन्धी कसूर*.
  * **Section (`दफा`):** e.g., *दफा २४१: चोरी गर्न नहुने*.
  * **Official Source:** e.g., *नेपाल कानुन आयोग (Nepal Law Commission)*.
* **Impact:** Users and examining judges can immediately verify the statutory authority backing each answer without searching through physical gazettes.

### 4.3 Dual Guard Telemetry & Confidence Badges
The frontend provides real-time transparency into the mathematical verification happening behind the scenes:

1. **Relevance Score Badge:**
   * Displays the Pre-LLM cosine similarity metric formatted as a percentage (e.g., `84.7% प्रासङ्गिक`).
   * Green badge (`ShieldCheck`) indicates strong statutory grounding exceeding the $\tau_1 = 0.60$ threshold.
2. **Semantic Drift Warning Banner:**
   * If Guard ② detects potential post-generation drift ($S_{\text{post}} < 0.50$), an amber warning box with `AlertTriangle` is conditionally rendered:
     > *"चेतावनी: उत्तर मूल कानुनी पाठभन्दा केही फरक हुन सक्छ।" (Notice: Answer may have slight semantic drift from original statutory context).*
3. **Execution Latency Counter:**
   * Displays the exact execution time in milliseconds (`7,420 ms`), demonstrating system responsiveness to the user.

### 4.4 Session Management & History Drawer
* **Collapsible Sidebar:** Toggled via `PanelLeftClose` / `PanelLeftOpen` icons to maximize workspace on mobile and desktop screens.
* **Chronological Session List:** Automatically organizes chats by timestamp, displaying the first user query as the conversation title.
* **Conversation Switching:** Clicking an existing session invokes `/api/history/{session_id}` to hydrate the active chat stream without reloading the page.
* **New Chat Creation:** Generates a new UUIDv4 session identifier and resets the view to the welcome state.
* **Session Deletion:** Allows users to clear session records.

### 4.5 Interactive Legal Feedback & Likert Collection
To collect ground-truth human evaluation data for Phase 7, each assistant response includes an interactive feedback module:
* **Thumbs Up / Thumbs Down:** One-click submission indicating legal validity ($+1$ or $-1$).
* **Modal Comment Input:** Expands an optional inline textarea allowing legal researchers or law students to annotate specific inaccuracies (e.g., *"दफा २४२ मा ३ वर्ष कैद हुनुपर्नेमा ५ वर्ष उल्लेख भयो"*).
* **API Dispatch:** Sends payload to `/api/feedback`, persistently logging the evaluation directly into SQLite.

### 4.6 Legal Consultation Transcript Export
* **One-Click Export (`Download`):** Formats the active consultation into a clean, human-readable text document containing:
  * Consultation timestamp and session ID.
  * Active domain filter.
  * Full chronological transcript of questions and answers.
  * Enumerated statutory citations (Act, Chapter, Section).
  * Legal disclaimer.
* **Download Trigger:** Uses standard HTML5 blob download (`NyayaSathi_Legal_Transcript_<date>.txt`), allowing users to save consultations for offline legal study.

---

## 5. UI/UX Design System & Typography Implementation

The interface was designed from the ground up to feel authoritative, clean, and culturally tailored:

### 5.1 Color Palette & Theme Tokens (`frontend/src/index.css`)
```css
:root {
  --color-primary: #1e3a8a;       /* Deep Navy Blue - Represents Legal Authority */
  --color-primary-hover: #172554;
  --color-accent: #b45309;        /* Warm Ochre / Bronze - Represents Justice Seal */
  --color-background: #0f172a;    /* Sleek Slate Dark Mode */
  --color-surface: #1e293b;       /* Elevated Card Surface */
  --color-border: #334155;        /* Subtle divider borders */
  --color-text-main: #f8fafc;     /* High-contrast crisp text */
  --color-text-muted: #94a3b8;    /* Secondary metadata text */
  --color-guard-pass: #10b981;    /* Emerald Green for Verified Guards */
  --color-guard-warn: #f59e0b;    /* Amber for Semantic Drift */
}
```

### 5.2 Devanagari Typography Tuning
* Standard system fonts often clip Devanagari vowel signs (*matras*) and conjunct characters (*halanta*).
* NyayaSathi forces line-height expansion (`line-height: 1.65`) and applies:
  ```css
  font-family: 'Noto Sans Devanagari', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  ```
  This ensures smooth rendering for complex legal terms like *सम्बन्धविच्छेद*, *अंशबन्डा*, and *सार्वजनिक हित*.

---

## 6. Integration & Verification

The frontend interface was validated across key scenarios:

1. **End-to-End Chat Flow:** Tested across all 3 domains with real-time stream updating and automatic auto-scrolling to the latest answer.
2. **Rejection Handling:** Tested out-of-domain queries; verified that the UI cleanly displays the Pre-LLM Guard rejection card without crashing or hanging.
3. **Cross-Language Consistency:** Verified that switching between Nepali and English preserves active chat messages while immediately toggling all system labels.
4. **Responsive Layout:** Tested across mobile (375px), tablet (768px), and 1080p desktop viewports; verified that the sidebar folds into a mobile overlay and citation cards wrap cleanly.

---

## 7. Significance for the Final Year Project (FYP) Report

When writing the TU IOE Final Year Project Report:
* **Chapter 4 (System Implementation):**
  * Include UI screenshots showing: (1) The Welcome Screen with Domain Bar, (2) An answered legal query with Verified Citation Cards, and (3) A rejected out-of-scope query.
  * Detail the component tree, state management flow, and the localization dictionary architecture.
* **Chapter 5 (Testing & Results):**
  * Highlight the usability benefits of strict citation cards and real-time guard confidence scores in eliminating user distrust in generative legal AI.
  * Report how the embedded feedback buttons enabled collecting the double-blind human evaluation dataset for Phase 7.
