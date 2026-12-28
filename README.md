# Customer Support Ticket Classifier & Triage Assistant

An end-to-end **LangChain + Gemini** application implementing the **Project 1 End-to-End Implementation Guidelines** alongside a live **Modal + Gradio UI** and an interactive Node.js triage dashboard.

- **Live Modal Gradio App:** https://gupta-swati1401--ticket-classifier-ui.us-east.modal.run/
- **Google Colab Notebook (`main`):** https://colab.research.google.com/github/swatiicfai/Customer-Support-Ticket-Classifier/blob/main/notebooks/Project_1_Customer_Support_Ticket_Classifier.ipynb

## 1. Problem Understanding (Step 1)
- **Problem:** Support teams receive high volumes of unstructured tickets across email, web, and chat—covering duplicate charges, HTTP 500 outages, password-reset questions, vague reports (`"Something is wrong"`), sarcasm, Hinglish, spam, and prompt-injection attempts.
- **Who Faces It:** Support operations teams, billing/technical escalation engineers, and customers waiting for fast, accurate responses.
- **Proposed Solution:** A modular LangChain pipeline that normalizes tickets, runs 5 analysis chains in parallel (`RunnableParallel` + `RunnablePassthrough`), conditionally routes via `RunnableBranch` to specialized grounded reply chains, and emits a structured `SupportTicket` object.

## 2. Project Workflow Architecture (Steps 2–10)
The Python/LangChain implementation lives in `ticket_triage/` and step-by-step in `notebooks/Project_1_Customer_Support_Ticket_Classifier.ipynb`:

| Step | Guideline Requirement | Implementation |
| --- | --- | --- |
| **Step 1** | Problem understanding & objective | `notebooks/Project_1_Customer_Support_Ticket_Classifier.ipynb` & `README.md` |
| **Step 2** | Required libraries (`langchain`, `langchain-google-genai`, `grandalf`, `pydantic`, `python-dotenv`) | `pyproject.toml`, `requirements.txt` |
| **Step 3** | Configure Gemini LLM securely via `init_chat_model()` (with offline fallback `BaseChatModel`) | `ticket_triage/config.py` |
| **Step 4** | `SystemMessage`, `HumanMessage`, `ChatPromptTemplate`, `StrOutputParser`, `CommaSeparatedListOutputParser`, `PydanticOutputParser` | `ticket_triage/prompts.py`, `ticket_triage/schemas.py` |
| **Step 5** | Individual analysis chains (Category, Sentiment/Sarcasm, Severity/Risk, Spam/Prompt-Injection, Topics) | `ticket_triage/chains.py` |
| **Step 6** | Parallel execution via `RunnableParallel` + `RunnablePassthrough` | `build_parallel_analysis_chain()` |
| **Step 7** | Specialized reply generation chains (Critical Escalation, Billing, Technical, Clarification, General, Spam Filter) | `build_reply_router()` |
| **Step 8** | Conditional routing via `RunnableBranch` | `build_reply_router()` |
| **Step 9** | Structured `SupportTicket` creation (`priority`, `assigned_team`, `human_review_required`, `topics`, `generated_reply`, etc.) | `_create_support_ticket()` |
| **Step 10** | Full single-input LangChain pipeline + `grandalf` ASCII graph | `build_ticket_triage_chain()`, `render_workflow_graph()` |
| **Step 11** | Multi-scenario & adversarial testing (13 scenarios) | `ticket_triage/scenarios.py`, `tests/test_langchain_pipeline.py` |

## 3. Quick Start

### Python / LangChain Workflow (Steps 1–11)
1. Install dependencies with `uv` (recommended) or `pip`:
   ```bash
   uv sync
   # or: pip install -r requirements.txt
   ```
2. Optional: copy `.env.example` to `.env` and set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) to run against live Gemini via `init_chat_model()`. When no key is set, the pipeline uses `DeterministicTicketChatModel` (an offline `BaseChatModel`) so all chains, parsers, and routing still execute cleanly.
3. Run the CLI, graph visualization, or full Step 11 scenario suite:
   ```bash
   # Print grandalf workflow graph
   uv run python -m ticket_triage.cli --graph

   # Run all 13 synthetic scenarios
   uv run python -m ticket_triage.cli --scenarios

   # Triage a single ticket
   uv run python -m ticket_triage.cli --ticket "I was charged twice for my subscription. Please fix this immediately."

   # Run pytest suite
   uv run python -m pytest -v
   ```
4. Open `notebooks/Project_1_Customer_Support_Ticket_Classifier.ipynb` in Jupyter or Google Colab to walk through Steps 1–11 cell by cell.

### Gradio UI & Modal Cloud Deployment
- **Run Gradio UI locally:**
  ```bash
  uv run python -m ticket_triage.ui
  ```
- **Deploy to Modal (`modal_app.py`):**
  ```bash
  uv run python -m modal token new
  uv run python -m modal secret create gemini-api-key --from-dotenv .env --force
  uv run python -m modal deploy modal_app.py
  ```
- **Live Modal App:** https://gupta-swati1401--ticket-classifier-ui.us-east.modal.run/

### Node.js Web Dashboard & CLI (Original Phase 1 App)
The original zero-dependency Node.js web dashboard and test suite remain intact:
```bash
npm test
npm run cli -- --presets
npm start
```
Then open `http://127.0.0.1:3000`.

## 4. Synthetic Data Disclosure (Step 11)
All 13 test inputs in `ticket_triage/scenarios.py` (`S01`–`S13`) and the Step 11 notebook evaluation section are **artificially generated synthetic data**. They cover:
- Positive, neutral how-to (`"How do I reset my password?"`), and mixed tickets
- Negative duplicate-charge billing (`TCK-2001`), critical HTTP 500 outages, and security/data-leak reports
- Legal threats and social media escalation threats
- Promotional spam and vague/underspecified tickets (`"Something is wrong"`)
- Sarcasm, Hinglish input, and prompt-injection attempts
