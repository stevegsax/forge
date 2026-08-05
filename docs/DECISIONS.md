# Design Decisions

This document captures key design decisions and their rationale. Decisions are numbered for reference.

## D1: Batch Mode Over Conversational Streaming

> **Amended by D76 and D79** — the "batch mode enables true parallelism" rationale is stale: batch is a cost lever (D76), submitted as single-request batches (D79), and parallelism comes from Temporal fan-out, not the batch API.

**Decision:** Forge uses LLM batch mode with document completion rather than iterative streaming (REPL-style) interaction.

**Rationale:** Batch mode enables true parallelism. Each request is self-contained with no dependency on conversation history, allowing multiple requests to execute simultaneously. The system invests in upfront planning to identify parallelizable work, then submits independent requests. Temporal provides the execution loop rather than a chat-style REPL.

## D2: Universal Workflow Step

**Decision:** Every task type (code generation, review, conflict resolution, knowledge extraction, research) uses the same workflow primitive: construct, send, receive, serialize, transition.

**Rationale:** A single primitive means the orchestration engine has no special-case logic for different task types. The differentiation lives entirely in prompts, context assembly, and validation criteria. This keeps the workflow machinery simple and makes adding new task types a matter of writing new prompts.

## D3: Temporal for Orchestration

> **Amended by D95** — transition evaluation is no longer a separate activity; it is a pure function inlined into the workflow's step logic. The core (Temporal for orchestration; the LLM call as an activity) stands.

**Decision:** Use Temporal for workflow orchestration rather than a custom scheduler.

**Rationale:** Temporal provides durable execution, retry semantics, child workflows (for fan-out/gather), signal handling (for human interaction), and visibility into workflow state. These are hard problems that Temporal solves well. The LLM call and transition evaluation are separate Temporal activities, giving us independent retry and timeout control for each.

## D4: Orchestrator Assigns Tasks (Not Self-Selection)

**Decision:** The orchestrator selects tasks and creates agents to complete them, rather than having agents self-select from a task pool.

**Rationale:** Eliminates the entire class of lock-contention and duplicate-work problems. There is no race condition because there is no race. The tradeoff is that decomposition quality depends entirely on the planner, but we accept this because we are investing heavily in planning.

## D5: Hub-and-Spoke Coordination (Not Peer-to-Peer)

**Decision:** Sub-agents report results to their parent workflow, which coordinates. No direct agent-to-agent messaging.

**Rationale:** Fan-out/gather via Temporal child workflows is a natural hub-and-spoke pattern. The parent is always the coordination point. When an agent discovers information that affects siblings (e.g., a schema change is needed), the response goes back to the orchestrator, which decides whether to reprioritize. This avoids the complexity of peer-to-peer messaging between batch jobs.

## D6: Git Worktrees as General-Purpose Isolation

**Decision:** Git worktrees serve as the isolation mechanism for all task types, not just code.

**Rationale:** Worktrees provide independent working directories with controlled reconciliation via merge. This applies equally to code branches, research threads, analysis tracks, or any work product that benefits from parallel progress. Git also provides history, diffing, and a natural audit trail.

## D7: Human-Gated Merges

**Decision:** All merges to `main` require human approval. The system never auto-merges.

**Rationale:** Safety. Until the system has proven its planning and conflict resolution capabilities, a human in the loop at the merge point prevents compounding errors. This is a conservative choice for v1 that can be relaxed later.

## D8: Conflict Avoidance Through Planning, Not Locking

> **Amended by D69 and D71** — the "sequential execution / parallelism deferred" stance is superseded for fan-out: recursive parallel sub-tasks (D69) with LLM conflict resolution (D71) ship; D74 still defers parallel execution of independent top-level tasks.

**Decision:** The primary conflict avoidance mechanism is task ordering and explicit write-scope boundaries in the plan, not file locks or branch coordination.

**Rationale:** Good planning should minimize conflicts. Each task specifies what it will touch and what it must not touch. For v1, we trade parallelism for conflict avoidance (sequential execution). Parallel execution with optimistic concurrency is deferred. When conflicts do arise, resolution is another instance of the universal workflow step.

## D9: Halt and Escalate as Default Policy

**Decision:** When the orchestrator encounters a situation it cannot classify, it halts and escalates to a human rather than attempting to continue.

**Rationale:** The failure modes of continuing with a bad plan (wasted tokens, divergent branches, wrong results) are worse than the cost of pausing. Two escalation types: "confused halt" (unclassifiable result, immediate stop) and "degraded halt" (anomalous metrics, softer notification).

## D10: Model Routing via Capability Tiers

> **Amended by D94** — the tier concept stands; the tier-to-model mapping is now single-sourced in `sax_platform.llm.tiers`, with the pins live-verified at implementation time (see D94's 2026-07-16 note: sonnet-5/opus-4-8/haiku-4-5).

**Decision:** The planner specifies a capability tier per task (reasoning, generation, summarization, classification). The orchestrator resolves tiers to concrete models at dispatch time.

**Rationale:** Decouples task definitions from specific models. As cheaper models improve, update the tier-to-model mapping without changing prompts or workflows. Enables tracking success rates per tier to discover where capability boundaries actually are.

## D11: Planning Gets Premium Resources

**Decision:** Dedicate the most expensive models and highest token budgets to planning and conflict resolution.

**Rationale:** Plan quality bounds everything downstream. A good plan reduces conflicts, improves validation, and produces better results. Planning is the hard part of the problem; the more we figure out early, the easier the rest of the process is.

## D12: Deterministic Before LLM-Based Validation

**Decision:** Always run deterministic validation (lint, type check, schema validation, tests) before LLM-based review.

**Rationale:** Deterministic checks are cheap, fast, and reliable. LLM-based evaluation is reserved for subjective or complex judgments that cannot be computed. When two LLM reviewers disagree, escalate to a more expensive model to break the tie.

## D13: Knowledge Extraction as Independent Workflow

> **Superseded by D92** — forge's playbooks subsystem (including its extraction workflow) is deleted; knowledge extraction is pbook's job, and forge consumes it via the `knowledge.approved_entries` view.

**Decision:** Playbook generation runs on its own schedule, independent of the task execution critical path.

**Rationale:** Avoids adding latency to task execution. Playbooks are an optimization, not a correctness requirement. New tasks use the latest available playbooks at context assembly time. Staleness is acceptable.

## D14: Context Assembly is a Packing Problem

**Decision:** Context assembly is deterministic and budget-aware. It prioritizes context elements by importance and truncates gracefully to fit the target model's token limit.

**Rationale:** Different model tiers have different token limits. Including too much context wastes budget; including too little produces poor results. Priority ordering (task description > immediate context > interfaces > validation results > playbooks > broad context) ensures the most important information is always present.

## D15: Retry From Clean State

**Decision:** On task failure, document the problem, create a fresh worktree, and start over. On repeated failure, halt and escalate.

**Rationale:** Clean-state retries are simpler and more predictable than attempting to continue from a partially completed state. Worktrees are disposable by design. The failure documentation from both attempts is included in the escalation report.

## D16: Task-Level vs. Sub-Agent Commit Behavior

**Decision:** Task-level agents (assigned directly by the orchestrator) commit after each internal step. Sub-agents are transitory and do not commit.

**Rationale:** Task-level agents represent meaningful units of work whose progress should be tracked. Sub-agents are implementation details of a task -- their outputs are consumed by the parent and incorporated into the parent's commits.

## D17: Recursion Budget Per Task

**Decision:** Each task in the plan specifies a recursion budget (maximum fan-out depth). This is configurable per prompt.

**Rationale:** Unbounded recursion creates deep trees that are expensive and hard to reason about. The planner, which has the most context about task complexity, decides how much decomposition each task warrants.

## D18: Dual Representation of Task Results

**Decision:** Each task produces both its full output (for storage and merge) and a compact digest (for consumption by parent gather steps and sanity checks).

**Rationale:** Gather steps need to understand all children's outputs within a single context window. Full outputs may not fit. A digest designed for parent consumption keeps gather steps tractable without losing detail in the stored artifacts.

## D19: Sanity Check as Recurring Meta-Task

**Decision:** Periodically re-evaluate the plan against completed work. Triggered by time, events (new tasks discovered), or thresholds (failure rate).

**Rationale:** Plans can become stale as work reveals new information. The sanity check consumes knowledge extraction summaries and determines whether the plan is still valid or needs revision. This is the system's self-correction mechanism.

## D20: Self-Bootstrapping Development

**Decision:** Each phase of Forge's development uses the previous version to build the next iteration, starting with a minimal manual foundation.

**Rationale:** The system is its own best test case. Early phases are simple (single-step, single-model, hardcoded context, human review). Each subsequent phase adds one dimension of complexity. Early halts become training data for improving the system.

## D21: Auto-Fix Before Validation

**Decision:** Run `ruff check --fix` and `ruff format` on generated files before running validation checks. Enabled by default via `ValidationConfig.auto_fix`. All ruff invocations use `--config tool-config/ruff.toml` to ensure consistent rules across worktrees (see D22).

**Rationale:** Deterministic cosmetic cleanup (unused imports, `typing.List` → `list`, formatting) is not the LLM's job. Burning retry budget on issues that `ruff` can fix in milliseconds wastes tokens and time. Reserve validation failures for issues the LLM actually needs to think about: logic errors, test failures, architectural violations. The `auto_fix` flag exists for opt-out in debugging or evaluation scenarios.

## D22: Standardized Tool Configuration Location

**Decision:** Tool configurations live in `tool-config/` in the repository root. Ruff invocations reference `--config tool-config/ruff.toml` rather than relying on config file discovery.

**Rationale:** Git worktrees share the repository's file tree, so `tool-config/` is available in every worktree automatically. Explicit `--config` avoids ambiguity from ruff's config file discovery, which can pick up different files depending on the working directory. A dedicated directory keeps tool configs separate from project metadata (`pyproject.toml`) and makes it obvious where to look.

## D23: Step-Level Retry Over Task-Level Retry for Planned Execution

**Decision:** In multi-step planned execution, retry at the step level using `git reset --hard HEAD && git clean -fd` rather than destroying and recreating the worktree. If a step exhausts retries, the task fails terminal. Task-level retry (re-plan from scratch) is deferred to Phase 3.

**Rationale:** Phase 1 retries destroy and recreate the entire worktree. In multi-step execution, prior steps are already committed — destroying the worktree would lose that progress. Step-level reset preserves committed work while giving the current step a clean slate. This is a natural consequence of the incremental commit strategy: each committed step is a checkpoint.

## D24: Planning as a Separate Activity

**Decision:** Planning (task decomposition) is a separate Temporal activity from the step-level LLM call, with its own prompt construction, output schema (`Plan` vs `LLMResponse`), and agent configuration.

**Rationale:** Planning and execution have different concerns. The planner needs to see the full task description and produce a structured plan (ordered steps with dependencies and file targets). Step execution needs to see the current step's context, completed step history, and produce file outputs. Sharing the `call_llm` activity for both would conflate two distinct prompting strategies. Separate activities also allow different timeout and retry configurations.

## D25: Single Worktree for the Entire Plan

**Decision:** A single git worktree is created before planning and persists across all steps. Steps commit incrementally to this worktree.

**Rationale:** Steps in a plan are sequential and build on each other. Step 2 may read files that step 1 created. A shared worktree with incremental commits makes prior step outputs available as regular files via `context_files`. This also produces a linear commit history in the worktree branch, making human review straightforward — each commit corresponds to one plan step.

## D26: Compound Task IDs for Sub-Task Isolation

**Decision:** Sub-tasks use compound IDs in the form `{parent_task_id}.sub.{sub_task_id}`. These IDs are used for worktree paths and branch names via the existing git functions.

**Rationale:** Dots are already valid in the task ID regex (`^[A-Za-z0-9][A-Za-z0-9._-]*$`), so all existing git functions (`worktree_path`, `branch_name`, `create_worktree`, `remove_worktree`) work unchanged. The compound ID makes the parent-child relationship visible in git branch names (e.g., `forge/my-task.sub.analyze-schema`) and worktree paths, aiding debugging and cleanup.

## D27: File Conflict as Terminal Error

> **Superseded by D71** — fan-out file conflicts now go to REASONING-tier LLM resolution by default; terminal error is opt-in via `--no-resolve-conflicts`.

**Decision:** When two sub-tasks produce files at the same path, the fan-out step fails with a terminal error rather than attempting resolution.

**Rationale:** File conflicts between sub-tasks indicate a planning error — the planner should have assigned non-overlapping file targets. Automatic resolution (last-writer-wins, merge, or LLM-based) adds complexity and risks silent data loss. Failing terminal surfaces the planning error for human review. LLM-based conflict resolution is deferred to a future phase.

## D28: Sub-Task Context Reads From Parent Worktree

**Decision:** Sub-task context files are read from the parent worktree, not the sub-task's own worktree.

**Rationale:** Sub-task worktrees start as copies of the parent branch state. Context files referenced by sub-tasks are files from prior steps that are already committed to the parent worktree. Reading from the parent is explicit about the data source and avoids confusion about which worktree's state is being used.

## D29: No Recursive Fan-Out in Phase 3

> **Superseded by D69** — recursive fan-out is allowed with a depth budget (`--max-fan-out-depth`, default 1).

**Decision:** Sub-tasks execute the universal workflow step but cannot themselves fan out into further sub-tasks. Fan-out depth is limited to one level.

**Rationale:** Recursive fan-out introduces tree-shaped execution that is harder to reason about, debug, and bound. Phase 3 proves out the fan-out/gather primitive at a single level. Recursive fan-out can be added in a future phase by allowing `ForgeSubTaskWorkflow` to detect sub-tasks in its step, but the additional complexity is not justified until single-level fan-out is proven.

## D30: Python `ast` Over tree-sitter for Phase 4

**Decision:** Use Python's stdlib `ast` module for code analysis in Phase 4. Defer tree-sitter to a future multi-language phase.

**Rationale:** Phase 4 targets Python only, and Forge analyzes valid committed code (not in-progress edits). For this use case, `ast` is simpler (zero dependencies), provides full access to Python type annotations, and has a cleaner API for extracting structured information. tree-sitter's advantages — error-tolerant parsing, incremental re-parsing, multi-language support — are not needed yet. When non-Python language support is added, tree-sitter becomes the natural choice, and the `code_intel` package's interface can accommodate both backends behind the same API.

## D31: grimp Over Custom Import Resolution

> **Amended by D96** — grimp stands, but it now runs in a subprocess with the task worktree on `PYTHONPATH` (it was analyzing the worker's installed package), with explicit degradation flags and a file-walk fallback.

**Decision:** Use `grimp` for import graph analysis rather than building import resolution from scratch.

**Rationale:** Import resolution in Python is surprisingly complex: relative imports, namespace packages, `src/` layouts, `__init__.py` re-exports, editable installs. `grimp` handles all of these correctly with Rust-backed performance and provides a rich query API (`find_upstream_modules`, `find_downstream_modules`, `find_shortest_chain`, `get_import_details` with line numbers). Building this from scratch would be a significant effort with many edge cases. `grimp` is actively maintained (used as the engine for `import-linter`).

## D32: PageRank for Importance Ranking

**Decision:** Rank files by importance using PageRank on the import graph, following Aider's approach.

**Rationale:** Not all files in the import graph are equally important for context. A utility module imported by 30 files is more important than a leaf module imported by one. PageRank naturally surfaces "hub" files (heavily imported utilities, base classes, shared types) that provide the most context value per token. Personalized PageRank with seed weights on target files biases the ranking toward files relevant to the current task. This approach is validated by Aider's production usage and by a 2025 benchmark showing AST-derived deterministic graphs achieving 15/15 correctness vs. 6/15 for vector-only RAG — at 70x lower cost than LLM-extracted graphs.

## D33: Character-Based Token Estimation

> **Amended by D96** — the fixed 4:1 constant is replaced by a calibrated chars-per-token estimator with explicit `effective_budget` arithmetic; estimation-not-tokenization stands.

**Decision:** Estimate tokens at 4 characters per token rather than using a tokenizer library.

**Rationale:** The purpose of token budgeting is overflow prevention, not exact accounting. A 4:1 character-to-token ratio is conservative for English and code. It avoids adding a dependency on `tiktoken` (OpenAI-specific) or model-specific tokenizers. If estimation accuracy becomes a problem, a tokenizer can be substituted behind the same interface.

## D34: Automatic Discovery Augments, Does Not Replace

**Decision:** Automatic context discovery supplements manual `context_files`. If both are specified, manual files are included at priority 6 (packed if budget allows).

**Rationale:** There are context files that import graph analysis cannot discover: configuration files, documentation, test fixtures, data samples, non-Python files. Manual specification remains the escape hatch for these. The planner already produces `context_files` lists — these continue to work. Automatic discovery fills the gap when the caller or planner doesn't know what to include.

## D35: Signature Extraction as Graceful Degradation

**Decision:** When a file is too large to include in full within the token budget, fall back to including its extracted signatures instead of omitting it entirely.

**Rationale:** A file's interface (function signatures, class definitions, type annotations) is almost always more useful than nothing. This implements the "graceful truncation" principle from D14: lower-priority items are reduced before being dropped. A 500-line module's 20-line signature summary fits easily and gives the LLM enough to produce correct imports and type-compatible code. Validated by repominify's finding of 78-82% token reduction while preserving the information LLMs need to produce correct output.

## D36: Repo Map as Standard Context

**Decision:** Include a compressed repo map (file paths + top-ranked signatures) in every context assembly, sized to a configurable token budget (default: 2048 tokens).

**Rationale:** The repo map gives the LLM structural orientation — which modules exist, what their public interfaces are, and how they relate. This is especially valuable for the planner, which must decompose tasks across a codebase it hasn't seen. Aider, Continue.dev, Kiro, and Augment Code all include some form of repo map. The fixed token budget (with binary search sizing) ensures the map never dominates the context window. Following Aider's approach: PageRank-ranked symbols are included in descending order until the repo map budget is filled.

## D37: Import Depth Limit

**Decision:** Trace imports to a configurable depth (default: 2). Direct imports get full content; deeper imports get signatures only.

**Rationale:** Import graphs in real projects can be deep and wide. Unbounded traversal would pull in the entire project. Depth 2 captures the immediate dependency neighborhood — the files that target files import, and the files those import. Beyond that, signatures provide sufficient interface information. The depth limit is configurable for tasks that need broader or narrower context.

## D38: Defer LSP to a Future Phase

**Decision:** Do not integrate LSP in Phase 4. Defer to a future phase.

**Rationale:** Research confirms the hybrid ast + LSP pattern is the consensus for production tools (Claude Code, Kiro, OpenCode all use it). However, LSP requires managing language server lifecycles across multiple git worktrees, which adds significant operational complexity. The `ast` module + `grimp` combination provides sufficient analysis for Phase 4's goals (import discovery, symbol extraction, importance ranking). LSP becomes valuable when Forge needs precise cross-file reference tracking ("find all callers of this function"), type inference beyond annotations, or diagnostic feedback loops — natural additions once Phase 4's foundation is proven.

## D39: SQLite Observability Store Outside Temporal Payloads

> **Partially stale** — the store is now SQLite (dev/test) *or* Postgres (production) behind one SQLAlchemy interface; the "outside Temporal payloads" principle still holds.

**Decision:** Full LLM interaction data (prompts, context, responses) is persisted to a local SQLite database rather than stored in Temporal workflow results. Temporal payloads carry only lightweight statistics (model name, token counts, latency).

**Rationale:** Temporal has a ~2MB payload limit for workflow results. A planned workflow with 5 steps could produce 2MB+ of prompts alone (each step assembles up to 100k tokens of context). Storing prompts in the Temporal result would hit this limit. A local SQLite database has no such constraint and provides rich queryability (filter by task, step, date range). The Temporal result remains lean and fast to retrieve, while the full observability data is available via CLI queries against SQLite.

## D40: SQLAlchemy for Database Access

> **Note** — the rationale's "future PostgreSQL / multi-worker" path is now implemented; the SQLAlchemy decision itself is unchanged.

**Decision:** Use SQLAlchemy (Core + ORM) for all database access rather than raw `sqlite3`.

**Rationale:** SQLAlchemy provides a well-tested abstraction over database connections, transactions, and schema definition. It handles connection pooling, thread safety, and migration support (via Alembic) that would require manual implementation with raw `sqlite3`. The ORM layer maps directly to Pydantic models, reducing boilerplate. SQLAlchemy also enables future migration to PostgreSQL or another backend without changing application code — important if Forge eventually runs with a shared database in a multi-worker deployment.

## D41: Alembic for Schema Management

**Decision:** Use Alembic for database schema migrations rather than ad-hoc `CREATE TABLE IF NOT EXISTS` statements.

**Rationale:** The observability schema will evolve as Forge adds features (tool calling, cost tracking, evaluation scores). Alembic provides versioned migrations, rollback support, and autogeneration from SQLAlchemy models. This prevents schema drift between development and production databases and makes schema changes reviewable in version control. The initial migration creates the baseline schema; subsequent features add migrations incrementally.

## D42: Best-Effort Store Writes in Activities

> **Partially superseded** — store writes now go through a retried `persist_to_store` activity that fails the workflow loudly on prolonged DB outage, and the store is mandatory (`FORGE_DB_URL`, no more `FORGE_DB_PATH`). Best-effort still governs reads and message logging.

**Decision:** Store writes in LLM activities are wrapped in try/except and log warnings on failure. The store never blocks or fails the main workflow.

**Rationale:** Observability is secondary to task execution. If the database is unavailable (disk full, permissions, corruption), the LLM call should still succeed and return its result to the workflow. The store is a side effect, not a dependency. This also simplifies testing — activities can be tested without a database by setting `FORGE_DB_PATH` to empty string.

## D43: Playbooks as Flat Tagged Entries

> **Superseded by D92** — the `playbooks` table is deleted with the rest of forge's playbooks subsystem; pbook's entry model is the keeper.
>
> **Note** — tag filtering no longer uses SQLite `json_each()` (unavailable on Postgres); it uses a dialect-free `tags_overlap`. The flat-tagged-entry decision is unchanged.

**Decision:** Playbook entries are flat rows in a `playbooks` table, indexed by JSON tag arrays. No hierarchy or categorization beyond tags.

**Rationale:** Flat entries are simple to store, query, and display. Tags provide flexible categorization without requiring a taxonomy. SQLite's `json_each()` function enables efficient tag-based queries. Hierarchy (e.g., grouping by project or domain) can be added later as a view over the same data without schema changes.

## D44: Extraction as a Temporal Workflow

> **Superseded by D92** — forge's extraction workflow is deleted; extraction lives in pbook's `IngestWorkflow`.

**Decision:** Knowledge extraction is a Temporal workflow with three activities: fetch input, call LLM, save results. It follows D2 (universal workflow step).

**Rationale:** Extraction is another instance of the universal workflow step: construct context, call LLM, serialize result. Using a Temporal workflow provides the same durability, retry, and observability guarantees as task execution. The three-activity decomposition separates I/O (store reads/writes) from the LLM call, enabling independent retry and timeout configuration.

## D45: Relevance by Tag Overlap

> **Superseded by D92** — retrieval becomes lexical rank fused with tag overlap (tags boost, never gate), fixing the recall hole where zero-tag entries could never surface; the determinism principle is preserved (still no embeddings on forge's hot path).

**Decision:** Playbook retrieval uses deterministic tag matching rather than semantic similarity (vector embeddings).

**Rationale:** Tag inference from file extensions and description keywords is deterministic, fast, and transparent. It requires no embedding model, no vector database, and no similarity threshold tuning. The tags used for retrieval are the same tags used during extraction, so the matching is consistent. Semantic similarity can be added later if tag overlap proves insufficient.

## D46: Playbooks Share the Observability Store

> **Superseded by D92** — the `playbooks` table is deleted; knowledge lives in pbook's store, read through the `knowledge.approved_entries` view.

**Decision:** Playbooks are stored in the same SQLite database as interactions and runs, managed by the same Alembic migration system.

**Rationale:** A single database simplifies deployment, backup, and migration. The observability store already handles connection management, WAL mode, and migration on worker startup. Adding a table is a single Alembic migration. The `playbooks` table references `source_workflow_id` from the `runs` table, making cross-table queries straightforward.

## D47: PLAYBOOK Representation Type

> **Superseded by D92** — the representation type goes with the playbooks subsystem; knowledge context items come from the pbook view instead.

**Decision:** Add a `PLAYBOOK` value to the `Representation` enum to distinguish playbook context items from repo map items, both of which sit at priority 5.

**Rationale:** Before Phase 6, priority 5 was exclusively used by repo map items. Playbook items also belong at priority 5 (lower priority than file content, higher than manual context). Adding a distinct representation type allows `build_system_prompt_with_context` to filter and render each type in its own section without ambiguity.

## D48: LLM-Guided Context Exploration

> **Amended by D96** — exploration stands but gains a budget: mode-aware round caps, per-round request caps, deduplication, and a total-token cap (the loop was effectively unbounded).

**Decision:** The LLM chooses what context to request from a menu of available providers. Context requests are fulfilled by Temporal activities, not inline tool calls. The LLM iterates until it signals readiness to generate.

**Rationale:** The LLM knows what information it needs better than a deterministic heuristic. Fulfillment via Temporal activities provides durability, retries, and observability for each analysis step. A configurable round limit bounds token spend. The exploration results feed into the generation prompt, keeping the exploration and generation phases cleanly separated.

## D49: Progressive Disclosure for Context Assembly

> **Amended by D96** — progressive disclosure stands; the on-demand exploration it relies on is now budget-capped and deduplicated.

**Decision:** By default, only target file contents and the repo map are assembled upfront. Dependency file contents (direct imports at priority 3) and transitive symbol signatures (priority 4) are omitted unless `--include-deps` is passed. The `discover_context()` function accepts an `include_dependencies` parameter (default `False`), and the `ContextConfig` model exposes this as `include_dependencies`.

**Rationale:** Dumping all auto-discovered dependency code into the system prompt overwhelms the model. For a simple task like "add a docstring to main()" targeting `cli.py`, the upfront approach produced a 161K-character prompt where 69% was dependency code the model did not need. This caused the model to return empty structured output instead of proper `LLMResponse` tool calls. The planner already follows the lean pattern (task + repo map only, no dependency dumps). Phase 7's exploration providers (`read_file`, `symbol_list`, `discover_context`) let the model pull dependencies on demand when it actually needs them. The `--include-deps` flag restores the old behavior for tasks that benefit from upfront dependency context.

## D50: Diff-Based Output Over Full File Replacement

**Decision:** The LLM produces diffs (search/replace blocks) rather than complete file contents. The `write_output` activity applies diffs to existing files instead of overwriting them. New files still use full content.

**Rationale:** Full file replacement has two compounding problems. First, the LLM must reproduce every line of an existing file to change a few — a 370-line file modified with a 10-line addition requires outputting all 380 lines, wasting output tokens and inviting errors. Second, and more critically, if the LLM doesn't receive the full file content (as happened in planned mode's step-level execution, which assembled only 1333 input tokens for a 370-line target file), it writes the file from scratch, silently destroying all existing code. Diff-based output eliminates both problems: the LLM specifies only what changes, and the system applies those changes to the existing file. This is the standard approach used by Claude Code, Aider, and other production AI coding tools.

## D51: Error Feedback in Retry Context

**Decision:** Include validation errors from the previous attempt in the retry prompt as a dedicated section, with optional AST-derived code context around error locations.

**Rationale:** Blind retries waste tokens repeating the same mistakes. Both Aider and Claude Code feed error output back to the LLM. The error section is placed before Output Requirements to ensure the LLM sees it before generating. AST-based context enrichment (showing the enclosing function around an error line) helps the LLM understand errors without requiring it to re-read the entire file. Test failure output is included verbatim since it typically already contains sufficient context.

## D52: Backward-Compatible Retry Fields

**Decision:** All retry-related fields (`prior_errors`, `attempt`, `max_attempts`) use defaults (`[]`, `1`, `2`), so existing serialized payloads and callers work unchanged.

**Rationale:** Temporal workflows may have in-flight executions when this change deploys. Default values ensure old payloads deserialize correctly. The first attempt always has `prior_errors=[]`, so the prompt is unchanged for non-retry calls.

## D53: Stable-First Prompt Ordering

**Decision:** Reorder prompt sections so the most stable content (role, output requirements, repo map) comes before volatile content (target file contents, exploration results, retry errors).

**Rationale:** Anthropic's prompt caching computes cache keys cumulatively — the hash for each block depends on all preceding content. Changes at any point invalidate that point and everything after it. By placing stable content first, the longest possible prefix remains cached across retries, exploration rounds, and (partially) across steps. This is the same pattern Aider and Claude Code use.

## D54: Automatic Cache Control via pydantic-ai

> **Superseded by D75** — pydantic-ai was removed; prompt caching is now manual `cache_control` on Anthropic SDK messages (`llm_providers/anthropic.py`).

**Decision:** Use pydantic-ai's Anthropic model settings to enable prompt caching rather than manually constructing Anthropic API messages.

**Rationale:** pydantic-ai abstracts the Anthropic API. Bypassing it to inject `cache_control` headers would couple Forge to Anthropic's wire format and break the model abstraction. If pydantic-ai's automatic placement is suboptimal, manual breakpoints can be added as a refinement.

## D55: Fallback Chain Over Single Strategy

**Decision:** Use an ordered fallback chain (exact → whitespace → indentation → fuzzy) rather than jumping directly to fuzzy matching for all edits.

**Rationale:** Exact matching should remain the fast path — it's O(n) and unambiguous. Fuzzy matching is O(n*m) and introduces a confidence threshold. The fallback chain preserves the performance and correctness guarantees of exact matching for the common case while recovering gracefully when minor discrepancies occur. Each level is more expensive and less certain than the previous, so trying them in order minimizes cost and maximizes confidence. Logging which level matched enables monitoring match quality degradation over time.

## D56: Similarity Threshold at 0.6

**Decision:** Default fuzzy matching threshold is 0.6 (configurable).

**Rationale:** Aider uses 0.6 as its default and reports good results — it catches most whitespace and minor content differences while avoiding false matches. A threshold below 0.5 risks matching unrelated code blocks. The threshold is configurable per-task if needed, but the default should be conservative enough to avoid incorrect matches.

## D57: Uniqueness Required at All Levels

**Decision:** Even fuzzy matching requires a unique best match. If two blocks score within 0.05 of each other above the threshold, the edit fails as ambiguous.

**Rationale:** A non-unique match means the system cannot confidently determine which code block the LLM intended to modify. Applying the edit to the wrong block would silently corrupt the file — worse than failing and retrying. The 0.05 gap requirement ensures the best match is clearly distinguishable from alternatives.

## D58: Capability Tiers Over Direct Model Names

> **Amended by D94** — tiers stand; the forge and pbook copies of the mapping had drifted, so the registry is now single-sourced in `sax_platform.llm.tiers` with pins live-verified at implementation time (see D94's 2026-07-16 note: sonnet-5/opus-4-8/haiku-4-5).

**Decision:** Route LLM calls via abstract capability tiers (REASONING, GENERATION, SUMMARIZATION, CLASSIFICATION) rather than passing concrete model names through the system.

**Rationale:** This follows D10 from the design document. Abstract tiers decouple the "what capability is needed" question from the "which model provides it" question. When a cheaper model improves enough to handle GENERATION tasks, a single config change upgrades the entire system. When a new provider is added, it slots into the tier mapping without changing any workflow code. The planner specifies capability requirements, not provider-specific model IDs.

## D59: Planner Gets Premium Model

**Decision:** Default the planner to the REASONING tier (Opus-class model).

**Rationale:** D11 states "Planning is the hard part" and "invest the most expensive models in planning." Plan quality bounds everything downstream — a better decomposition reduces conflicts, improves context_files accuracy, and produces fewer retries. The planner is called once per task, so the incremental cost is bounded. Moving from Sonnet to Opus for planning is the single highest-value model routing change.

## D60: Backward-Compatible Defaults

**Decision:** All `ModelConfig` fields have defaults, and `ForgeTaskInput.model_config_` defaults to `ModelConfig()`. Existing callers and serialized payloads work unchanged.

**Rationale:** Temporal workflows may have in-flight executions when this change deploys. Default values ensure old payloads deserialize correctly. The field alias avoids collision with Pydantic's reserved `model_config` attribute.

## D61: Thinking for Planning Only

**Decision:** Enable extended thinking for planner calls only, not for code generation or exploration.

**Rationale:** Planning is the highest-leverage use of extended thinking. The planner must reason about task decomposition, dependencies, and ordering — a complex multi-step reasoning task where thinking mode shows the most improvement. Code generation benefits less: the LLM already sees the target file contents and context, and produces edits in a relatively straightforward way. Exploration is classification (what context to request), which thinking mode can actually slow down. Enabling thinking selectively keeps costs bounded while maximizing quality impact.

## D62: Adaptive Thinking for Opus, Budget for Sonnet

> **Superseded by D94** — `budget_tokens` is deprecated on the 4.6 model generation; thinking migrates to adaptive with an explicit `effort` parameter for all tiers. (Interim state: `build_thinking_param` in `llm_client.py` returns `{'type': 'enabled', 'budget_tokens': ...}` for both Opus and Sonnet.) The selective-thinking intent (D61) holds.

**Decision:** Use adaptive thinking (`{'type': 'adaptive'}`) for Opus 4.6+ and budget-based thinking (`{'type': 'enabled', 'budget_tokens': N}`) for Sonnet.

**Rationale:** Opus 4.6 supports adaptive thinking where the model dynamically decides how much to think based on problem complexity. This is more efficient than a fixed budget — simple tasks get less thinking, complex tasks get more. Sonnet requires explicit budget-based thinking. The implementation detects the model and applies the appropriate configuration, so upgrading the planner model (Phase 11) automatically gets the right thinking mode.

## D63: Silent Degradation for Non-Anthropic Models

> **Note** — the rationale references pydantic-ai (removed per D75); the provider abstraction is now `llm_providers/`. The silent-degradation decision is unchanged.

**Decision:** Thinking configuration is silently ignored for non-Anthropic models (no error, no warning).

**Rationale:** Forge's model abstraction (via pydantic-ai) supports multiple providers. If the planner is configured to use an OpenAI model, thinking configuration simply doesn't apply. This matches D54's approach to caching — provider-specific features degrade gracefully.

## D64: Tree-Sitter Over Language-Specific Parsers

> **Not yet in effect** — Phase 13 is deferred to Release 2; `code_intel/parser.py` still uses Python `ast` (D30 remains the live backend). Tree-sitter is not implemented.

**Decision:** Use tree-sitter as the universal parsing backend for all languages, replacing Python's `ast` for Python and providing new support for other languages.

**Rationale:** D30 deferred tree-sitter because Phase 4 targeted Python only and `ast` was simpler. Phase 13 extends to multiple languages where `ast` is not an option. Rather than maintaining two parsing backends (ast for Python, tree-sitter for everything else), a single tree-sitter backend reduces maintenance and ensures consistent behavior across languages. tree-sitter's error-tolerant parsing also handles malformed code that `ast.parse()` rejects.

## D65: Tag Query Pattern (Following Aider)

**Decision:** Use language-specific `.scm` tag query files to define which AST nodes represent definitions, following Aider's proven pattern.

**Rationale:** Aider has battle-tested tag queries for 20+ languages. The pattern separates language-specific knowledge (what constitutes a "function definition" in Go vs TypeScript) from the extraction logic (walk the tree, extract matching nodes, format signatures). Adding a new language requires only writing a `.scm` file, not modifying Python code.

## D66: Stable Output Interface

**Decision:** Retain the existing `SymbolSummary` and `ExtractedSymbol` output models. Only the extraction backend changes.

**Rationale:** The output interface is consumed by repo map generation, budget packing, and context assembly. Changing the interface would cascade into many modules. The existing models are language-agnostic — `SymbolKind` (function, class, type_alias, constant) covers the common definition types across languages. Language-specific refinements (e.g., Go interfaces, Rust traits) map to the closest existing kind.

## D67: Graceful Degradation for Unsupported Languages

**Decision:** Files with unrecognized extensions produce an empty `SymbolSummary` (path only, no symbols). No error.

**Rationale:** Multi-language codebases often include configuration files, data files, or files in niche languages. The system should not fail on encountering them. File-path-only entries in the repo map still provide structural orientation. New languages can be added incrementally by writing a tag query file.

## D68: CLI Test Output Stream Assertions

**Decision:** CLI tests use `result.stdout` for structured data assertions (JSON parsing), `result.stderr` for error/warning message assertions, and `result.output` for general "user sees this" assertions where the stream doesn't matter.

**Rationale:** Click 8.2+ provides separate `result.stdout` and `result.stderr` properties alongside the mixed `result.output`. Using `result.stdout` for JSON-parsing tests ensures they cannot be broken by warnings or errors written to stderr via `click.echo(..., err=True)`. Using `result.stderr` for error assertions verifies messages go to the correct stream. This makes output separation robust by construction rather than relying on print ordering. The CLI's use of `click.echo()` for stdout and `click.echo(..., err=True)` for stderr follows standard Unix convention.

## D69: Recursive Fan-Out With Depth Budget

**Decision:** `ForgeSubTaskWorkflow` can recursively fan out into child workflows when nested `sub_tasks` are present and `depth < max_depth`. A configurable `max_fan_out_depth` (default 1) bounds recursion. This supersedes D29's restriction of single-level fan-out.

**Rationale:** Single-level fan-out (Phase 3) is proven stable. Some decomposition patterns naturally require hierarchy — e.g. a sub-task for "implement all API endpoints" that itself decomposes into independent endpoint sub-tasks. The depth budget (D17) prevents unbounded recursion. Default `max_fan_out_depth=1` preserves existing behavior; users opt in to recursive fan-out with `--max-fan-out-depth N`. Child workflow timeouts scale with remaining depth to allow orchestration overhead at each nesting level.

## D70: Plan-Level Sanity Check With Step Interval Trigger

**Decision:** Opt-in sanity check runs after every N completed steps during planned execution. Uses REASONING tier with extended thinking. Three verdicts: continue, revise (replace remaining steps), abort.

**Rationale:** Plans can become stale as work reveals new information (D19). Periodic re-evaluation allows self-correction without waiting for failure. Step-interval trigger is simple and predictable. Revision replaces only remaining steps, preserving committed work. Disabled by default (interval=0) to avoid overhead for simple tasks.

## D71: LLM-Based Fan-Out Conflict Resolution

**Decision:** Replace D27 terminal error with REASONING-tier LLM resolution when multiple sub-tasks produce the same file. If the merged result fails validation, escalate to FAILURE_TERMINAL with a detailed conflict report. Supersedes D27.

**Rationale:** File conflicts between sub-tasks are not always planning errors — legitimate parallel work can produce overlapping changes to the same file (e.g., two sub-tasks adding different functions to a shared module). LLM-based resolution preserves the intent of all sub-tasks while keeping the workflow alive. The original D27 terminal error remains available via `--no-resolve-conflicts` for cases where conflicts should surface as planning errors.

## D72: Conflict Resolution as Universal Workflow Step

**Decision:** Conflict resolution follows the same construct-send-receive-serialize-transition pattern as all other LLM calls. Uses a specialized output type (`ConflictResolutionResponse`) but reuses the agent infrastructure, thinking settings, and store persistence patterns.

**Rationale:** Consistency with the universal workflow step (D2) reduces cognitive overhead and ensures conflict resolution benefits from the same observability, caching, and thinking infrastructure as other LLM calls.

## D73: REASONING Tier for Conflict Resolution

**Decision:** Always use REASONING tier (per D11 model routing) for conflict resolution. Merging conflicting code requires understanding the intent of multiple sub-tasks and producing correct combined output.

**Rationale:** Conflict resolution is a high-stakes operation — an incorrect merge can silently break functionality. The REASONING tier provides the best chance of producing correct merged output, and the cost is justified since conflicts are infrequent.

## D74: Parallel Task Execution Deferred

**Decision:** Parallel task execution with optimistic concurrency (Phase B) is deferred to a future phase. Fan-out conflict resolution (Phase A) proves the conflict resolution primitive first.

**Rationale:** Fan-out conflicts are simpler — competing file versions are already in memory, and the workflow engine handles orchestration. Parallel task execution adds git merge conflict detection, `depends_on` scheduling, and concurrent step management. Building Phase A first validates the LLM resolution approach before adding that complexity.

## D75: Remove pydantic-ai, Use Anthropic SDK + Plain Pydantic

> **Mechanism superseded by D90** (implemented 2026-07-17, T3.5) — forced tool use as the structured-output vehicle is retired in favor of provider structured outputs (`messages.parse` / `output_config.format`); the goal (plain Pydantic in, validated models out, direct SDK access) stands.

**Decision:** Remove the pydantic-ai dependency. Replace `pydantic_ai.Agent` with direct Anthropic SDK calls (`client.messages.create`) for synchronous LLM calls and `client.messages.batches.create` for batch calls. Use plain Pydantic models for structured output via tool definitions (`Model.model_json_schema()`) and response validation (`Model.model_validate_json()`).

**Rationale:** pydantic-ai bundles request construction, API call, and response parsing into a single `agent.run()` call. Batch mode requires splitting this into submit (construct + send) and resume (receive + parse), which pydantic-ai does not support. Beyond the batch requirement, Forge does not use pydantic-ai's main features (dependency injection, conversation management, tool orchestration) — Temporal provides the workflow orchestration and retry logic. pydantic-ai adds a layer of abstraction over the Anthropic SDK that provides no value and prevents direct access to SDK features like batch submission. Plain Pydantic provides the same structured output capability (schema generation, validation) without the wrapper.

## D76: Batch Mode as Default Execution Path

> **Current truth — bounded by D91, not eroded by it.** The batch-first default rests on the per-token economics of an unattended orchestrator — 50% off every token regardless of volume — not on realized call volume; pbook's sync-ingestion exception (D91, reversal R2) is explicitly scoped to pbook and does not touch forge's case, which never rested on call volume.

**Decision:** All LLM calls use the Anthropic Message Batches API by default. Synchronous execution via the Messages API is available via `--sync` flag.

**Rationale:** Batch mode provides a 50% cost reduction on all token usage. For a system that processes many LLM calls per task (planner, exploration rounds, generation, validation), this halves the marginal cost of every operation. The latency tradeoff (polling interval vs. immediate response) is acceptable for an automated system that does not require interactive response times. The `--sync` flag provides an escape hatch for time-sensitive operations or Batch API outages.

## D77: Signal-Based Wait Over Terminate-and-Restart

> **Superseded by D88** — the waiting workflow now polls for its own batch result via a timer loop (reversal R1); the signal apparatus is deleted. The rejection of terminate-and-restart stands.

**Decision:** Workflows wait for batch results via Temporal signals (`workflow.wait_condition`), keeping the workflow alive and all state in Temporal's durable execution. The alternative — terminating the workflow after submission and starting a new one when results arrive — was rejected.

**Rationale:** Temporal's durable execution model is designed for exactly this pattern: a workflow that does work, waits for an external event, then continues. Signal-based waiting preserves all workflow state (plan steps, retry counts, worktree paths, exploration context) without serializing it to an external database. If the worker crashes, Temporal replays the workflow history and resumes waiting. The terminate-and-restart alternative would require serializing the full continuation context to a batch job database, reconstructing it in a new workflow, and managing the handoff — duplicating what Temporal already provides.

## D78: Temporal Search Attributes for Batch Result Routing

> **Superseded by D88** — with per-workflow timer-loop polling there is no result routing at all: the requester is the recipient. (It had already been superseded by implementation: results were routed via the `workflow_id` stored in the `batch_jobs` table, not a `forge_batch_id` search attribute.)

**Decision:** Workflows set a custom search attribute (`forge_batch_id`) when waiting for a batch result. The batch poller queries Temporal's visibility API to find workflows waiting for a specific batch, then sends signals directly.

**Rationale:** Search attributes let the poller route results to workflows without maintaining a separate routing table. Temporal's visibility API supports efficient queries by indexed attributes. This eliminates the batch jobs table as a coordination mechanism — it becomes purely an audit log. For Release 1 (single-request batches), `forge_batch_id` uniquely identifies both the batch and the waiting workflow. Release 2 (multi-request batches) will add `forge_batch_request_id` for per-request routing within a batch.

## D79: Single-Request Batches for Release 1

> **Current truth — load-bearing for D88.** Single-request batches remain the shipped shape. "One request = one batch = one waiter" is exactly what makes a shared poller amortize zero provider calls, so D88 replaces the poller with per-workflow timer-loop polling at no throughput cost; multi-request batching stays deferred to Release 2.

**Decision:** Each LLM call is submitted as its own single-request batch. Multi-request batching (grouping calls into a single batch) is deferred to Release 2.

**Rationale:** Single-request batches are the simplest implementation: one batch per LLM call, one result per batch, one-to-one mapping between batch_id and workflow. This avoids the complexity of accumulation windows, batch formation strategies, and per-request routing within a batch. The 50% cost savings apply regardless of batch size. Multi-request batching adds throughput optimization but not cost optimization.

## D80: Batch Jobs Table as Audit Log

> **Restored to truth by D88** — under timer-loop polling the table carries no coordination role; it is the forge-internal audit/spend ledger this entry intended. (It had been partially stale: with D78's search-attribute routing unimplemented, the table supplied the `workflow_id` used to route batch-result signals.)
>
> **As-shipped 2026-07-20 (T4.1; full record in D100).** The reduction was behavioral, not structural — no migration. Write points are submit (`PersistBatchSubmission`) and terminal outcome (`PersistBatchOutcome`, written by the waiter, cross-queue by ocr); `update_batch_status` is monotonic (WHERE-guarded on the sole non-terminal `submitted`, error-preserving); statuses are `submitted → ended | failed | expired | missing` with `processing` a read-only legacy member; `workflow_id` survives as audit provenance. The "spend" half stays aspirational — no token/model columns exist; spend columns were considered and deferred (a candidate future amendment).

**Decision:** The `batch_jobs` SQLite table records all batch submissions and outcomes for observability and anomaly detection. It is not used for coordination — all coordination uses Temporal signals and search attributes.

**Rationale:** Consistent with D39 (SQLite store as observability layer) and D42 (best-effort store writes). The table provides a persistent record of batch lifecycle events for debugging, cost analysis, and anomaly detection (missing jobs, status regressions). Separating the audit function from coordination prevents the store from becoming a single point of failure.

## D81: Temporal Schedules for Batch Polling and Knowledge Extraction

> **Superseded** — the batch poller Schedule is deleted by D88 (whose timer loop replaces it; note the documented 60s default had in any case drifted from the implemented 600s), and the knowledge-extraction Schedule dies with the playbooks subsystem (D92).

**Decision:** Use Temporal Schedules for the batch poller (configurable interval, default 60s) and for knowledge extraction (configurable interval, default 4 hours). These replace the need for custom cron jobs or polling loops.

**Rationale:** Temporal Schedules provide durable, managed scheduling with visibility, pause/resume, and automatic retry. The batch poller must run reliably regardless of worker restarts — a Schedule guarantees this. Knowledge extraction (currently manual CLI invocation) is a natural fit for periodic scheduling: check for unextracted runs and process them. Using Temporal's built-in scheduling avoids duplicating functionality.

## D82: All LLM Call Sites Through Batch

> **Note** — reaffirmed by D86/D88; the rationale's 60s poll interval is stale — the timer loop defaults to 300s with a 60s override floor (D88 as amended 2026-08-04; the shipped values were 600s default / 300s floor).

**Decision:** All five LLM call sites (generation, planner, exploration, sanity check, conflict resolution) go through the batch path by default. No call site is exempted for Release 1.

**Rationale:** Consistency simplifies the implementation — one code path for all LLM calls, switchable between batch and sync via a single flag. The latency cost for sequential call sites (exploration rounds, planner) is bounded by the poll interval (default 60s per round). For a 10-round exploration at 60s polling, the worst case adds ~10 minutes — acceptable for an automated system saving 50% on token costs. Release 2 can introduce per-call routing for latency-sensitive call sites if needed.

## D83: Decompose Phase 14 into Sub-Phases (14a/14b/14c)

**Decision:** Split Phase 14 (batch processing) into three independently deliverable sub-phases rather than implementing it as a single phase.

**Rationale:** Phase 14 touches models, activities, workflows, scheduling, and CLI — too many concerns for a single deliverable. Decomposing into sub-phases provides incremental testability and reduces risk:

- **Phase 14a — Batch infrastructure**: Data models, `batch_jobs` audit table, `submit_batch_request` activity, `parse_llm_response` activities. No workflow changes. Everything testable in isolation.
- **Phase 14b — Workflow batch integration**: Signal handler, `_call_llm` helper, `forge_batch_id` search attribute, `--sync` flag, wire up all 5 call sites. Defaults to sync mode until the poller exists.
- **Phase 14c — Batch poller + scheduling**: `poll_batch_results` activity, `BatchPollerWorkflow`, Temporal Schedule registration, anomaly detection, knowledge extraction schedule migration, flip default to batch mode.

Each sub-phase is independently committable with all tests passing. 14a is pure plumbing with no behavior change. 14b adds workflow wiring but defaults to sync. 14c completes the loop and enables batch as default.

## D84: No Speculation — Ask First, Then Investigate

**Decision:** When encountering unexpected behavior (test failures, hangs, errors), do not speculate about the cause. Ask the user first. If the user doesn't know, offer to investigate.

**Rationale:** Speculative explanations presented as fact erode trust. A wrong guess wastes time and can send debugging down the wrong path. Asking the user is cheap and often yields the answer immediately (e.g., "the Temporal server is already running"). If the user doesn't know either, a concrete offer to investigate sets the right expectation and leads to an evidence-based answer.

## D85: File-Based Application Logging at XDG State Directory

**Decision:** Application logs are written to files under `$XDG_STATE_HOME/forge/` (defaulting to `~/.local/state/forge/`). Console output controlled by `-v` flags remains for interactive use, but the canonical log destination is the filesystem.

**Rationale:** Console-only logging is ephemeral — once the terminal scrolls or the session ends, the output is gone. File-based logging enables post-hoc debugging, support triage, and correlation across Temporal activities and workflows. The XDG Base Directory Specification designates `$XDG_STATE_HOME` for persistent state data such as logs, which keeps them separate from configuration (`$XDG_CONFIG_HOME`) and cached data (`$XDG_CACHE_HOME`).

## D86: Merged Architecture Redesign Plan Approved

**Decision:** The merged platform architecture redesign plan — produced by an adversarial cross-review of two independently written plans (Plan A, the 10-dimension forge platform review; Plan B, the pbook design docs of 2026-06-09/10) — is approved as of 2026-06-10, including its ten conflict adjudications (batch transport, library topology, structured outputs, pbook ingestion transport, forge knowledge consumption, ocr batch waiting, monorepo mechanics, Python version, pbook migration sequencing, Supabase posture) and the two owner-decision reversals: R1, the signal-based batch SPI is replaced by per-workflow timer-loop polling (D88), and R2, pbook ingestion runs sync rather than batch (D91). The consolidated review — findings with file:line evidence, the adjudication table, and rejected-idea dispositions — lives at [docs/reviews/2026-06-architecture-review.md](reviews/2026-06-architecture-review.md); the 47-task migration list is [development-plans/archive/HANDOFF-architecture-review-2026-06-10-tasks.md](../development-plans/archive/HANDOFF-architecture-review-2026-06-10-tasks.md).

**Rationale:** The two plans converged independently on ten points (monorepo, singleton and registry elimination, dead provider-copy deletion, ingestion inversion to pbook, playbook supersession, deterministic idempotency, status-machine lifecycle, one tier registry, namespaced tags, rejection of speculative hardening) and genuinely collided only on batch transport and library topology. A final adversarial cross-review — four fact-check panels plus each plan attacked from the other's perspective — adjudicated every conflict on verified evidence (API capabilities, Temporal history arithmetic, measured volumes, wheel availability) rather than preference. D87–D97 record the individual decisions; this entry records the umbrella approval and scope: repo `sax`, one platform library, apps forge/ocr/pbook, eight migration phases.

## D87: Monorepo `sax` via uv Workspace

> **Amended by D98** — no new `sax` repo: forge itself is the monorepo, absorbing siblings incrementally (pbook → `apps/pbook` first). The substance stands (uv workspace, one root lock, filter-repo full-history import, pinned-tag uvx rule for the pbook skill, gated 3.14 bump); the open "work-queue home" question dissolves because forge — and `development-plans/` with it — survives as the root.

**Decision:** Collapse the five repos (forge, forge-contracts, ocr, sax-llm, pbook) into a single uv-workspace monorepo named `sax`: `libs/sax-platform` plus `apps/{forge,ocr,pbook}`, one `uv.lock`, and one `.python-version` pinned to Python 3.14 with the standard GIL (not 3.14t). History is imported with git-filter-repo, preserving full history; old repos are archived with pointer READMEs. Root CI gates every package on ruff, strict mypy, pytest at 85% coverage, and import-linter. The import DAG is enforced: apps import libs only and never other apps; libs never import apps; `sax_platform.contracts` may not import SDKs or shell siblings.

**Rationale:** Cross-repo editable-source skew (tag-vs-editable `uv.sources` drift) was a recurring failure mode, and the SPI boundary the multi-repo layout protected is gone (D89). git-filter-repo wins over a shallow subtree because uvx caches the bare repo and tool environments, and all five repos total ~8.7MB of history — subtree's clone savings are immaterial while filter-repo preserves blame and `git log --follow`. Python 3.14 standard GIL is verified viable: temporalio (abi3), psycopg-binary (cp314 including macOS arm64), pgvector, pymupdf, grimp, anthropic, and openai all install on CPython 3.14 today; free-threaded wheels are incomplete, so 3.14t is out. The pbook skill's uvx ref is pinned to a tag (`@vX.Y#subdirectory=apps/pbook`) because an unpinned branch ref re-resolves and can break mid-flight.

## D88: Per-Workflow Timer-Loop Batch Polling (Reversal R1)

> **Amended by D100** — records Phase 4 as shipped: the timer loop is the shared `sax_platform.temporal.polling` primitive (replay-proven), forge's transport is anthropic-only, ocr's cadence is a `BackoffSchedule` (300s → ×2 → 1800s cap, 10% jitter) that supersedes the "default 300–600s" language below, `MistralOcr.poll_batch` was split into status/fetch primitives, and a derived timeout tree closes the wait budget.
>
> **Amended 2026-08-04 (owner re-tune)** — the poll parameters below are re-tuned, not redesigned: default 600s → **300s**, override floor 300s → **60s** (`--batch-poll-interval` / `batch_poll_interval_seconds ge=60`; the loop's `max()` clamp keeps the defense-in-depth structure). The event-budget arithmetic in the rationale holds at the new floor only for deliberate short-interval runs (a 25h wait at 60s would be ≈16.5k events, still under the history limit but no longer 3% of it); the default-path arithmetic is unchanged at 300s. Committed replay histories embed their own intervals and passed unregenerated.

**Decision:** Workflows waiting on batch results poll for themselves: a `submit` activity (request body from the platform builder, workflow-minted `workflow.uuid4()` custom_id for submit-retry idempotency) → a loop of `await workflow.sleep(poll_interval)` plus a thin `batch_status` activity (default 300–600s, configurable, never below 300s) → a `fetch_results` activity that downloads, validates against the call site's output class, and returns a claim-check shape (inline ≤256KB, S3 pointer beyond). The shared `BatchPollerWorkflow` and its Temporal Schedule, `BATCH_RESULT_SIGNAL`, all signal handlers and correlation dicts, and the cross-workflow `BatchResult` envelope are deleted; ocr likewise polls its own Mistral batches via `MistralOcr`, removing the last cross-workflow signal platform-wide (Mistral chat support is deleted — verified to have zero production users). The `batch_jobs` table survives as a forge-internal audit/spend ledger only. This is owner reversal R1; it supersedes D77 and D78.

**Rationale:** Under D79 (one request = one batch = one waiter), a shared poller amortizes zero provider calls — it is pure coordination complexity. The verified arithmetic: a poll iteration costs ~11 Temporal history events, so a 25-hour wait at 600s is ≈1,650 events, about 3% of the 51.2k history limit; the worst plausible case (~30 concurrent waits at 300s over 6h) is ≈24k — safe, with continue-as-new as the documented escape if wait counts grow. Polling cadence equals the old poller's actual 600s interval, so latency is unchanged, and the shared Batches-API request budget is trivial at this scale (100 waiters at 600s = 10 RPM against Tier 1's 50). Both verified critical bugs in the signal path — batch results consumed without `request_id` correlation, where a duplicate or stale signal becomes the wrong LLM call's result, and the poller abandoning paid results (transient delivery failure marked terminal FAILED; >24h marked MISSING with no signal, stranding the waiter for 25h) — become unconstructible, because the requester is the recipient. This restores D80 to its audit-only truth and corrects D81: the poller Schedule is deleted, and D81's documented 60s default had in any case drifted from the implemented 600s. Accepted, documented tradeoff: a dead waiter orphans its paid batch; a reconciliation sweep is deferred, and the symptom is a slightly higher invoice, not data loss.

## D89: One Platform Library, `sax_platform`

**Decision:** forge-contracts and sax-llm merge into a single `libs/sax-platform` package; both repo identities are retired. Boundary enforcement moves from repo separation to internal layering: `sax_platform.contracts` (wire models plus the knowledge read model) is a sandbox-light layer that import-linter forbids from importing SDKs or shell siblings; the shell modules (`llm/`, `embeddings/`, `temporal/`, `db/`, `config.py`, `logging.py`) sit above it. File-scoped `imports_passed_through` and empty `__init__`s keep the contracts layer importable inside the Temporal workflow sandbox.

**Rationale:** With the signal SPI dead (D88), forge-contracts had no second party left: pbook imports none of it, and ocr needs only generic plumbing (~390 of its 641 lines). The two-library split existed to serve a boundary that no longer exists, and its remaining artifacts were duplicate-plus-drift costs (the ImageBlob/ExtractedImage copy with its drift test). import-linter verifiably enforces layering within one package — containers plus a forbidden-externals contract in CI — which is stronger than what the repo split actually provided: forge-contracts' isolation was already only module-level discipline (boto3 was a hard dependency, lazily imported).

## D90: Structured Outputs Everywhere; Forced Tool Use Retired

> **Implemented 2026-07-17 (T3.5).** Forced tool use retired platform-wide; forge and pbook run on `sax_platform.llm` structured outputs; both output-type registries replaced by frozen `OUTPUT_TYPES`; `libs/sax-llm` deleted.

**Decision:** All structured LLM output uses Anthropic structured outputs on both lanes: `client.messages.parse` on the sync lane (`complete[T]`/`complete_schema`/`complete_text` in `sax_platform.llm`) and `output_config.format` on the batch lane (a pure request-body builder plus submit/status/results helpers, with caller-side `model_validate` at the fetch activity). Forced tool use as a structured-output mechanism is retired platform-wide, and both string-keyed output-type registries (forge's and sax-llm's) are deleted in favor of frozen `OUTPUT_TYPES` mappings owned by composition roots (D93). This supersedes D75's mechanism while keeping its goal: plain Pydantic schemas in, validated Pydantic models out, direct SDK access.

**Rationale:** Verified: structured outputs are GA, work in the Message Batches API via `output_config.format`, compose with prompt caching (best-effort 30–98% hit rates in batches; use the 1h TTL), and are supported on the current model set. Forced tool use was a workaround from before structured outputs existed; it cost a tool-definition detour on every call and required string registries to recover the output class at parse time. With the provider enforcing the schema on both lanes, the registries' only job disappears — an explicit frozen mapping at each composition root is simpler, type-checkable, and survives the workflow sandbox. `messages.parse` is sync-only, which is why the platform library must own the batch lane explicitly rather than leaving each app to rebuild it.

## D91: pbook Ingestion Is Sync, Not Batch (Reversal R2)

**Decision:** pbook's `IngestWorkflow` makes its LLM calls (extraction at GENERATION tier, judging at CLASSIFICATION tier) as synchronous structured-output activities, not through the batch path. This is owner reversal R2, reversing the earlier mid-review position that pbook would drive LLM calls through the batch SPI. Explicit boundary: this volume exception does not extend to forge. D76's batch-first default stands on the per-token economics of an unattended orchestrator — 50% off every token regardless of volume — not on realized volume.

**Rationale:** Measured volume is ~102 ingestable sessions over ~27 days, roughly 110 sessions/month; batching would save approximately $2–5/month while adding two batch round-trips of up to 24h each to a freshness-sensitive loop. With D88 there is no signal SPI to consume anyway. Both lanes share the platform request-body builder, so flipping pbook to batch later is a localized change if volume ever justifies it. The boundary clause exists so the volume argument cannot erode forge's batch-first rationale: forge's case never rested on call volume, and a future "pbook is sync, why not forge" argument should find its answer here.

## D92: Forge Consumes pbook Knowledge via the `knowledge.approved_entries` View

**Decision:** pbook publishes a read-only SQL view, `knowledge.approved_entries`, exposing the non-vector columns plus the `search_tsv` generated tsvector; `sax_platform.contracts.knowledge` holds the read-only Table definition, a frozen `KnowledgeEntry` model, and the query helper. Forge's `assemble_context` retrieves knowledge with one deterministic SQL read — lexical rank (`websearch_to_tsquery` + `ts_rank_cd`) UNION tag-overlap candidates — fused by one small pure scoring function with a capped tag boost (tags boost, never gate), sliced to the token budget, active entries only. No embeddings and no OpenAI dependency on forge's hot path. Forge's own playbooks subsystem — the `playbooks` table, extraction/manual/export workflows, CLI commands, and tag inferrers — is deleted; existing rows get a one-time JSON dump and manual triage via `pbook add`, with no blanket-approve migration. This supersedes D13 and D43–D47.

**Rationale:** The review confirmed the knowledge-loop disconnect: pbook knowledge never reached task execution, while forge's parallel playbook store was polluted by the re-extraction loop's duplicates — two stores, neither feeding the orchestrator well. The view is the only consumption path that is deterministic, dependency-light, and DAG-clean; a library or CLI path would recreate app-to-app coupling or put a uvx invocation on the context-assembly hot path. Exposing `search_tsv` fixes the recall hole in pure tag-gated retrieval — tag-gated candidates can never surface zero-tag entries — while the capped boost preserves D45's determinism principle. pbook's full hybrid retrieval (lexical + semantic + tags under RRF) remains its own surface for skill, CLI, and library consumers; forge takes the cheap deterministic slice. A pbook-side schema-sync test after every migration keeps the contract honest, and no blanket-approve migration runs because the playbook table's contents do not meet pbook's judged-entry bar.

## D93: Composition Roots Everywhere

> **Implemented 2026-07-18 (T3.6);** the sax-llm portion (its global caches, `_client`, and forked output-type registry) died with the package at T3.5. Composition roots are in place across forge, ocr, and pbook: frozen per-process `Settings` are the only keyed env readers (documented exceptions: XDG path-convention reads, the two `allowlist_env` subprocess passthroughs, click `envvar=` CLI options), activities are class-based with bound methods, and each process owns one DB engine + one SDK client; all nine module-global client/provider/engine seams are deleted. Deviation from the sketch below: `LlmActivities` carries no `output_types` param — T3.5's frozen `OUTPUT_TYPES` mappings left sync sites importing their pydantic types directly, so only `BatchActivities` has a lookup to inject. The last outstanding item — the workflow-test harness's globals and resets in `tests/test_workflows.py` — was closed by T5.5's `ScenarioState` rebuild (2026-07-27, `66b5ec2`): the file is deleted, per-test state is closure-bound via `tests/support/workflow_harness.py`, and zero module-level mutable containers remain (the spec's "30 globals and 11 resets" below were measured at deletion as 19 and 12).

**Decision:** Every process (forge worker and CLI, ocr worker, pbook worker and CLI) gets a composition root. A frozen pydantic-settings `Settings` class per process is the only place environment variables are read, failing fast at startup. Activities become class-based with bound methods — `StoreActivities(engine)`, `LlmActivities(llm, output_types)`, `BatchActivities(...)`, `ContextActivities(engine)` — which is Temporal's sanctioned dependency injection. Each process owns exactly one database engine. Module-level singletons (the global Temporal client and `set_temporal_client`, per-call engines, sax-llm's global caches and forked registry) and test-support reset functions (`dispose_store_engines`, the `_TRACER_PROVIDER_SET_ONCE` reset, the workflow-test harness's 30 globals and 11 resets) are deleted.

**Rationale:** The review found no composition root anywhere: 14+ point-of-use environment reads, a module-global Temporal client mutated by a setter, engines created per call, and the output-type registry forked three ways — with tests forced to monkeypatch globals and call reset functions to stay isolated. Class-based activities make dependencies explicit and injectable without service locators; frozen settings make configuration errors a startup failure instead of a mid-workflow surprise. This is the Functional Core / Imperative Shell discipline applied at process boundaries, and both plans arrived at it independently.

## D94: One Model-Tier Registry; Adaptive Thinking

> **Execution-time note (2026-07-16, T3.2)** — the `claude-sonnet-4-6` pin named below was itself a generation stale by implementation time, exactly as the 2026-07-08 amendment predicted. Re-verified against the live Models API: the registry lands with REASONING → `claude-opus-4-8`, GENERATION/SUMMARIZATION → `claude-sonnet-5`, CLASSIFICATION → `claude-haiku-4-5`. The coupling constraint is proven, not assumed: `budget_tokens` returns 400 on the new pins, and omitting `thinking` on them runs adaptive *by default*, so "thinking off" is transmitted as an explicit `{"type": "disabled"}`. Effort gains `xhigh`. The substance of the decision is unchanged.

**Decision:** A single tier registry, `sax_platform.llm.tiers` (CapabilityTier, ModelConfig, `resolve_model`), replaces the forge and pbook copies. The Sonnet pin becomes `claude-sonnet-4-6`, amending the stale mappings behind D10/D58: forge's `claude-sonnet-4-5-20250929` and pbook's worker default `claude-3-5-sonnet-20241022` (a retired model). Extended thinking migrates from budget-based configuration to adaptive thinking with an explicit `effort` parameter — `budget_tokens` is deprecated on the 4.6 model generation — superseding D62's mechanism while keeping D61's selective-thinking intent (planner-focused thinking).

**Rationale:** The tier abstraction (D10, D58) is reaffirmed — it exists precisely so a model upgrade is a registry edit, not a code sweep — but the review found the two copies of the mapping had already drifted (4-5 vs 4-6), proving the registry must be single-sourced in the platform library. The pins were verified against the live API: the current Sonnet is `claude-sonnet-4-6`, pbook's default is retired, and `budget_tokens` is deprecated on 4.6, where adaptive thinking with explicit effort is the supported configuration. Model pins move only on green paired-delta eval runs thereafter.

## D95: Pure Step-Logic Core; Transition Evaluation Inlined

**Decision:** Forge's `workflows.py` (1,861 LOC, with the step pipeline implemented three times and gather twice) becomes a package: thin `task.py`/`subtask.py` drivers; a single `run_step_attempts` (a `StepSpec` whose `mode` Literal maps to its policy triple via one pure table, with exploration as a per-attempt hook); a single `run_fan_out_gather(commit: bool)`; and a pure `step_logic.py` with zero temporalio imports holding `determine_transition` — inlined, with the `evaluate_transition` activity deleted, amending D3's "LLM call and transition evaluation are separate activities" clause — plus `failure_summary` and the result builders (a `failure_kind` Literal and LLMStats totals). Persist keys become `{workflow_id}:{run_id}:{role}:{occurrence}` with per-role counters. `SubTaskInput` gains `resolve_conflicts`/`thinking`/`model_routing` so nested fan-out stops silently dropping them; workflow classes end up with zero signal state (D88).

**Rationale:** Triplication had already produced real divergence — the nested fan-out path dropped three flags the top-level path honored. Transition evaluation is a pure decision over data already present in the workflow; running it as a Temporal activity bought independent retry and timeout control for logic that cannot fail for retryable reasons, while costing history events and a serialization round-trip per step. As a pure function it gets exhaustive decision-matrix unit tests instead. D3's core — Temporal for orchestration, the LLM call as an activity — is untouched.

## D96: Context Engine Corrections

**Decision:** Four amendments to the Phase 4/7 context decisions. (1) grimp runs in a subprocess with `PYTHONPATH={worktree}/{src_root}` so it analyzes the task worktree rather than the worker's installed package, with explicit degradation flags and a file-walk fallback replacing silent fallbacks (amends D31). (2) The fixed 4-characters-per-token constant is replaced by a calibrated chars-per-token estimator with explicit `effective_budget` arithmetic (amends D33). (3) The exploration loop gains a budget: mode-aware round caps (2–3 in batch mode, 10 in sync), per-round request caps, request deduplication, and a total-token cap (amends D48/D49). (4) Hardcoded `forge`/`src`/Python literals are replaced by a `ProjectDescriptor` threaded through context assembly, with `PROVIDER_SPECS` derived from each provider's params model. The fuzzy-edit fallback chain (D55–D57) is reaffirmed unchanged, with surfacing added: an `allow_fuzzy` knob and fuzzy applications made visible in `ValidationResult`.

**Rationale:** The grimp finding was a verified critical: import-graph context was computed against the worker's own installed forge package, so discovered context could be wrong for every task worktree. The remaining amendments fix verified majors — an unbounded exploration loop (no dedup, no cap, ten sequential round-trips with quadratic resend of accumulated results) and an uncalibrated token estimator silently mis-sizing budgets. None of the underlying decisions is reversed: import-graph discovery (D31), PageRank ranking (D32), progressive disclosure (D49), and fallback-chain editing (D55–D57) all stand; they are corrected or bounded, not replaced.

## D97: Speculative Hardening Rejected, with Dispositions

**Decision:** Five recurring hardening proposals are rejected with recorded dispositions rather than left open: no NewType/frozen-base model retrofit program; no BudgetLedger (run-level LLMStats aggregation on `TaskResult` provides spend visibility instead); no network-denial sandbox for model-influenced subprocesses (the verified safety kernel is the scrubbed environment allowlist at those seams, plus fuzzy-edit surfacing and the plan preflight gate); no retention/redaction layer over the observability store; no `ast.parse` pre-validation gate. No new escalation tables either — D9's halt-and-escalate policy stands as-is.

**Rationale:** Both plans' maintenance-cost bars independently rejected these: each adds a permanent surface (types to thread everywhere, a ledger to reconcile, a sandbox to maintain, a policy layer to administer) against a speculative failure mode with no observed instance, on a single-operator system whose merges are already human-gated (D7). Deterministic validation (D12) already runs ruff and tests, making an `ast.parse` gate redundant. Recording the rejections prevents re-litigating them from scratch at the next review; any can be revisited if its triggering condition materializes (multi-tenant operation, observed budget runaways, untrusted task sources).

## D98: Forge Is the Monorepo; Siblings Absorbed Incrementally

**Decision:** There is no new `sax` repo (amending D87). Forge itself becomes the monorepo: siblings are absorbed into it incrementally, with full history, via git-filter-repo subdirectory rewrites — pbook first into `apps/pbook` (T2.1 increment 1), then sax-llm and forge-contracts into `libs/`, and ocr into `apps/ocr` in later increments. D87's substance carries over unchanged: one root `uv.lock` (uv workspace), filter-repo over subtree, the pinned-tag uvx rule for the pbook skill, and the Python 3.14 bump gated on a fresh wheel-matrix check. Absorbed repos are archived with pointer READMEs; their tags are imported renamed (pbook: `v*` → `pbook-v*`). Until an increment lands, the remaining siblings stay editable path sources declared once at the workspace root; workspace members declare no `[tool.uv.sources]` of their own.

**Rationale:** Phase 1's uniform editable path sources (T1.0) entangled the sibling locks — forge@phase-1 could not resolve against pbook@main — forcing the topology question ahead of Phase 2's original schedule. Absorbing into forge rather than cutting over to a fresh `sax` repo turns one five-repo cutover into small increments, each a normal reviewable branch on an existing repo with a trivial abort path, and dissolves D87's open "work-queue home" question (forge and `development-plans/` survive as the root). Two findings shaped increment 1. **Finding A:** the documented end-state skill invocation (`uvx --from git+…forge.git@<tag>#subdirectory=apps/pbook pbook …`) cannot resolve until the sax-llm increment lands — a fresh uvx clone of forge has no `../sax-llm` sibling to satisfy the root's editable path source — so the skill pins the interim form `git+https://github.com/stevegsax/pbook.git@v0.2.1` (archived repos stay fetchable), satisfying T2.1's pinned-tag criterion until the subdirectory form activates. **No active users:** pbook's workspace-readiness (drop its `[tool.uv.sources]` and `uv.lock`, bump to 0.2.2, docs truth pass) landed as prep commits on pbook main before the import, so the imported tree needs no post-merge edits — at the accepted cost that standalone pbook no longer resolves at tip (tags v0.1.0–v0.2.1 predate the prep and still resolve).

## D99: EC2 Retired; Local-First Deployment on an Always-On Desktop

> **Amended by D102** — the "application stores stay managed (Supabase Postgres for forge/pbook state)" clause is superseded: the application store of record moves onto the local `forge-postgres` podman instance (separate `forge` and `pbook` databases beside Temporal's), with a nightly `pg_dump` → S3 for offsite durability and Supabase retired/frozen. D99's Temporal-local decision and its tick-latency rationale stand unchanged — they concern Temporal history ticks, not the app store's low-rate business writes; S3 blob storage is unchanged.
>
> **Amended by D103** — "host `uv run` processes" stands, but *which checkout* they run is no longer the operator's live working tree: production runs a pinned, detached git worktree at `$HOME/repos-sax/forge-prod`, deployed only by `deploy/prod-deploy.sh <ref>`, and the workers refuse to start on a dirty or unverifiable checkout (exit 78). D99 said nothing about the deploy unit because there was only one tree; that omission made an uncommitted edit deployable, which is what D103 closes.
>
> **Amended by D104** — the local rootless-podman stack this entry established (`deploy/local-stack/`) is deleted, along with the `forge-stack` launchd agent that brought it up at login. Temporal now comes from the shared per-environment `sax-temporal` servers and Postgres from the shared per-environment `sax-datastores` instances, each owned by its own repo and booting itself; forge starts no infrastructure and ships no compose file. D99's substance is untouched — local-first on the always-on desktop, loopback only, no remote access, workers as launchd host processes — what changed is who owns the containers.

**Decision:** The EC2 deployment is removed. Temporal self-hosts in the local rootless-podman stack (`deploy/local-stack/`, formerly `local-database/`), persisting to that stack's Postgres (databases `temporal`/`temporal_visibility` beside `forge_dev`); the forge and pbook workers run as host `uv run` processes supervised by launchd on an always-on macOS desktop; application stores stay managed (Supabase Postgres for forge/pbook state, S3 for blobs, with a lifecycle policy shipped in `deploy/s3/`). Remote access — the mTLS gateway, CA/cert tooling, and client onboarding — is removed with the instance; it may return later but is deliberately out of scope now. Claude Code sessions run inside Apple Containers; podman remains the runtime for infrastructure and for the test suites. Deleted surface: `deploy/terraform/`, `deploy/scripts/`, `deploy/systemd/`, `deploy/certs/`, `deploy/client/`, `deploy/temporal/`, `docs/operations/SECURE-REMOTE-ACCESS.md`. Worker containerization is deferred until the sax-llm absorption increment — an image build cannot COPY the `../` sibling sources the workspace still depends on.

**Rationale:** The EC2 host existed to run Temporal and the workers near Supabase and to expose Temporal to remote CLIs over mTLS. Single-operator reality made both jobs vestigial: the operator's desktop is always on, and remote invocation went unused while its gateway, cert chain, SSM secret plumbing, and Terraform surface accumulated findings (T0.7's G31–G35 — most die with the machinery; dispositions recorded there). Temporal's persistence moves off Supabase because with Temporal local, every workflow tick would otherwise cross the internet — latency and an availability coupling that buys no durability a desktop backup discipline can't provide; forge/pbook state stays on Supabase, which does buy offsite durability for the data that matters.

## D100: Phase 4 Transport as Shipped (Amends D88; Records D80 As-Shipped)

> **Amended by D101** — ocr no longer self-polls Mistral: the per-waiter `BackoffSchedule` cadence below ("300s for the first hour, then doubling to an 1800s cap, with 10% per-waiter jitter") is superseded by a stateless status-hint broadcast tracker over Mistral's list endpoint (D101), and `BackoffSchedule` is retired. forge's anthropic-only `FixedInterval` transport is unchanged.

**Decision:** Phase 4 shipped the D88 timer loop as a shared platform primitive. `sax_platform.temporal.polling` owns the loop skeleton (`wait_batch_ended` — deadline, `workflow.sleep`, normalized-status dispatch), the 25h `BATCH_WAIT_CEILING`, and two pure `PollSchedule`s; forge and ocr are its two consumers. Forge polls Anthropic on a `FixedInterval` (default 600s, floor 300s enforced twice), and its transport is anthropic-only — a non-anthropic provider raises. ocr polls Mistral on a `BackoffSchedule`: 300s for the first hour, then doubling to an 1800s cap, with 10% per-waiter jitter; the ≥300s floor is honored, and this supersedes D88's "default 300–600s" cadence language. `MistralOcr.poll_batch` was split (owner-directed, 2026-07-19) into `get_batch_status` (one `jobs.get`, never downloads) and `fetch_batch_results`, eliminating the duplicate `output_file` download per completed batch. A derived timeout tree closes the wait budget the June review missed: mode-aware `_child_timeout` and `derive_execution_timeout` size child and workflow execution timeouts from the permitted-wait count against the 25h ceiling, and `MAX_PLAN_STEPS = 25` (a `max_length` validator on `Plan.steps`) bounds planned mode so an oversized plan is a retryable parse failure, not an unbounded timeout. The `batch_jobs` reduction (D80) shipped behaviorally with no migration: write points are submit (`PersistBatchSubmission`) plus terminal outcome (`PersistBatchOutcome`, cross-queue by ocr), `update_batch_status` is monotonic (WHERE-guarded on `submitted`, error-preserving), statuses are `submitted → ended | failed | expired | missing` with `processing` a read-only legacy member, and `workflow_id` stays as audit provenance; spend (token/model) columns were considered and deferred.

**Rationale:** Extracting the loop into a shared primitive is safe because the T4.1 committed replay histories replay unregenerated against the extracted `wait_batch_ended` — `FixedInterval` reproduces forge's exact pre-extraction command sequence, so the determinism is proven, not assumed. ocr's `BackoffSchedule` is grounded in the T4.2 burst data: submission is one Mistral batch per chunk, so a 1,000-document burst yields ≥1,000 concurrent self-polling waiters — a different regime from forge's ~30-waiter worst case that D88's arithmetic was sized on. Mistral publishes no rate-tier numbers (real RPS/TPM live only in the workspace admin console), so the mitigation is the cheapest in-D88 shape — per-waiter jitter plus back-off after the first hour (mode ≈ 30 min clears most jobs) — with batch coalescing (a batch admits ≤100,000 requests) left parked as the structural alternative that would dissolve the waiter count at the source. The `poll_batch` split matters because the all-in-one call, built for the deleted shared poller, made the timer loop download `output_file` twice per completed batch. The timeout tree is not optional under the timer loop: keeping the batch wait inside the waiting workflow means an undersized child or workflow execution timeout kills a workflow mid-wait and orphans its paid batch, so the timeouts must derive from the wait budget or the migration would faithfully preserve the bug. The `batch_jobs` spend columns are deferred because no decision specced them — a genuine but unrequested addition, flagged as a possible future D80 amendment. Risk accepted and owned: the desktop is now the availability story — D88's batch polling stalls while the machine sleeps — mitigated by pmset guidance in DEPLOYMENT.md and acceptable for a single-operator system.

## D101: OCR Status-Hint Broadcast Tracker (Amends D100)

> **Amended 2026-08-04 (owner re-tune)** — the Schedule interval below is re-tuned 120s → **300s** (the tracker's structure — stateless, overlap=SKIP, 5-minute execution timeout, startup reconciliation — is unchanged; with timeout now equal to the interval, a hung run blanks exactly one cycle). `ocr tracker-status --stale-after` rescaled 300s → 750s to preserve its 2–3-cycle staleness semantics. The live Schedule adopts the new interval at the next ocr worker restart via `_ensure_schedule`.

**Decision:** ocr replaces per-waiter Mistral self-polling with a stateless status-hint broadcast tracker. `OcrBatchTrackerWorkflow` runs on `ocr-task-queue`, fired by a Temporal Schedule (`ocr-batch-tracker`, every 120s, overlap=SKIP, 5-minute run execution timeout) installed and reconciled at ocr worker startup by `_ensure_schedule` — the reintroduced T1.3 guard pattern; the worker aborts startup if it cannot install the Schedule. Each cycle: a DB check for live jobs (non-terminal `ocr_job_status` rows LEFT JOINed to the read-only `batch_jobs` mirror) short-circuits to a heartbeat with **zero** Mistral calls when none are in flight; otherwise one paged sweep of Mistral's batch list endpoint (`MistralOcr.list_batch_statuses`, status-only, server-side `created_after`) yields the current state of every recent batch, an `ocr_status_hint` signal (frozen `OcrStatusHint(batch_id, state)`) is broadcast to each live job's `OcrStoreWorkflow`, and a heartbeat is upserted (`ocr_tracker_heartbeat`, Alembic 002 on ocr's chain; a stale heartbeat is a system alert, not task state). `OcrStoreWorkflow` becomes a signal-wait state machine: `workflow.wait_condition` on a terminal state under the unchanged 25h `BATCH_WAIT_CEILING` (expiry → MISSING, T1.6b symmetry intact), a pure `next_state` transition table that absorbs duplicate and out-of-order hints and ignores forbidden moves, and a fetch keyed by the child's own `batch_id`/`request_id`. There is deliberately no per-task provider-poll fallback: tracker failure is latency-only, bounded by the ceiling and observable via the heartbeat. The platform `BackoffSchedule` and ocr's `ocr_batch_status` activity lose their only consumers and are deleted; `MistralOcr.get_batch_status` stays (coherent single-batch primitive with tests and diagnostic value), and forge's `wait_batch_ended` + `FixedInterval` timer loop is untouched. This amends D100's ocr cadence; it is **not** a reversal of D88 — forge/Anthropic batch transport is unchanged.

**Rationale:** The list endpoint changes the economics for the Mistral case only: one request returns a page of job statuses (status-only by construction — `output_file` is a Files-API pointer, no content travels in status responses), so a single sweep amortizes across N in-flight batches, and the amortization grows with burst size — ocr submits one Mistral batch per chunk, so a 1,000-document burst is ≥1,000 concurrent waiters, the regime D100's `BackoffSchedule` was sized against. Forge has no such amortization: Anthropic polling is per-batch, and its ~30-waiter worst case stands, so D88/D100 hold for forge and this is not reversal R1 revisited. The broadcast is the sanctioned hint-signal pattern: hints advance a receiver's state machine but are never authoritative and never carry a payload, receivers wait on bounded conditions, and the fetch stays keyed by the child's own ids — so a misrouted, stale, or duplicated hint at worst triggers a harmless early fetch attempt. The payload-bearing, correlation-dependent, unbounded-wait signal transport retired by T4.1/T4.2 stays retired; this reintroduces signals only in the safe shape. Statelessness is the property that makes tracker failure harmless: the tracker holds no memory between runs, so it is restart-safe mid-cycle, safe under concurrent or duplicate runs (extra hints are absorbed downstream), and needs no continue-as-new bookkeeping — each Schedule-fired run's history is discarded on completion. That same safety is why no per-task fallback is warranted: adding one would restore per-waiter polling volume to guard against a failure mode whose blast radius is bounded latency.

## D102: Application Store on Local Postgres; Explicit-Environment Guard (Amends D99)

> **Amended by D104** — two clauses are superseded. **Topology:** the store no longer sits "beside Temporal's" on a forge-owned instance reached by the cluster superuser. `forge_prod` and `pbook_prod` are separately-owned databases on the shared `sax-datastores` prod instance (`:5442`), each with its own role and `CONNECT` revoked from `PUBLIC`; `FORGE_PG_PORT` and the 5434 override die with the container, and pbook is a first-class project rather than a database under forge. **Backup:** the nightly `db-backup` launchd agent, `backup-app-dbs.sh`, and `FORGE_BACKUP_S3_BUCKET` are deleted in favor of sax-datastores' nightly, which enumerates databases from the live instance and is proved by a scheduled restore check. The 2026-07-22 migration recorded below happened and its row counts are the historical record, but that data was later ruled disposable and discarded rather than moved again (D104). The guard half of this entry — `FORGE_ENV` with no default, the tagged profiles, `FORGE_PROD_ACK`, exit 78 — stands unchanged, and is the model for the URL-suffix coherence check D104 leaves owed.

**Decision:** The application store of record moves off Supabase onto the local `forge-postgres` podman instance (pgvector/pg16, loopback, host port `FORGE_PG_PORT` — 5434 on this machine), as two separate databases beside Temporal's `temporal`/`temporal_visibility`: `forge` (the forge and ocr Alembic chains in `public`) and `pbook` (pbook's `pbk_`-prefixed schema, pgvector enabled). `forge_dev` remains the disposable dev database. The data was migrated 2026-07-22 by per-schema `pg_dump`/restore with exact row-count verification (batch_jobs 4, ocr_job_status 4, playbooks 0, pbk_entries 59, pbk_entry_sources 59, pbk_entry_tags 256, pbk_ingested_sessions 82); the dumps and the Supabase-specific restore transforms (`extensions.vector` → `public.vector`, dropped `ENABLE ROW LEVEL SECURITY` toggles, dropped the PG17-only `SET transaction_timeout`) are kept as the migration record. Supabase is retired as the store of record and left frozen as a fallback until the owner decommissions it. `envs/prod.env` sets `PBOOK_DATABASE_URL` for the first time — before this it was unset on the workers, which pbook's settings treat as store-disabled, so the pbook worker persisted nothing (the pbook data on Supabase came from interactive/historical use, not a worker). Offsite durability moves to a nightly `db-backup` launchd agent (03:30) that `pg_dump`s both databases to `s3://$FORGE_BACKUP_S3_BUCKET/db-backups/`, replacing Supabase's managed backups.

An explicit-environment guard ships with the rehoming: `FORGE_ENV ∈ {prod, dev, test}` with **no default**; per-environment profile files `$XDG_CONFIG_HOME/forge/envs/<env>.env` each carry a matching `FORGE_ENV_TAG`; production additionally requires both the tagged profile and `FORGE_PROD_ACK=yes`. A guard failure exits **78** (`EX_CONFIG`), a code that collides with no existing CLI contract. The guard fronts all three CLIs (first in each Click group callback) and all three workers (resolved before any settings or store setup; workers log `env=prod` at startup). The launchd plists declare `FORGE_ENV=prod` and the ack — the plists are the explicit production act. Interactive production use is `set -a; source ~/.config/forge/envs/prod.env; set +a; export FORGE_ENV=prod FORGE_PROD_ACK=yes`; the `set -a` is load-bearing, because a plain `source` does not export the tag and the guard rejects an unexported tag by design. The old ambient `~/.config/forge/forge.env` is retired by rename (values preserved), so a bare interactive shell now carries no database URL and no `FORGE_ENV` until a profile is deliberately sourced.

This entry also corrects the record. During a period when ongoing Supabase access was not guaranteed, the local podman stack was adopted for disposable test databases after weighing alternatives — a decision the record had never captured. It is written down here to make the store-topology history truthful, not to change anything; the rehoming above is the standing decision.

**Rationale:** Two standing owner requirements, stated 2026-07-22, drive this. (1) The application must not be split across two database deployments: one server, with the application and Temporal databases kept as separate databases on it — which leaves room for later migration and per-database permissions. (2) Which database a command targets must never be ambiguous, and launching against production must be an explicit act, never the byproduct of an unset variable falling through to a default. The trigger was concrete: `ocr tracker-status` failed on an unset `FORGE_DB_URL`, and neither the owner nor the session could say with confidence which database anything was using. The guard makes that ambiguity unconstructible — no process reaches a database without declaring its environment, and production requires a second deliberate token the profile files never supply.

D99's Temporal-local decision stands, and its rationale is unchanged: the latency argument that keeps Temporal off Supabase is about workflow-history ticks — every tick would otherwise cross the internet — and those already run locally. That argument was re-examined for the application store and dismissed: the app store carries low-rate business writes, not per-tick history, so co-locating it with Temporal costs no meaningful latency at this scale, and the nightly S3 dump replaces the offsite durability that keeping it on Supabase bought. This supersedes only D99's "application stores stay managed (Supabase)" clause; S3 blob storage is unaffected.

## D103: Production Runs a Pinned Checkout (Amends D99)

> **Amended by D104** — two mechanism details below no longer describe the script. `prod-deploy.sh` copies no `deploy/local-stack/.env` port override into the checkout: there is no local stack, and the prod checkout now carries no infrastructure config at all — the workers reach Postgres and Temporal through `~/.config/forge/envs/$FORGE_ENV.env`, which lives outside every checkout. And the one-time installer command it prints is `install.sh --with-pbook --with-ocr`: the `forge-stack` and `db-backup` agents are deleted, so `--with-backup` no longer exists and every agent the installer renders is a worker. The pin itself, the dirty-checkout refusal, the plist path gate, and the exit-78 startup guard are unchanged.

**Decision:** Production no longer runs the operator's live working tree. It runs a dedicated git worktree at `$HOME/repos-sax/forge-prod`, checked out at a **detached commit**, and the only sanctioned way to change what production runs is `deploy/prod-deploy.sh <ref>` (`make prod-deploy REF=<ref>`). The script resolves the ref to a commit in the main checkout (`rev-parse --verify <ref>^{commit}` — anything that is not a commit is refused), creates the worktree on first use (`git worktree add --detach`) or checks the commit out in place afterwards, refuses to touch a prod checkout with local modifications (it prints `git status --short` and changes nothing), copies the gitignored `deploy/local-stack/.env` port override into the checkout, runs `uv sync --all-packages` there, and only then restarts the workers. It also refuses to run from a copy of itself inside `$PROD_ROOT`, since it rewrites that tree while bash is still reading the script.

The restart is gated on a path check: the script reads `ProgramArguments[0]` from `com.saxcapital.forge-worker-1.plist` and restarts (`make workers-restart` — label→pid SIGTERM, graceful drain, `KeepAlive` relaunch) only when that path is under `$PROD_ROOT`. Otherwise it prints the one-time installer command and exits 3 **without restarting**, because launchd relaunches from the loaded job definition: restarting workers whose plists still point at another checkout would silently keep deploying that checkout. Binding production to the new tree is a single one-time act — `$PROD_ROOT/deploy/launchd/install.sh --with-pbook --with-ocr --with-backup` — because `run-worker.sh` derives its repo root from its own location and `install.sh` renders every plist path from its own location; every agent, workers and the `forge-stack` and `db-backup` agents alike, therefore moves with the checkout that installs it. The stack agent moving is safe: the stack's data directories are XDG-external (`FORGE_PG_DATA`/`FORGE_MINIO_DATA` under `~/.local/share/forge/`, exported by `make stack-up`), verified to hold the live Postgres data, and no repo-relative data exists.

A worker-startup guard makes the pin enforceable rather than conventional. `sax_platform.temporal.identity.require_clean_prod_code(env)` — pure decision in `clean_prod_violation`, shell around `code_version()` — runs in all three workers' composition roots immediately after `FORGE_ENV` resolution and before any settings, store, or Temporal setup. When the resolved env is `prod` and the checkout's version is `-dirty` **or unknown**, it writes a mechanism-level message to stderr (what is wrong, which directory, and the `deploy/prod-deploy.sh` fix) and exits **78**, the same `EX_CONFIG` code as the D102 environment guard. Dev and test are untouched: editing a checkout under a running dev worker is the point of the staging lane. An unverifiable version is treated exactly like a dirty one, because on production "I cannot prove which commit this is" and "this is not a commit" have the same safe answer.

**Rationale:** D99 put the workers on the host as `uv run` processes and never named a deploy unit — there was only one checkout, so the tree the operator edited was also the tree production executed. That is not a latent risk but a realized one: on 2026-07-25 an installer run against a dirty tree put uncommitted code into production, and the only reason it was caught is that the identity version stamp (landed the day before) recorded `-dirty` on the running poller. A worker binds its code at import and execs `uv run` from its checkout, so the failure mode is not exotic — any edit made while a worker restarts is a deploy. Pinning to a commit makes "what is running" answerable (it is a commit, published in the worker identity and queryable via `temporal task-queue describe`), makes a rollback a redeploy of an older ref, and costs nothing at deploy time: a linked worktree shares the main repo's object store, so a deploy is a local checkout with no network and no clone. Detached HEAD is deliberate over a `prod` branch — the deployed thing must be a fixed commit, not a name that can move under the running system, and an accidental commit in the prod tree is immediately visible.

The guard is what turns the convention into a property. Without it the pinned worktree is a habit the next hurried change breaks; with it, a dirty prod checkout cannot serve traffic at all, and the failure is loud, early (before any database connection), and self-describing. It reuses `code_version()` rather than introducing a second notion of "which code is this", so the string that refuses startup is the same string that would have been stamped into the worker identity.

This is also the moral precursor of the owner's next step, moving deployment into a podman machine: checkout-at-commit plus dependency sync is what an image build does, minus the image. Establishing the pin and the clean-tree invariant now means the container change becomes a packaging change rather than a change in deployment semantics.

## D104: Fleet-Shared Datastore and Temporal Stacks; Forge's Own Stack Deleted (Amends D99, D102, D103)

**Decision:** Forge's data and workflow layers move onto fleet-shared stacks that forge neither owns nor starts: Postgres from `~/repos-sax/sax-datastores`, Temporal from `~/repos-sax/sax-temporal`. The addressing rule is **environment = instance, project = role + database**. Each environment is its own instance on its own port — Postgres dev `:5432` / prod `:5442`, Temporal dev `:7236` / prod `:7243` — and within an instance each project is a role owning its same-named database (`forge_dev`, `forge_test`, `forge_prod`, `pbook_dev`, `pbook_test`, `pbook_prod`) with `CONNECT` revoked from `PUBLIC`. A URL naming the wrong environment reaches a different port where its role does not exist; one naming the wrong project is refused at authentication rather than succeeding and reading the wrong rows. Temporal follows the same shape with per-environment namespaces (`forge-dev`, `forge-prod`), and both the address and the namespace are **derived** from `FORGE_ENV` plus the product slug by `resolve_temporal_target` (landed 2026-07-30, `a7a1f0b`) rather than configured: `FORGE_TEMPORAL_NAMESPACE` is deleted, `FORGE_TEMPORAL_ADDRESS` survives only as an override that dev and prod refuse unless it restates their own server, and an incoherent address/namespace pair is unconstructible. The bare slug `forge` and the name `default` are retired on every server — identical namespace names across servers were rejected precisely because they make an address mistake silent: a dev-configured process aimed at prod would find a namespace of the same name and poll production's queues, whereas distinct names fail closed.

**The application role is no longer the cluster superuser.** Under `deploy/local-stack` the image entrypoint's `POSTGRES_USER=forge` meant every worker connection could drop any database on the instance, Temporal's included. On the shared stacks forge's role owns its own databases and nothing else. The compensation that makes the demotion safe is that provisioning pre-installs the extension set as superuser, so the `CREATE EXTENSION IF NOT EXISTS` lines in the forge, ocr, and pbook Alembic chains execute as no-ops instead of failing on a role that may no longer create extensions.

**Off-machine durability is sax-datastores' nightly**, not forge's: a per-database `pg_dump -Fc` to S3 plus a scheduled restore check that proves the newest dumps restore and fails loudly when they are older than its threshold. Databases are enumerated from the live instance (`SELECT datname FROM pg_database …`) rather than a manifest, so a database forge adds later is covered with no configuration change — and because the sax-temporal servers persist to that same instance (`temporal_prod` / `temporal_visibility_prod`), Temporal's histories are backed up for the first time, which forge's leg never did. This closes plan-review finding A7: the old leg was verified once and never monitored, so a silently dead backup job had no alarm at all. Forge's `com.saxcapital.db-backup` agent, `backup-app-dbs.sh`, the `--with-backup` installer flag, and `FORGE_BACKUP_S3_BUCKET` are deleted; the variable is inert if set.

**Deleted surface:** `deploy/local-stack/` entirely (compose, the two initdb SQL files, `.env.example`, its README, `backup-app-dbs.sh`), `deploy/launchd/start-stack.sh` and the `com.saxcapital.forge-stack` agent it drove, `com.saxcapital.db-backup.plist.in`, the `stack-up` / `stack-down` / `stack-logs` / `stack-psql` / `backup-app-dbs` make targets together with `COMPOSE_DIR` and the exported `FORGE_PG_DATA` / `FORGE_MINIO_DATA` data-directory variables, and `prod-deploy.sh`'s copy of the gitignored port override into the prod checkout. `make db-migrate` survives: it drives `forge.store.run_migrations` against whatever `FORGE_DB_URL` names and never depended on the stack. The legacy instance's contents were ruled disposable by the owner and **discarded rather than migrated** — run/interaction (spend) history, the `batch_jobs` ledger, stored OCR results, and pbook entries are gone, and the schemas on `:5442` were created fresh by the three migration chains at worker startup. Unchanged: zero workflow code (the committed replay histories pass unregenerated), D103's pinned prod checkout and its exit-78 clean-code guard, and the loopback-only posture — nothing is exposed off-box.

**Rationale:** Forge's stack was an accidental topology rather than a designed one. A single PG16 instance held production (`forge`, `pbook`), the dev lane (`forge_dev`), and Temporal's persistence side by side, separated by nothing but database name and reached by a superuser role — so "which database is this command about to touch" was answerable only by reading a URL carefully, and a mistake had the whole instance in its blast radius. Making the environment the *instance* converts that question from convention into mechanism: dev and prod are different ports, and the role that works against one does not exist on the other. Making the project a *role* does the same on the second axis, and the load-bearing detail is `REVOKE CONNECT … FROM PUBLIC` — without it every role reaches every database and the separation is cosmetic. The D102 guard is the complement, not a substitute: it makes the environment declared, this makes a wrong declaration fail.

Sharing the stacks across products, rather than each product hardening its own, is what keeps those properties true over time: one canonical PG17 image carrying the extension set, one provisioning script, one backup with one restore proof. The alternative — forge keeping its own instance and adopting the same conventions — reproduces the design without the maintenance, and the failure class that argued against it is concrete: repo-local initdb SQL drifts from another product's, which elsewhere in the fleet forced a search rewrite. Parity by construction is the point. Dev also gets topology parity for the first time: pbook's dev store used to share the `forge_dev` database while prod separated `forge` and `pbook`, so the dev lane never rehearsed the layout production actually ran.

Two things were deliberately not preserved. The legacy data: the owner ruled it junk (pre-release spend history, a four-row ledger, re-derivable OCR output), and migrating it would have bought a PG16→17 dump/restore rehearsal, a `REINDEX` of pbook's vector indexes, and row-count verification in exchange for records nothing reads. And forge's own backup leg: keeping it beside the shared nightly would mean two schedules, two retention rules, and two answers to "is this backed up", with forge's covering strictly less.

Cost accepted: forge now depends on services it does not start. A worker that comes up before its stack fails and crash-loops on `ThrottleInterval` until the database and Temporal answer. That is the same shape as the pre-existing Temporal dependency and is bounded by launchd's relaunch, so it is accepted rather than engineered around — sax-datastores boots itself (LaunchDaemon plus `podman-restart.service`), which is why no forge-side boot ordering survives.

One item is **owed, not shipped**, and is named here so it is not mistaken for landed: the URL-suffix coherence guard — `FORGE_ENV` must agree with the connection URL's role/database `_<env>` suffix before any connect, exit 78, the database twin of the Temporal derivation above. It could not land before the databases carried those suffixes; they now do.
