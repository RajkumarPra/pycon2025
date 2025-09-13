## Approach: Fast, Effective Ticket Assignment (Python)

Goal: Generate `output_result.json` from `dataset.json` by assigning each ticket to the best agent with strong effectiveness, fair load distribution, and fast runtime/implementation.

### Constraints and principles
- Keep it simple and fast to implement and run.
- Prefer TF-IDF cosine similarity baseline; optional embeddings upgrade later.
- Greedy assignment ordered by ticket priority; capacity-aware + lightweight fairness.
- Always produce: Ticket ID, Assigned Agent ID; include short rationale.
- No security or tests needed for hackathon; prioritize speed to first result.

### Data assumptions (from `dataset.json`)
- `agents`: list of objects with:
  - `id`: string
  - `skills`: list[string] (e.g., ["auth", "login", "payments"]) — used to build agent doc
  - `capacity` (optional): int — max concurrent tickets; default 5 if missing
  - `notes` (optional): string — extra text to enrich agent doc
- `tickets`: list of objects with:
  - `id`: string
  - `description`: string — primary text
  - `created_at` (optional): ISO timestamp — used for aging; if missing, age=0

### Output (`output_result.json`)
Array of objects:
- `ticket_id`: string
- `agent_id`: string
- `rationale` (optional): short string like
  - "skills: auth, login; severity: cannot login; age: 18h; agent_load: 0.2"

---

## Scoring model (baseline)

For agent a and ticket t:

- Suitability S(a,t): TF-IDF cosine similarity between ticket description and agent doc
  - Agent doc = "skill1 skill2 ..." + `notes` (if any)
  - Bonus: +0.05 if any agent skill appears verbatim in the ticket text (clip to [0,1])

- Priority P_prime(t): severity + aging
  - Severity keywords (case-insensitive):
    - High (+3): down, outage, cannot login, payment failed, crash
    - Medium (+2): error, timeout, fail, broken, security
    - Low (+1): slow, bug, issue, confusion
    - None (+0): default
  - Aging: + alpha * hours_since_created, alpha = 0.1; cap P_prime at 10
  - Normalize: P_hat = P_prime / 10 in [0,1]

- Capacity and fairness
  - Load ratio r_a = assigned_count / max(1, capacity_a)
  - Global average r_bar over agents with capacity > 0
  - Fairness penalty F_a = max(0, r_a - r_bar)

- Final score to maximize
  - Score(a,t) = 0.6*S + 0.3*P_hat + 0.1*(1 - r_a) - 0.2*F_a

- Candidate pruning: for each ticket, consider top K=5 agents by S (before penalties). If none under capacity, still choose best overall (mark rationale "stretch").

---

## Assignment algorithm (greedy, fast)
1. Load `dataset.json`.
2. Build text corpora:
   - Ticket text = `description` (lowercased)
   - Agent doc = join(`skills`) + `notes` (lowercased)
3. Vectorize with `TfidfVectorizer` (unigrams + bigrams; stopwords="english").
4. Compute cosine similarity matrix S (tickets x agents).
5. Compute P_hat for each ticket (severity + aging).
6. Initialize `assigned_count[a]=0` for all agents (capacity default=5 if missing/<=0).
7. Sort tickets by P_hat descending.
8. For each ticket t in order:
   - Take top K agents by S(t,*).
   - For each candidate agent a with capacity not yet exceeded (r_a < 1), compute Score(a,t).
   - If no agent with r_a < 1, compute Score for all agents and pick argmax (stretch).
   - Assign ticket to best agent; increment `assigned_count[a]`.
   - Build a short rationale string (top matched skills, severity token hit, age hours, load).
9. Write `output_result.json`.

Complexity: Vectorization O(N_text), similarity O(T*A) (dense) or sparse ops; greedy loop O(T*K). Good for small/medium hackathon datasets.

---

## Implementation steps (straight to code)

1) Project scaffold (minimal)
- Files: `main.py` only (fast path). Optionally later split into `io_utils.py`, `scoring.py`, `assign.py`.

2) Dependencies
- `scikit-learn`, `numpy`, `python-dateutil` (or `pandas` if desired). Optional later: `sentence-transformers`.
- Quick install:
```bash
pip install scikit-learn numpy python-dateutil
# Optional upgrade later
# pip install sentence-transformers
```

3) Loader
- Read `dataset.json`.
- Normalize structures; default `capacity=5` if missing/<=0.
- Parse `created_at` to datetime if present; else age hours=0.

4) Vectorization and similarity
- Build agent docs and ticket texts.
- Fit a single `TfidfVectorizer` on combined texts (agents + tickets) for a shared space.
- Transform to vectors and compute cosine similarity (use sklearn linear_kernel or normalize + dot).
- Extract top K=5 candidate agents per ticket.

5) Priority scoring
- Severity token search (case-insensitive); take max tier found.
- Aging hours = now - created_at (UTC); if missing, 0.
- P_hat = min(10, severity + alpha*hours)/10, alpha=0.1.

6) Greedy assignment with fairness
- Keep `assigned_count` per agent; compute r_a and r_bar on the fly.
- Score(a,t) = 0.6*S + 0.3*P_hat + 0.1*(1 - r_a) - 0.2*F_a.
- Choose argmax among candidates satisfying r_a < 1; else allow stretch pick.

7) Output writer
- Emit list of {ticket_id, agent_id, rationale} to `output_result.json`.
- Rationale template example: "skills: auth, login; severity: cannot login; age: 18h; agent_load: 0.2".

8) CLI (single entrypoint)
- Usage: `python main.py --input dataset.json --output output_result.json`
- Flags (optional): `--topk 5`, `--alpha 0.1`, `--weights 0.6,0.3,0.1,0.2`.

9) Optional upgrade (drop-in)
- Replace TF-IDF with MiniLM embeddings via `sentence-transformers` (same pipeline).
- Only change vectorization step; scoring/assignment unchanged.

---

## Defaults and parameters
- K (candidates): 5
- alpha (aging per hour): 0.1; cap P_prime at 10
- Weights: suitability=0.6, priority=0.3, capacity=0.1, fairness_penalty=0.2
- Capacity default: 5 (if missing/<=0)
- Duplicate tickets (optional): if ticket-ticket cosine > 0.9, reuse the same agent.

---

## Ready-to-run checklist
- [ ] Ensure `dataset.json` present at repo root.
- [ ] `pip install scikit-learn numpy python-dateutil`
- [ ] `python main.py --input dataset.json --output output_result.json`
- [ ] Inspect `output_result.json` for required fields.

This plan prioritizes a working baseline quickly while leaving room for a simple semantic upgrade without changing the overall design.
