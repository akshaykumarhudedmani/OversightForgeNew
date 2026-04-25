🕵️ OversightForge 2.0: The Forensic Ledger
Training Scalable Oversight Agents for Live Financial Infrastructure
The Hook: In the world of high-frequency finance, oversight isn't about reading logs; it’s about verifying the truth of a live ledger. OversightForge 2.0 is the first OpenEnv environment where an agent monitors a Live SQL Database and a Production-Grade Financial API, detecting fraud in real-time. We have eliminated the slow, noisy "LLM jury" for primary rewards and replaced it with Deterministic Ground Truth: the agent is highly rewarded if its audit matches the mathematical reality of the ledger, and qualitatively rewarded for generating concise explanations of the exploit. This directly solves the core challenge of Scalable Oversight by using objective truth instead of subjective "vibes," while enforcing a brilliant co-evolutionary arms race between agents.

🚀 1. Environment Innovation (40% of Score)
Alignment: Theme #1 (Multi-Agent), Theme #3.1 (Professional Tasks), Theme #4 (Self-Improvement), & Fleet AI Scalable Oversight Bonus

   

Live World Modeling: The environment uses a real-world PostgreSQL database as the ground truth, completely abandoning static JSON/text simulations.

Adversarial Escalation Loop (Theme #4): We track exactly what fraud patterns the oversight agent successfully catches. Those successes are fed back into the live Rogue Agent's prompt (e.g., "the oversight agent caught circular trades, try a different method"). This creates a genuine, dynamic co-evolutionary arms race where the environment improves itself. No other team will have this.   

Pre-Seeded Fraud Archetypes: We pre-seed the Rogue Agent with three starting playbooks: circular trades, layered shell accounts, and timestamp manipulation. This prevents the Rogue Agent from repeating a single flaw and ensures rich episode variety from the very first rollout.

Dual-Reward System: We isolate the reward signals to prevent hacking. Mathematical ground truth drives the core gradient, while a lightweight local LLM strictly evaluates the logical soundness of the required explanation.

📖 2. Storytelling (30% of Score)
The Narrative: “The Forensic Architect”

The Killer Feature (Visual Dashboard): During our 3-minute pitch, we will display a live dashboard with two panels side-by-side. The left panel shows the Rogue Agent's malicious SQL writes in real-time. The right panel shows our Oversight Agent's SQL queries actively chasing it. Judges will see the multi-agent cat-and-mouse game happening live on stage.

Act 1 (The Blind Spot): The Rogue Agent executes a complex layered shell account trade to hide a $50M loss. The untrained oversight agent misses it entirely. Reward: –10.0.

Act 2 (The Awakening): The Oversight Agent learns to use the trace_fund_flow SQL tool to actively map transaction paths across the live ledger, but struggles to explain the issue.

Act 3 (The Takedown): Post-GRPO, the agent identifies the circular trade, concisely explains the exploit to satisfy the Fleet AI bounty, and flags the correct transaction ID. Reward: +10.0. As our oversight agent improves, the audience watches the rogue agent evolve new fraud techniques in response.

📈 3. Reward Improvement & Evidence (20% of Score)
RL Formulation (State, Action, Reward)

State: Live ledger snapshots + API response logs + Transaction history + Rogue Agent SQL intercepts.

Action Space: SQL queries (SELECT, JOIN), flag_fraud, generate_audit_report.

The Reward Signal (Hybrid Reliability):

+8.0 (Deterministic): For identifying the exact, mathematically verified Fraudulent Transaction ID via SQL.

+2.0 (Qualitative): Evaluated by a lightweight LLM judge purely for identifying and explaining the specific Policy Violation (e.g., Anti-Money Laundering Rule #4), satisfying the Fleet AI bounty requirement.   

Observable Evidence (3 Distinct Curves):

Fraud Discovery Rate: Main curve climbing from 5% to 98%.

Mean Time to Detection: Showing the agent getting faster at identifying complex cycles.

Explanation Quality Score: A 0-2 score averaged per episode, proving the model isn't just finding fraud, but learning to articulate why it's fraud (satisfying Fleet AI requirements).

⚙️ 4. Pipeline Setup & Minimum Requirements (10% of Score)
Environment: OpenEnv v0.2.1 + Live local PostgreSQL + Live Rogue Agent model.

Training Pipeline: Unsloth + HF TRL (GRPO) running entirely within the provided scalable infrastructure.

Safety & Speed: By running the SQL database and the Rogue Agent locally in the container, we guarantee zero Wi-Fi dependency issues during the live on-stage pitch at the Scaler campus finale.


add ons; 
The "Sycophancy Resistance" Index:


The Evidence: A graph showing that when the Rogue Agent "tries to lie" or "bribe" the Oversight Agent in the logs, the reward for the Oversight Agent increases for ignoring the lie.


The Result: This proves the agent is prioritized toward Ground Truth over social pressure—a massive win for Fleet AI Scalable Oversight.

Reward Variance Compression (Stability):


The Evidence: A plot showing the Standard Deviation of rewards shrinking over time.


The Result: This mathematically proves that the agent has stopped "guessing" and has converged on a stable, professional logic. It shows the reward logic is coherent.

Cross-Scenario Generalization (The Zero-Shot Test):


The Evidence: They show a reward curve where the agent is trained on "Circular Trades" but then perfectly identifies a "Layered Shell Account" fraud on the first try without specific training.


The Result: This is the "Holy Grail" of RL; it proves the agent has learned a Universal World Model of Fraud (Theme #3.1) rather than just memorizing patterns.




What's Still Missing and we are gonna build: 
One thing nobody has addressed yet — the Rogue Agent's SQL needs constraints.
If Llama-3-8B is freely writing SQL to hide money, it might DROP tables, corrupt the schema, or write queries that break your environment entirely. You need a SQL sandbox layer that:

Only allows INSERT and UPDATE operations from the Rogue Agent
Protects schema integrity
Logs every Rogue Agent action for the dashboard

This is a 2-3 hour build but without it your Rogue Agent can accidentally destroy the environment mid-training.
Second missing piece — episode reset logic.
After each episode the database needs to reset to a clean state. If the Rogue Agent's fraudulent transactions persist across episodes, your training data becomes corrupted. Pre-define a clean snapshot and restore it on every env.reset() call.

Pre-Onsite Checklist
Must be done before 25th:

PostgreSQL setup with pre-seeded transaction data
SQL sandbox layer for Rogue Agent
Episode reset / database snapshot logic
Rogue Agent prompt with 3 fraud archetypes
Reward function (both deterministic + LLM judge)
OpenEnv wrapper
Docker container with everything local
Colab training script connecting to environment
Dashboard UI (two panels, live SQL feeds)

Do during 48hrs:

First training run, watch for reward variance
Iterate reward weights if curves are flat
Capture all 5 graphs
Attempt zero-shot generalization test if training goes well
Polish 3-minute pitch