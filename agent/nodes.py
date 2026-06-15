"""
nodes.py — Agent nodes for the planning graph.

  orchestrator_node  — intake, routing, disruption detection
  planner_node       — calls scheduling tools, builds plans
  evaluator_node     — scores plans, builds structured recommendation
  negotiation_node   — proposes tradeoffs, runs what-ifs, closes approval
"""

import sys, os, json
sys.path.insert(0, "/home/claude/tools")

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL SELECTOR — change MODEL to switch provider
# Options:
#   "opus"   — claude-opus-4-5        (best quality, ~$0.75 for full demo)
#   "haiku"  — claude-haiku-4-5       (good quality, ~$0.03 for full demo) ← recommended
#   "sonnet" — claude-sonnet-4-6      (balanced, ~$0.15 for full demo)
#   "ollama" — llama3.1 locally       (free, needs Ollama running)
#   "groq"   — llama-3.3-70b          (free tier, needs GROQ_API_KEY)
# ═══════════════════════════════════════════════════════════════════════════════
MODEL = os.environ.get("OPSPLAN_MODEL", "haiku")

from state import PlanningState
import data_tools       as dt
from data_tools import get_order_prioritisation_context
from memory_tools import analyse_disruption_patterns, save_session_disruptions, compute_learned_weights, save_session_outcome
import schedule_tools   as st
import disruption_tools as dis

# ── LLM setup ────────────────────────────────────────────────────────────────
_ANTHROPIC_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
_GROQ_KEY      = os.environ.get("GROQ_API_KEY", "")

_MODEL_MAP = {
    "opus":   "claude-opus-4-5",
    "sonnet": "claude-sonnet-4-6",
    "haiku":  "claude-haiku-4-5-20251001",
}

# Prompt caching wrapper — reduces cost 80-90% on repeated system prompts
# Uses Anthropic SDK directly (not LangChain) for cache_control support
class _CachedAnthropicLLM:
    """
    Drop-in LLM wrapper with prompt caching enabled on all system prompts.
    Cache persists for 5 minutes — perfect for a demo session.
    Caching is only supported on claude-haiku, sonnet, and opus.
    """
    def __init__(self, model: str, api_key: str):
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model  = model

    def invoke(self, messages: list) -> AIMessage:
        system_text = ""
        user_parts  = []

        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_text = msg.content
            elif isinstance(msg, HumanMessage):
                user_parts.append({"role": "user",      "content": msg.content})
            elif isinstance(msg, AIMessage):
                user_parts.append({"role": "assistant", "content": msg.content})

        kwargs = dict(
            model      = self._model,
            max_tokens = 1500,
            messages   = user_parts if user_parts else [{"role": "user", "content": "start"}],
        )
        if system_text:
            # cache_control marks the system prompt as cacheable
            # Cost: first call = full price, subsequent = 10% of input price
            kwargs["system"] = [{
                "type":          "text",
                "text":          system_text,
                "cache_control": {"type": "ephemeral"},
            }]

        response = self._client.messages.create(**kwargs)
        return AIMessage(content=response.content[0].text)


def _build_llm():
    if _ANTHROPIC_KEY and MODEL in _MODEL_MAP:
        model_id = _MODEL_MAP[MODEL]
        print(f"  [LLM] Using {MODEL} ({model_id}) with prompt caching")
        return _CachedAnthropicLLM(model=model_id, api_key=_ANTHROPIC_KEY)

    if MODEL == "ollama":
        try:
            from langchain_ollama import ChatOllama
            ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.1")
            print(f"  [LLM] Using Ollama ({ollama_model}) — make sure Ollama is running")
            return ChatOllama(model=ollama_model, temperature=0)
        except ImportError:
            print("  [LLM] langchain-ollama not installed. Run: pip install langchain-ollama")

    if MODEL == "groq" and _GROQ_KEY:
        try:
            from langchain_groq import ChatGroq
            print("  [LLM] Using Groq (llama-3.3-70b-versatile) — free tier")
            return ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=_GROQ_KEY)
        except ImportError:
            print("  [LLM] langchain-groq not installed. Run: pip install langchain-groq")

    print("  [LLM] No API key found — running in MOCK mode")
    return None


_real_llm = _build_llm()

if _real_llm:
    class _LLMWrapper:
        def invoke(self, messages):
            return _real_llm.invoke(messages)
    LLM_REAL = _LLMWrapper()
    _use_mock = False
else:
    _use_mock = True

if not _use_mock:
    # Use real LLM — define a simple passthrough
    class _LLM:
        def invoke(self, messages):
            return _real_llm.invoke(messages)
    LLM = _LLM()
else:
    class _MockLLM:
        def invoke(self, messages):
            system = messages[0].content if messages else ""
            human  = messages[-1].content if len(messages) > 1 else ""

            if "Return a JSON" in system and "phase" in system:
                is_disrupt = any(k in human.lower() for k in ["down","failure","rush","shortage","offline","breakdown"])
                if is_disrupt:
                    return AIMessage(content='{"phase":"disruption","replan_reason":"Disruption detected","disruption_detected":true,"disruption_type":"machine_down","disruption_params":{"line_id":"L05","start_time":"2025-04-01 08:00","duration_h":5,"reason":"Motor failure"},"summary":"Disruption detected — replanning"}')
                return AIMessage(content='{"phase":"planning","replan_reason":"","disruption_detected":false,"disruption_type":null,"disruption_params":null,"summary":"Starting 24h planning session"}')

            if "planning note" in system.lower() or "planning agent" in system.lower():
                return AIMessage(content="Priority+EDD protects all high-priority orders. Key tradeoff: 383 min changeover to keep delivery commitments intact. Top risk: 6 materials fall below reorder point.")

            if "watchdog" in system.lower() or "pre-session" in system.lower() or "Detected patterns" in human:
                # Mock watchdog response
                return AIMessage(content="""• L03 — failed in 3 of 4 past sessions (75%), always Morning shift. Pre-inspect before 06:00.
• P009 — inventory drought across 2 sessions (stress score 4). Raise reorder point from current level.
• P007 — batch rejection last session wiped 50% of stock. Verify incoming batch quality before planning.
• Morning shift (06-14h) accounts for 100% of machine failures in history. Increase pre-shift checks.
• Disruption count is increasing (1 → 3 → 2 last 3 sessions). Review maintenance backlog.

SESSION RISK: HIGH""")

            if "urgency_ratio" in human or "prioritisation" in system.lower():
                # Mock prioritisation — return urgency-sorted order IDs
                import sys; sys.path.insert(0, '/home/claude/tools')
                import os; os.environ.setdefault('PLANT_DATA_DIR', '/home/claude/plant_data')
                from data_tools import get_order_prioritisation_context
                ctx = get_order_prioritisation_context()
                ranked_ids = [o['order_id'] for o in ctx['orders']]
                reasoning = [
                    {"order_id": o['order_id'], "rank": i+1,
                     "signal": "CRITICAL" if o['urgency_ratio']>0.8 else "HIGH" if o['urgency_ratio']>0.4 else "MEDIUM",
                     "reason": f"urgency={o['urgency_ratio']}, {o['capable_lines']} capable lines, {o['inventory_coverage_pct']}% stock coverage"}
                    for i, o in enumerate(ctx['orders'])
                ]
                return AIMessage(content=json.dumps({
                    "ranked_order_ids": ranked_ids,
                    "reasoning": reasoning[:5],
                    "summary": f"Ranked {len(ranked_ids)} orders by urgency ratio and constraint signals. {ctx['summary']['critical']} critical, {ctx['summary']['high']} high urgency."
                }))

            if "ACTION REQUIRED" in system:
                return AIMessage(content="RECOMMENDATION: Priority+EDD\n\nWHY THIS PLAN:\n• All 13 high-priority orders on time\n• 383 min changeover — lowest among feasible options\n• 40,548 kg throughput\n\nRISKS TO WATCH:\n• 6 materials will breach reorder point\n• 14 orders unscheduled due to inventory shortfalls\n\nACTION REQUIRED:\nReview the proposals below and approve or negotiate.")

            if "tradeoff" in system.lower() or "negotiate" in system.lower() or "proposals" in system.lower():
                h = human.lower()
                # Use only the last human turn (not the full system prompt) to classify
                # Last message is the planner prompt; actual human input is in state
                # Check against common negotiation responses
                if any(k in h for k in ["approve","go ahead","looks good","confirm","go with","let's go","ok let"]):
                    return AIMessage(content='{"action":"approve","proposal_id":null,"what_if_constraint":null,"what_if_value":null,"response_text":"Plan approved and locked in.","final":true}')
                if any(k in h for k in ["yes to p1","accept p1","p1 yes","more throughput","more output"]):
                    return AIMessage(content='{"action":"accept_proposal","proposal_id":"P1","what_if_constraint":"maximize_throughput","what_if_value":"","response_text":"Running the high-throughput scenario now...","final":false}')
                if any(k in h for k in ["yes to p2","accept p2","p2 yes","less changeover","fewer setups"]):
                    return AIMessage(content='{"action":"accept_proposal","proposal_id":"P2","what_if_constraint":"minimize_changeover","what_if_value":"","response_text":"Running the low-changeover scenario now...","final":false}')
                if any(k in h for k in ["no","neither","skip","keep current","stay with"]):
                    return AIMessage(content='{"action":"approve","proposal_id":null,"what_if_constraint":null,"what_if_value":null,"response_text":"Keeping current recommendation.","final":true}')
                return AIMessage(content='{"action":"propose","proposals":[{"id":"P1","question":"Throughput first produces 1,475 kg more but adds 402 min changeover. Worth the extra setup cost?","if_yes":"Switch to Throughput first — more kg, higher changeover","if_no":"Keep Priority+EDD — fewer changeovers, all priority orders protected","schedule_if_yes":"Throughput first"},{"id":"P2","question":"Changeover min cuts setup time by 200 min but adds 2 late orders. Acceptable?","if_yes":"Switch to Changeover min — smoother production, 2 orders at risk","if_no":"Keep Priority+EDD","schedule_if_yes":"Changeover min"}],"context":"Priority+EDD is the current recommendation. Two alternatives are worth considering.","final":false}')

            return AIMessage(content='{"action":"approve","response_text":"Approved.","final":true}')

    LLM = _MockLLM()

MAX_NEGOTIATION_ROUNDS = 3


# ─────────────────────────────────────────────────────────────────────────────
# NODE 1 — Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
ORCHESTRATOR_SYSTEM = """You are the orchestrator of an industrial production planning system.

Return ONLY a JSON object:
{
  "phase": "planning" | "disruption",
  "replan_reason": "",
  "disruption_detected": true/false,
  "disruption_type": "machine_down" | "rush_order" | "inventory_cut" | "order_cancel" | null,
  "disruption_params": { ... } | null,
  "summary": "one sentence"
}

Disruption keywords: machine down/failure/offline/breakdown → machine_down; rush/urgent order → rush_order; stock/supplier/shortage → inventory_cut; cancel → order_cancel."""


def orchestrator_node(state: PlanningState) -> dict:
    context = dt.get_planning_context()
    human   = state.get("human_input", "Start planning")

    response = LLM.invoke([
        SystemMessage(content=ORCHESTRATOR_SYSTEM),
        HumanMessage(content=f"Context:\n{json.dumps(context)}\n\nHuman says:\n\"{human}\"\n\nIterations: {state.get('iterations',0)}")
    ])
    try:
        routing = json.loads(response.content)
    except:
        routing = {"phase": "planning", "summary": "Starting planning", "disruption_detected": False}

    disruptions = list(state.get("disruptions", []))
    if routing.get("disruption_detected") and routing.get("disruption_params"):
        result = _apply_disruption(routing["disruption_type"], routing["disruption_params"])
        if "disruption" in result:
            disruptions.append(result["disruption"])

    # Preserve negotiation state when continuing a negotiation session
    continuing_negotiation = (
        state.get("phase") == "negotiation"
        and state.get("human_decision") == "negotiating"
        and state.get("negotiation_round", 0) > 0
    )

    # Load learned weights (only on fresh session start, not mid-negotiation)
    learned_weights  = state.get("learned_weights", {})
    learning_summary = state.get("learning_summary", "")
    if not continuing_negotiation:
        lw = compute_learned_weights()
        if lw.get("learned"):
            learned_weights  = lw["weights"]
            learning_summary = (
                f"Learned from {lw['sessions_used']} sessions — "
                f"top strategy: {lw['top_strategy']}, "
                f"adjustments: {'; '.join(lw['adjustments']) or 'none'}"
            )

    return {
        "planning_context":    context,
        "disruptions":         disruptions,
        "phase":               "negotiation" if continuing_negotiation else routing.get("phase", "planning"),
        "replan_reason":       routing.get("replan_reason", ""),
        "iterations":          state.get("iterations", 0) + 1,
        "negotiation_round":   state.get("negotiation_round", 0) if continuing_negotiation else 0,
        "negotiation_history": state.get("negotiation_history", []) if continuing_negotiation else [],
        "tradeoff_proposals":  state.get("tradeoff_proposals", []) if continuing_negotiation else [],
        "schedules":           state.get("schedules", {}) if continuing_negotiation else {},
        "recommendation":      state.get("recommendation", "") if continuing_negotiation else "",
        "best_strategy":       state.get("best_strategy", "") if continuing_negotiation else "",
        "kpi_summary":         state.get("kpi_summary", {}) if continuing_negotiation else {},
        "learned_weights":     learned_weights,
        "learning_summary":    learning_summary,
        "messages":            [AIMessage(content=f"[Orchestrator] {routing.get('summary', '')}")]
    }




# ─────────────────────────────────────────────────────────────────────────────
# NODE 0 — Watchdog
# Runs at session start. Reads disruption history, surfaces patterns,
# warns the planner before planning begins.
# ─────────────────────────────────────────────────────────────────────────────
WATCHDOG_SYSTEM = """You are a plant operations watchdog for an industrial scheduling system.
You have analysed disruption patterns from past planning sessions.

Write a concise pre-session briefing for the planner (max 5 bullet points).
Each bullet must:
- Name the specific pattern (line ID, product ID, shift name)
- State the frequency or evidence
- Give one concrete preventive action

Be direct. Use operator language. No AI framing.
End with: "SESSION RISK: HIGH / MEDIUM / LOW" based on pattern severity."""


def watchdog_node(state: PlanningState) -> dict:
    """
    Analyses past disruption patterns and warns the planner at session start.
    """
    analysis = analyse_disruption_patterns()

    # No history yet — skip silently
    if not analysis.get("has_history") or analysis.get("pattern_count", 0) == 0:
        return {
            "phase":    state.get("phase", "intake"),
            "messages": [AIMessage(content="[Watchdog] No disruption history yet — clean session.")]
        }

    patterns = analysis["patterns"]
    high     = analysis["high_severity"]
    medium   = analysis["medium_severity"]
    sessions = analysis["sessions_analysed"]

    # Build context for LLM
    response = LLM.invoke([
        SystemMessage(content=WATCHDOG_SYSTEM),
        HumanMessage(content=f"""
Disruption history analysed: {sessions} past sessions, {analysis['total_events']} total events.

Detected patterns:
{json.dumps(patterns, indent=2)}

High severity: {high}
Medium severity: {medium}
""")
    ])

    briefing = response.content

    # Format final message
    risk_level = "HIGH" if high >= 2 else "MEDIUM" if high >= 1 or medium >= 2 else "LOW"
    msg = f"[Watchdog] Pre-session pattern alert ({sessions} sessions analysed)\n\n{briefing}"

    return {
        "phase":    state.get("phase", "intake"),
        "messages": [AIMessage(content=msg)],
    }

# ─────────────────────────────────────────────────────────────────────────────
# NODE 1b — Prioritisation
# Reasons over order urgency, constraints, and inventory to produce a
# ranked order list the planner node uses instead of the raw CSV sort.
# ─────────────────────────────────────────────────────────────────────────────
PRIORITISATION_SYSTEM = """You are an industrial production planning expert.
You will receive enriched order data with urgency scores, inventory levels,
and line constraints. Produce a prioritised order list with reasoning.

Return ONLY a JSON object:
{
  "ranked_order_ids": ["ORD0001", "ORD0027", ...],  // all orders, highest priority first
  "reasoning": [
    {"order_id": "ORD0001", "rank": 1, "signal": "CRITICAL|HIGH|MEDIUM|LOW",
     "reason": "one sentence — specific numbers, not generic labels"}
  ],
  "summary": "2-3 sentence overall prioritisation rationale"
}

Prioritisation signals (use ALL of these, not just the CSV priority field):
- urgency_ratio > 0.8  → CRITICAL (production barely fits in window)
- urgency_ratio > 0.4  → HIGH
- capable_lines == 1   → bump up 1 level (only one line can run this — bottleneck risk)
- inventory_coverage_pct < 100 → flag as AT RISK, deprioritise unless urgent
- blocking_risk == true → warn, consider after better-stocked orders
- customer repeat value → prefer customers with more orders in the session

Never ignore the urgency_ratio in favour of the raw priority field.
Always mention the specific number that drove the decision."""


def prioritisation_node(state: PlanningState) -> dict:
    """
    Reasons over order data and produces a ranked list for the planner.
    """
    ctx = get_order_prioritisation_context()

    response = LLM.invoke([
        SystemMessage(content=PRIORITISATION_SYSTEM),
        HumanMessage(content=f"""
Enriched order data:
{json.dumps(ctx['orders'], indent=2)}

Summary signals:
{json.dumps(ctx['summary'], indent=2)}

Planning start: {ctx['planning_start']}
""")
    ])

    try:
        parsed = json.loads(response.content)
    except Exception:
        # Fallback: use urgency-sorted order from the tool itself
        parsed = {
            "ranked_order_ids": [o["order_id"] for o in ctx["orders"]],
            "reasoning": [
                {"order_id": o["order_id"], "rank": i+1,
                 "signal": "CRITICAL" if o["urgency_ratio"] > 0.8 else "HIGH" if o["urgency_ratio"] > 0.4 else "MEDIUM",
                 "reason": f"urgency_ratio={o['urgency_ratio']}, {o['capable_lines']} capable lines, {o['inventory_coverage_pct']}% stock coverage"}
                for i, o in enumerate(ctx["orders"])
            ],
            "summary": "Fallback: orders ranked by urgency ratio."
        }

    # Build a readable summary for the chat panel
    top5 = parsed.get("reasoning", [])[:5]
    reasoning_text = "\n".join(
        f"  #{r['rank']} {r['order_id']} [{r['signal']}] — {r['reason']}"
        for r in top5
    )
    summary = parsed.get("summary", "")
    msg = f"[Prioritisation]\n\n{summary}\n\nTop orders:\n{reasoning_text}\n  ... ({len(parsed.get('ranked_order_ids',[]))} total)"

    return {
        "phase":                    "planning",
        "ranked_order_ids":         parsed.get("ranked_order_ids", []),
        "prioritisation_reasoning": parsed.get("reasoning", []),
        "messages":                 [AIMessage(content=msg)],
    }

# ─────────────────────────────────────────────────────────────────────────────
# NODE 2 — Planner
# ─────────────────────────────────────────────────────────────────────────────
PLANNER_SYSTEM = """You are a production planning agent. Write a short planning note (3-4 sentences):
1. Which schedule is recommended and the key tradeoff made
2. Top risk the planner should know about
3. Key assumption made by the engine"""


def planner_node(state: PlanningState) -> dict:
    # Use agent-reasoned order ranking if available, else default strategies
    ranked_ids = state.get("ranked_order_ids", [])
    if ranked_ids and not state.get("disruptions"):
        from data_loader import load_data, PLANNING_START, PLANNING_END
        from scheduler import GreedyScheduler
        from kpi_evaluator import KPIEvaluator
        import pandas as pd
        data   = load_data()
        orders = data["orders"]
        # Reorder DataFrame according to agent ranking
        id_to_idx = {oid: i for i, oid in enumerate(ranked_ids)}
        orders = orders.copy()
        orders["_rank"] = orders["order_id"].map(id_to_idx).fillna(999)
        agent_sorted = orders.sort_values("_rank").drop(columns=["_rank"])
        # Run agent-ranked schedule + default scenarios for comparison
        scheduler  = GreedyScheduler(data, PLANNING_START, PLANNING_END)
        evaluator  = KPIEvaluator()
        agent_sched = scheduler.run(agent_sorted, name="Agent priority")
        base_scheds = scheduler.run_scenarios(orders, n=3)
        all_scheds  = [agent_sched] + base_scheds
        scored      = evaluator.rank(all_scheds)
        st._schedule_store = {s.schedule.name: s.schedule for s in scored}
        st._scored_store   = scored
        result = {
            "ranked_schedules": [
                {"rank": s.rank, "name": s.schedule.name, "score": s.score,
                 "kpis": s.schedule.kpis, "strengths": s.strengths, "weaknesses": s.weaknesses}
                for s in scored
            ],
            "comparison_table": evaluator.comparison_table(scored),
            "recommendation":   evaluator.recommendation_text(scored),
            "best_strategy":    scored[0].schedule.name,
            "best_score":       scored[0].score,
        }
    elif state.get("disruptions"):
        result = dis.replan_after_disruption(n_scenarios=3)
    else:
        result = st.run_all_scenarios()

    # Re-score with learned weights if available
    learned = state.get("learned_weights", {})
    if learned and result.get("ranked_schedules"):
        from kpi_evaluator import KPIEvaluator
        evaluator = KPIEvaluator(weights=learned)
        schedules_list = [st._schedule_store[s["name"]]
                          for s in result["ranked_schedules"]
                          if s["name"] in st._schedule_store]
        if schedules_list:
            rescored = evaluator.rank(schedules_list)
            result["ranked_schedules"] = [
                {"rank": s.rank, "name": s.schedule.name, "score": s.score,
                 "kpis": s.schedule.kpis, "strengths": s.strengths, "weaknesses": s.weaknesses}
                for s in rescored
            ]
            result["comparison_table"] = evaluator.comparison_table(rescored)
            result["recommendation"]   = evaluator.recommendation_text(rescored)
            result["best_strategy"]    = rescored[0].schedule.name

    note = LLM.invoke([
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=f"Scheduling results:\n{result.get('comparison_table','')}\n\nDisruptions: {json.dumps(state.get('disruptions',[]))}\n\nPlanner request: \"{state.get('human_input','')}\"")
    ]).content

    return {
        "schedules":     result,
        "best_strategy": result.get("best_strategy", ""),
        "phase":         "evaluation",
        "messages":      [AIMessage(content=f"[Planner] {note}")]
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3 — Evaluator
# ─────────────────────────────────────────────────────────────────────────────
EVALUATOR_SYSTEM = """You are the evaluator for an industrial planning system.
Write a concise planner briefing using this exact structure:

RECOMMENDATION: [plan name]

WHY THIS PLAN:
• [reason — business impact language]
• [reason]

RISKS TO WATCH:
• [top 1-2 risks]

ASSUMPTIONS MADE:
• [key assumption to verify]

ACTION REQUIRED:
[One sentence — tell planner to review tradeoff proposals below]

Under 150 words. No AI jargon."""


def evaluator_node(state: PlanningState) -> dict:
    schedules = state.get("schedules", {})
    ranked    = schedules.get("ranked_schedules", [])
    best      = ranked[0] if ranked else {}

    briefing = LLM.invoke([
        SystemMessage(content=EVALUATOR_SYSTEM),
        HumanMessage(content=f"Ranked schedules:\n{schedules.get('comparison_table','')}\n\nBest KPIs:\n{json.dumps(best.get('kpis',{}))}\n\nDisruptions: {json.dumps(state.get('disruptions',[]))}")
    ]).content

    return {
        "recommendation": briefing,
        "kpi_summary":    best.get("kpis", {}),
        "phase":          "negotiation",
        "messages":       [AIMessage(content=f"[Evaluator] Recommendation ready.")]
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 4 — Negotiation
# Replaces the old human_review_node.
# First pass: proposes tradeoffs.
# Subsequent passes: interprets response, runs what-ifs, or closes out.
# ─────────────────────────────────────────────────────────────────────────────
NEGOTIATION_SYSTEM = """You are a planning negotiator for an industrial scheduling system.

You have KPI data for all candidate schedules. Your job is to help the planner get 
the most value from the scheduling options through dialogue.

Return ONLY a JSON object with one of these actions:

ACTION: "propose" — generate tradeoff proposals (first turn or after a what-if)
{
  "action": "propose",
  "proposals": [
    {
      "id": "P1",
      "question": "exact yes/no question with specific numbers",
      "if_yes": "what changes if planner says yes",
      "if_no": "what stays the same",
      "schedule_if_yes": "name of schedule to activate"
    }
  ],
  "context": "one sentence situation summary",
  "final": false
}

ACTION: "accept_proposal" — planner accepted a specific tradeoff, run what-if
{
  "action": "accept_proposal",
  "proposal_id": "P1",
  "what_if_constraint": "minimize_changeover|minimize_lateness|maximize_throughput|protect_customer|protect_orders|free_line",
  "what_if_value": "parameter if needed",
  "response_text": "short confirmation",
  "final": false
}

ACTION: "approve" — planner is satisfied, close out
{
  "action": "approve",
  "proposal_id": null,
  "response_text": "confirmation message",
  "final": true
}

Rules for proposals:
- Always use exact numbers from the KPI data ("402 min less changeover", not "less changeover")
- Each proposal must be answerable yes/no
- Maximum 2 proposals per round
- If planner says yes to a proposal, run a what-if scenario
- If planner says no to all, ask for approval
- After 3 rounds, close out with best available plan"""


def negotiation_node(state: PlanningState) -> dict:
    schedules   = state.get("schedules", {})
    ranked      = schedules.get("ranked_schedules", [])
    history     = list(state.get("negotiation_history", []))
    n_round     = state.get("negotiation_round", 0)
    human_input = state.get("human_input", "")
    proposals   = state.get("tradeoff_proposals", [])

    # Check for explicit approval first — even at max rounds
    approve_keywords = ["approve","go ahead","looks good","let's go with","go with the","confirm the plan","ok let's go"]
    if any(k in human_input.lower() for k in approve_keywords) and n_round > 0:
        final_strategy = state.get("best_strategy", ranked[0]["name"] if ranked else "")
        msg = f"[Negotiation] Plan approved.\n\n**Final plan: {final_strategy}** — locked in and ready for production."
        return {
            "human_decision":    "approved",
            "phase":             "approved",
            "negotiation_round": n_round,
            "messages":          [AIMessage(content=msg)]
        }

    # Force close after max rounds
    if n_round >= MAX_NEGOTIATION_ROUNDS:
        best = state.get("best_strategy", ranked[0]["name"] if ranked else "")
        msg  = f"[Negotiation] Maximum rounds reached. Finalising with **{best}**.\n\nSay \'approve\' to lock in the plan."
        return {
            "human_decision":   "negotiating",
            "phase":            "negotiation",
            "negotiation_round": n_round,
            "messages":         [AIMessage(content=msg)]
        }

    # Build context for LLM
    comparison = schedules.get("comparison_table", "")
    kpi_best   = ranked[0].get("kpis", {}) if ranked else {}

    history_text = ""
    if history:
        history_text = "\nNegotiation history:\n" + "\n".join(
            f"  Round {i+1}: Proposed '{h.get('question','')}' → Planner: '{h.get('response','')}'"
            for i, h in enumerate(history)
        )

    what_if_results = ""
    if n_round > 0 and history:
        last = history[-1]
        if last.get("what_if_result"):
            what_if_results = f"\nWhat-if result:\n{json.dumps(last['what_if_result'], indent=2)}"

    response = LLM.invoke([
        SystemMessage(content=NEGOTIATION_SYSTEM),
        HumanMessage(content=f"""
Schedule comparison:
{comparison}

Best plan KPIs: {json.dumps(kpi_best)}
Current recommendation: {state.get('best_strategy','')}
Negotiation round: {n_round + 1} of {MAX_NEGOTIATION_ROUNDS}
{history_text}
{what_if_results}

Planner says: "{human_input}"
Active proposals: {json.dumps(proposals)}
""")
    ])

    try:
        parsed = json.loads(response.content)
    except:
        parsed = {"action": "approve", "response_text": "Plan approved.", "final": True}

    action = parsed.get("action", "approve")
    updates = {}

    # ── Handle each action ────────────────────────────────────────────────────

    if action == "propose":
        new_proposals = parsed.get("proposals", [])
        context       = parsed.get("context", "")

        proposal_text = f"[Negotiation — Round {n_round + 1}]\n\n{state.get('recommendation','')}\n\n---\n\n{context}\n\n**Tradeoff proposals:**\n"
        for p in new_proposals:
            proposal_text += f"\n**{p['id']}** — {p['question']}\n  → Yes: {p['if_yes']}\n  → No:  {p['if_no']}\n"
        proposal_text += "\nReply with P1, P2, approve, or ask a question."

        history.append({"round": n_round + 1, "proposals": new_proposals, "response": "", "what_if_result": None})
        updates = {
            "tradeoff_proposals":  new_proposals,
            "negotiation_history": history,
            "negotiation_round":   n_round + 1,
            "human_decision":      "negotiating",
            "phase":               "negotiation",
            "messages":            [AIMessage(content=proposal_text)]
        }

    elif action == "accept_proposal":
        constraint = parsed.get("what_if_constraint", "")
        value      = parsed.get("what_if_value", "")
        conf_text  = parsed.get("response_text", "Running scenario...")

        # Run the what-if
        what_if = {}
        if constraint:
            what_if = st.run_what_if_scenario(constraint, value)

        # Record in history
        if history:
            history[-1]["response"]      = human_input
            history[-1]["what_if_result"] = what_if

        # Update best strategy if what-if is better
        new_best = state.get("best_strategy", "")
        if what_if.get("name") and what_if.get("score", 0) > state.get("kpi_summary", {}).get("score", 0):
            new_best = what_if["name"]

        what_if_summary = ""
        if what_if and not what_if.get("error"):
            k = what_if.get("kpis", {})
            what_if_summary = (
                f"\n\n**What-if result: {what_if.get('name','')}** (score {what_if.get('score',0):.0f})\n"
                f"Late orders: {k.get('late_orders','?')} | "
                f"Throughput: {k.get('throughput_kg',0):,.0f} kg | "
                f"Changeover: {k.get('total_changeover_min','?')} min | "
                f"Utilisation: {k.get('avg_utilization_pct','?')}%"
            )

        msg = f"[Negotiation] {conf_text}{what_if_summary}\n\nWant to approve this plan, see more options, or go back to the original?"

        updates = {
            "negotiation_history": history,
            "negotiation_round":   n_round + 1,
            "best_strategy":       new_best,
            "human_decision":      "negotiating",
            "phase":               "negotiation",
            "messages":            [AIMessage(content=msg)]
        }

    elif action == "approve":
        final_strategy = state.get("best_strategy", ranked[0]["name"] if ranked else "")

        # Determine last what-if and proposal for learning
        last_what_if = None
        last_proposal = None
        for h in reversed(history):
            if h.get("what_if_result") and not last_what_if:
                last_what_if = h["what_if_result"].get("name","")
            for p in h.get("proposals", []):
                if not last_proposal:
                    last_proposal = p.get("id")

        save_session_outcome(
            final_strategy    = final_strategy,
            approved_kpis     = state.get("kpi_summary", {}),
            negotiation_rounds= n_round,
            tradeoff_accepted = last_proposal,
            what_if_used      = last_what_if,
            disruptions_count = len(state.get("disruptions", [])),
        )

        msg = f"[Negotiation] {parsed.get('response_text', 'Plan approved.')}\n\n**Final plan: {final_strategy}** — locked in and ready for production."
        updates = {
            "human_decision":   "approved",
            "phase":            "approved",
            "negotiation_round": n_round,
            "messages":         [AIMessage(content=msg)]
        }

    return updates


# ─────────────────────────────────────────────────────────────────────────────
# Internal helper
# ─────────────────────────────────────────────────────────────────────────────
def _apply_disruption(d_type: str, params: dict) -> dict:
    try:
        if d_type == "machine_down":    return dis.apply_machine_down(**params)
        if d_type == "rush_order":      return dis.apply_rush_order(**params)
        if d_type == "inventory_cut":   return dis.apply_inventory_cut(**params)
        if d_type == "order_cancel":    return dis.apply_order_cancel(**params)
    except Exception as e:
        return {"error": str(e)}
    return {}