"""Stage 7 - Honest reporting. Renders REPORT.md from the run's artifacts."""
from __future__ import annotations

from datetime import datetime


def _pct(b: dict) -> str:
    if not b["n"]:
        return "n/a"
    return f"{b['pass_rate']:.0%} ({b['passed']}/{b['n']}, 95% CI {b['ci95'][0]:.0%}-{b['ci95'][1]:.0%})"


def render_report(c: dict) -> str:
    req, defn, hist, sc = c["requirements"], c["definition"], c["history"], c["final_scorecard"]
    base = hist[0]["scorecard"]
    L: list[str] = []
    L.append(f"# ForgeAI quality report: `{defn['name']}`")
    L.append(f"_Generated {datetime.now():%Y-%m-%d %H:%M}. Generator model `{c['models']['generator']}`, judge model `{c['models']['judge']}`._\n")
    L.append("## 1. Headline (read this first)")
    L.append(f"- **Held-out pass rate: {_pct(sc['holdout'])}**. These cases were never used to make any change, so this is the number to trust.")
    L.append(f"- Dev pass rate (used by the optimizer): {_pct(sc['dev'])}, baseline before optimisation {_pct(base['dev'])}.")
    L.append(f"- All {sc['overall']['n']} cases: {_pct(sc['overall'])}.")
    fails = [r for r in c["final_results"] if not r["passed"]]
    L.append(f"- **{len(fails)} case(s) still fail** (section 6). Optimiser stopped because: {c['stop_reason']}.")
    if sc["dev"]["n"] and sc["holdout"]["n"] and sc["dev"]["pass_rate"] - sc["holdout"]["pass_rate"] > 0.15:
        L.append("- WARNING: dev beats holdout by more than 15 points: the fixes may be partly overfitted to the dev cases.")
    L.append("- With this few cases the confidence intervals are wide; a difference of one or two cases is noise.\n")

    L.append("## 2. Groundability audit (what the documents cannot support)")
    g = c.get("groundability")
    if g:
        L.append("| Requested capability | Verdict | Detail |\n|---|---|---|")
        for it in g["items"]:
            det = it["evidence"][:90] + "..." if it["verdict"] == "supported" else (it["tool"] and f"tool: {it['tool']}") or it["reason"] or it["missing"]
            L.append(f"| {it['capability']} | **{it['verdict']}** | {det} {'; '.join(it['guard_notes'])} |")
        L.append("\nUnsupported items were written into the agent's must-refuse list and into the eval set as must-refuse cases.\n")

    L.append("## 3. The generated agent")
    L.append(f"- Retrieval: {defn['retrieval']}  \n  Rationale: {defn['provenance'].get('retrieval_rationale', '')}")
    if defn["tools"]:
        for t in defn["tools"]:
            L.append(f"- Tool **{t['name']}** attached. Evidence quoted from the brief: \"{t['evidence']}\"")
    else:
        L.append("- No tools attached (none were needed by the brief).")
    for r in defn["provenance"].get("tools_rejected", []):
        L.append(f"- Tool `{r['name']}` NOT attached: {r['why']}.")
    for p in defn["prompt_patches"]:
        L.append(f"- Learned rule {p['id']} (iteration {p['iteration']}, {p['category']}, {p.get('source', '')}): {p['rule']}")
    L.append("")

    L.append("## 4. Scorecard per iteration")
    L.append("| Iter | Change | Dev pass | Holdout pass | Decision |\n|---|---|---|---|---|")
    for h in hist:
        s = h["scorecard"]
        L.append(f"| {h['iteration']} | {h['label'][:110]} | {_pct(s['dev'])} | {_pct(s['holdout'])} | {h.get('decision', 'baseline')} |")
    L.append("\nBy case type (final):\n\n| Type | Pass |\n|---|---|")
    for t, b in sc["by_type"].items():
        L.append(f"| {t} | {_pct(b)} |")
    L.append("\nFailure categories (final): " + (", ".join(f"{k}: {v}" for k, v in sc["failures_by_category"].items()) or "none"))
    L.append(f"\nAverage per question: {sc['avg_latency_s']}s, {sc['avg_tokens']} tokens.\n")

    L.append("## 5. Change log")
    if c["changes"]:
        L.append("| Iter | Category | Change | Targeted | Fixed | Regressed elsewhere | Kept |\n|---|---|---|---|---|---|---|")
        for ch in c["changes"]:
            L.append(f"| {ch['iteration']} | {ch['category']} | {ch['what'][:90]} | {len(ch['target_cases'])} | {len(ch['fixed'])} | {len(ch['regressed_elsewhere'])} | {ch['kept']} |")
    else:
        L.append("No changes were needed or possible.")
    L.append("")

    L.append("## 6. What still fails, and why")
    if fails:
        L.append("| Case | Split | Type | Category | Why |\n|---|---|---|---|---|")
        for r in fails:
            L.append(f"| {r['case_id']} | {r['split']} | {r['type']} | {r['category']} | {'; '.join(r['reasons'])[:160]} |")
        L.append("\nExample questions: " + " | ".join(f"{r['case_id']}: {r['question'][:70]}" for r in fails[:4]))
    else:
        L.append("Nothing failed on this run. Treat that with suspicion: check the eval set is not too easy (section 7).")
    L.append("")

    L.append("## 7. How far to trust these numbers")
    cal = c.get("calibration")
    if cal:
        L.append(f"- **Judge self-test**: {cal['n_probes']} planted answers (correct, wrong numbers, fabricated extra claim, padded-but-correct). "
                 f"Raw judge accuracy {cal['raw_accuracy']:.0%}, with deterministic defences {cal['defended_accuracy']:.0%}. "
                 f"Padded-but-correct answers wrongly failed: {cal['verbosity_probes_wrongly_failed']}. "
                 f"{'Judge judged reliable: it can add failures.' if cal['reliable'] else 'Judge judged UNRELIABLE: LLM component disabled, scoring is deterministic only.'}")
    if c["models"]["generator"] == c["models"]["judge"]:
        L.append("- WARNING: judge and generator are the same model (self-preference bias possible). Set FORGE_JUDGE_MODEL to a different model family.")
    gl = c["eval_log"]
    L.append(f"- Eval set: {gl['total']} cases ({', '.join(f'{k}: {v}' for k, v in gl['accepted_by_type'].items())}); "
             f"{gl['rejected_count']} generated cases were rejected by verification (e.g. quote not in source). "
             f"{'Meets' if gl['meets_minimum_20'] else 'DOES NOT MEET'} the 20-case minimum.")
    L.append("- Test cases are generated by a small model and verified mechanically (quotes, facts, leak check, answerability check), but a few may still be flawed. A failing case is not proof the agent is wrong: read section 6.")
    L.append("- Deterministic fact matching is lexical, so a correct paraphrase can be marked wrong (false failure); the judge can rescue facts only when the numbers match.")
    L.append("- Retrieval is BM25 (lexical). Questions using synonyms absent from the documents will be missed; that shows up as `retrieval_miss`.\n")

    L.append("## 8. Cost")
    u = c["usage"]
    L.append(f"Total: {u['total']['calls']} model calls, {u['total']['tokens']} tokens, {u['total']['seconds']}s wall clock.")
    L.append("| Stage | Calls | Tokens | Latency (s) |\n|---|---|---|---|")
    for k, v in u["by_stage"].items():
        L.append(f"| {k} | {v['calls']} | {v['tokens']} | {v['latency_s']} |")
    if c.get("tournament"):
        L.append("\n## 9. Prompt tournament")
        L.append("| Style | Dev pass | Avg tokens | Winner |\n|---|---|---|---|")
        for t in c["tournament"]["candidates"]:
            L.append(f"| {t['style']} | {_pct(t['dev'])} | {t['avg_tokens']} | {'yes' if t['style'] == c['tournament']['winner'] else ''} |")
    return "\n".join(L) + "\n"
