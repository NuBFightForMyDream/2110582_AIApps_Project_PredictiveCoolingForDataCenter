"""The answer in a few short lines, for people (the dashboard). Built only from verified evidence, like the S5 statement.

`short_summary(result, fallback_sp)` returns (topic, text) pairs: first ("head", what to do), then one line per reason.
Lines that would only say "all fine" are left out; the dashboard's status chips already show those checks.
"""
from .models import CaseResult

RULE_SHORT = {
    "R1_missing_data": "R1 (missing sensor data)",
    "R2_unfamiliar_conditions": "R2 (conditions never seen in training)",
    "R3_too_hot_now": "R3 (a rack close to 27 °C)",
    "R4_rate_or_range_limit": "R4 (at most 1 °C per step)",
    "R5_equipment_constraint": "R5 (hardware problem)",
    "R6_untrusted_data": "R6 (untrusted data)",
}


def _words(code: str, device: str = "") -> str:
    """BEARING_WEAR -> 'bearing wear'; CRAH_TRIPPED on CRAH-1 -> 'tripped' (no repeated device type)."""
    words = code.lower().split("_")
    if device and len(words) > 1 and words[0] == device.split("-")[0].lower():
        words = words[1:]
    return " ".join(words)


def _hardware(eq: dict | None) -> list[tuple[str, str]]:
    if not eq or eq["overall"] == "ok":
        return []
    serious = [f for f in eq["findings"] if f["severity"] in ("warning", "critical")] or eq["findings"]
    found = ", ".join(f"{f['device']} {_words(f['code'], f['device'])}" for f in serious[:3])
    limit = {"no_raise": " → no warmer than now", "fallback": " → no warmer than the safe setpoint"}.get(eq["constraint"], "")
    return [("hardware", f"Hardware {eq['overall']}: {found}{limit}")]


def _security(sec: dict | None) -> list[tuple[str, str]]:
    if not sec or not sec["findings"]:
        return []
    f = sec["findings"][0]
    return [("security", f"{_words(f['code']).capitalize()}: {f['detail']}")]


def _now_and_risk(ev: dict) -> list[tuple[str, str]]:
    s, hold = ev["state"], ev["forecast_hold"]
    peak = max(hold["with_safety_margin_c"])
    return [("now", f"Now: hottest rack {s['hottest_rack']} is {s['hottest_inlet_c']:.1f} °C, "
                    f"{s['headroom_to_limit_c']:.1f} °C below the limit"),
            ("risk", f"If we keep {hold['hold_setpoint_c']:g} °C: up to {peak:.1f} °C in the next hour, "
                     + ("safe" if hold["holding_is_safe"] else "too close to the limit"))]


def short_summary(r: CaseResult, fallback_sp: float) -> list[tuple[str, str]]:
    ev, rec, now = r.evidence, r.recommended_setpoint, r.setpoint_in_use
    hw, sec = _hardware(ev.get("equipment")), _security(ev.get("security"))
    provider = next((c.split("_")[0].capitalize() for c in r.reason_codes if c.endswith("_NOT_CONFIGURED")), None)
    if provider:
        key = {"Gemini": "GEMINI_API_KEY", "Claude": "ANTHROPIC_API_KEY"}.get(provider, "the API key")
        return [("head", f"No answer: the {provider} API key is not set"),
                ("action", f"Set {key} in the secrets, or choose Offline under Options")]
    if r.status == "security_alert" and "PROMPT_INJECTION_BLOCKED" in r.reason_codes:
        found = ", ".join(m["category"] for m in r.security.get("request_screen", {}).get("matches", []))
        return [("head", "Question blocked: it looks like a prompt injection"),
                ("security", f"G1 found: {found}"), ("action", "Rephrase it as a question about the room")]
    if r.status == "security_alert" and rec is not None:
        return [("head", f"No AI answer: the sensor data cannot be trusted. Use {rec:g} °C this step"),
                *sec, ("safety", f"R6: never warmer than now or than the safe {fallback_sp:g} °C"),
                ("action", "Alert the security team"), *hw]
    if r.status == "insufficient_data" and rec is not None:
        missing = [c.split(":", 1)[1] for c in r.reason_codes if c.startswith("MISSING_SENSOR:")]
        other = [_words(c) for c in r.reason_codes if not c.startswith("MISSING_SENSOR:")]
        problem = (f"Sensors {', '.join(missing)} are not reporting" if missing else "") + \
                  ("; " if missing and other else "") + ", ".join(other)
        return [("head", f"No AI answer: sensor data is missing. Use {rec:g} °C this step"),
                ("data", problem), ("safety", f"R1: head back to the safe {fallback_sp:g} °C, 1 °C per step"), *hw, *sec]
    if r.decision == "upgrade_plan":
        advice = ev["upgrades"]
        quick = advice["options"][0]
        biggest = max(advice["options"], key=lambda o: o["saved_kwh_yr"] or 0)
        lines = [("head", "Upgrade plan: fix the equipment first, then upgrade")]
        if advice["maintenance_first"]:
            lines.append(("fix", "Fix first: " + ", ".join(m["device"] for m in advice["maintenance_first"][:3])
                          + " (details below)"))
        lines += [("payback", f"Fastest payback: {quick['title']}, {quick['payback_years']:g} years"),
                  ("saving", f"Largest saving: {biggest['title']}, {biggest['saved_facility_pct']:.1f} % of facility "
                             f"energy ({biggest['saved_thb_yr']:,.0f} THB a year)")]
        return lines + sec
    if r.status == "completed" and r.mode == "analyze":
        return [("head", "Analysis only: no setpoint change proposed"), *_now_and_risk(ev), *hw, *sec]
    if r.status == "completed" and rec is not None:
        m, rules = ev["mpc"], ev["safety"]["rules_fired"]
        direction = "Lower" if now is not None and rec < now else "Raise"
        head = {"change": f"{direction} the setpoint from {now:g} °C to {rec:g} °C now",
                "no_change": f"Keep the setpoint at {rec:g} °C",
                "max_cooling": f"Cool to {rec:g} °C now: no plan stays safe"}[r.decision]
        plan = " → ".join(f"{v:g}" for v in r.plan)
        if m["safe_plans"] == 0:
            plan_line = f"None of the {m['plans_tried']} plans stays below 27 °C: maximum cooling"
        elif m["safe_plans"] == m["plans_tried"]:
            plan_line = f"Best plan: {plan} °C, the cheapest of all {m['plans_tried']} plans (all safe)"
        else:
            plan_line = f"Best plan: {plan} °C, the cheapest of {m['safe_plans']} safe plans (out of {m['plans_tried']})"
        lines = [("head", head), *_now_and_risk(ev), ("plan", plan_line)]
        if rules:
            names = " and ".join(RULE_SHORT.get(x, x) for x in rules)
            lines.append(("safety", f"Safety: {names} kept {rec:g} °C instead of {r.plan[0]:g} °C"
                          if r.plan and r.plan[0] != rec else f"Safety: {names} apply"))
        return lines + hw + sec
    return [("head", r.explanation)]
