"""
summarize.py — GenAI layer: Anthropic Claude for plain-English threat summaries.
Falls back gracefully to rule-based output if no API key is set.
"""
import os

SYSTEM_PROMPT = """You are an expert cybersecurity analyst assistant embedded in a SIEM dashboard.
Write concise, actionable incident summaries for security operations centre (SOC) analysts.

Always respond in exactly this format:

WHAT HAPPENED
[2-3 sentences describing the event factually]

WHY IT'S SUSPICIOUS
[Bullet the specific indicators — be precise, not generic]

RECOMMENDED ACTIONS
1. [Immediate step]
2. [Investigation step]
3. [Escalation/remediation step]

Keep total response under 200 words. Use plain English, no jargon overload."""


def build_prompt(event: dict, reasons: list, mitre: dict, risk_score: float) -> str:
    reason_text = "\n".join(f"  • {r}" for r in reasons) or "  • Anomaly detected by ML model"
    mitre_text  = (f"\nMITRE ATT&CK: {mitre.get('tactic','')} ({mitre.get('tactic_id','')}) "
                   f"— {mitre.get('technique','')}" if mitre else "")
    return f"""Analyze this suspicious security event and write an incident summary.

EVENT DETAILS:
  User:        {event.get('username','unknown')}
  Timestamp:   {str(event.get('timestamp','unknown'))[:19]}
  Source IP:   {event.get('src_ip','unknown')}
  Device:      {event.get('device','unknown')}
  Event Type:  {event.get('event_type','unknown')}
  Status:      {event.get('status','unknown')}
  Bytes TX:    {int(event.get('bytes_transferred',0)):,}
  Risk Score:  {risk_score:.0f}/100

TRIGGERED INDICATORS:
{reason_text}{mitre_text}

Write the incident summary now."""


def summarize_event(event: dict, reasons: list, mitre: dict, risk_score: float) -> str:
    """Call Claude Sonnet for a plain-English threat summary."""
    prompt = build_prompt(event, reasons, mitre, risk_score)
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    if not api_key:
        return _fallback_summary(event, reasons, risk_score,
                                 "Set your Anthropic API key in the sidebar for AI-powered summaries.")
    try:
        import anthropic
        client  = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[{"role":"user","content":prompt}],
        )
        return message.content[0].text.strip()
    except Exception as e:
        return _fallback_summary(event, reasons, risk_score, str(e)[:120])


def _fallback_summary(event: dict, reasons: list, risk_score: float, note: str = "") -> str:
    user       = event.get("username","unknown")
    ts         = str(event.get("timestamp",""))[:19]
    event_type = event.get("event_type","activity")
    src_ip     = event.get("src_ip","unknown")
    reason_bullets = "\n".join(f"  • {r}" for r in reasons[:4]) if reasons else "  • Anomalous ML pattern"

    return f"""WHAT HAPPENED
User '{user}' triggered a {event_type} event at {ts} from IP {src_ip}.
The neural network assigned a risk score of {risk_score:.0f}/100, flagging this as suspicious activity.

WHY IT'S SUSPICIOUS
{reason_bullets}

RECOMMENDED ACTIONS
1. Contact {user} directly to verify whether this activity was intentional.
2. Review all account activity for {user} over the past 24–48 hours.
3. If activity is unrecognized, lock the account immediately and escalate to the IR team.

---
[Rule-based summary — {note}]"""
