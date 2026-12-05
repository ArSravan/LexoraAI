"""The look of Lexora AI: one stylesheet and a few small HTML widgets (confidence meter, verification stamp, check chips,
pipeline timeline, quote block). Pure functions that return strings, so they are testable without a browser.

Rule: every piece of text that comes from a document, a question or the model goes through ``esc`` before it is put into HTML.
The colours name what they mean: green is verified, amber is partial, red is refused or failed, gold is the brand.
"""
from __future__ import annotations

import html

INK, PAPER, SAND, LINE = "#1B2430", "#FBF8F1", "#F1EBDD", "#E3D9C3"
GOLD, GREEN, AMBER, RED, SLATE = "#B8741A", "#1E7F5C", "#B7791F", "#B3412F", "#5B6573"

CSS = f"""
<style>
.stApp {{ background: radial-gradient(1100px 380px at 88% -8%, rgba(184,116,26,.11), transparent 62%), {PAPER}; }}
h1, h2, h3, .lx-serif {{ font-family: Georgia, 'Iowan Old Style', 'Palatino Linotype', 'Book Antiqua', serif; letter-spacing: .1px; }}
h1 {{ font-weight: 700; }}
[data-testid="stMetric"] {{ background:#fff; border:1px solid {LINE}; border-radius:12px; padding:12px 16px; }}
[data-testid="stMetricValue"] {{ font-family: Georgia, serif; }}
[data-testid="stExpander"] {{ border:1px solid {LINE}; border-radius:12px; background: rgba(255,255,255,.55); }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:14px; }}
.stButton > button, .stDownloadButton > button {{ border-radius:999px; border:1px solid {LINE}; }}
.stButton > button[kind="primary"] {{ background:{GOLD}; border-color:{GOLD}; }}
.lx-brand {{ display:flex; align-items:center; gap:.6rem; margin:.2rem 0 .1rem; }}
.lx-brand .mark {{ width:36px; height:36px; border-radius:10px; background:linear-gradient(135deg,{GOLD},#E0A248); color:#fff;
  display:flex; align-items:center; justify-content:center; font-family:Georgia,serif; font-weight:700; font-size:1.25rem; }}
.lx-brand .name {{ font-family:Georgia,serif; font-size:1.35rem; font-weight:700; color:#fff; line-height:1; }}
.lx-brand .tag {{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#C9B58A; }}
.lx-hero {{ background:linear-gradient(120deg,{INK} 0%,#26364D 100%); color:#F7F1E3; border-radius:18px; padding:26px 30px; margin:0 0 1rem;
  border-bottom:4px solid {GOLD}; }}
.lx-hero .kicker {{ font-size:.74rem; letter-spacing:.16em; text-transform:uppercase; color:#E0A248; margin-bottom:.35rem; }}
.lx-hero .title {{ font-family:Georgia,serif; font-size:2.0rem; line-height:1.15; font-weight:700; margin:0 0 .4rem; color:#FFF8E8; }}
.lx-hero .sub {{ font-size:1.0rem; color:#D9D2C0; max-width:46rem; margin:0; }}
.lx-banner {{ border:1px solid #E7C98F; background:#FFF6E0; color:#5A3E0B; border-radius:12px; padding:9px 14px; font-size:.9rem; margin:0 0 .8rem; }}
.lx-meter {{ display:flex; align-items:center; gap:10px; margin:.1rem 0 .5rem; flex-wrap:wrap; }}
.lx-meter .label {{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:{SLATE}; }}
.lx-meter .bar {{ display:flex; gap:4px; }}
.lx-meter .seg {{ width:46px; height:9px; border-radius:6px; background:{LINE}; }}
.lx-meter .seg.on-HIGH {{ background:{GREEN}; }} .lx-meter .seg.on-MEDIUM {{ background:{AMBER}; }} .lx-meter .seg.on-LOW {{ background:{RED}; }}
.lx-meter .value {{ font-family:Georgia,serif; font-weight:700; font-size:1.05rem; }}
.lx-meter .value.HIGH {{ color:{GREEN}; }} .lx-meter .value.MEDIUM {{ color:{AMBER}; }} .lx-meter .value.LOW, .lx-meter .value.REFUSED {{ color:{RED}; }}
.lx-stamp {{ display:inline-block; font-size:.68rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; padding:2px 8px;
  border:1.5px solid currentColor; border-radius:6px; transform:rotate(-2deg); margin-right:8px; }}
.lx-stamp.VERIFIED {{ color:{GREEN}; }} .lx-stamp.PARTIAL {{ color:{AMBER}; }} .lx-stamp.UNVERIFIED, .lx-stamp.FABRICATED {{ color:{RED}; }}
.lx-cite {{ margin:.15rem 0 .55rem; }}
.lx-cite .where {{ font-weight:600; }}
.lx-quote {{ border-left:3px solid {GOLD}; background:rgba(184,116,26,.07); padding:7px 12px; margin:.35rem 0; font-style:italic; border-radius:0 8px 8px 0; }}
.lx-chips {{ display:flex; flex-wrap:wrap; gap:5px; margin-top:.25rem; }}
.lx-chip {{ font-size:.74rem; padding:2px 8px; border-radius:999px; background:#fff; border:1px solid {LINE}; white-space:nowrap; }}
.lx-chip.bad {{ border-color:{RED}; color:{RED}; }}
.lx-pipe {{ display:flex; gap:0; margin:.4rem 0 .2rem; flex-wrap:wrap; }}
.lx-pipe .step {{ flex:1 1 130px; min-width:120px; padding:8px 12px; background:#fff; border:1px solid {LINE}; border-left-width:0; }}
.lx-pipe .step:first-child {{ border-left-width:1px; border-radius:12px 0 0 12px; }} .lx-pipe .step:last-child {{ border-radius:0 12px 12px 0; }}
.lx-pipe .name {{ font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:{SLATE}; }}
.lx-pipe .note {{ font-size:.86rem; font-weight:600; }}
.lx-pipe .step.ok {{ border-top:3px solid {GREEN}; }} .lx-pipe .step.warn {{ border-top:3px solid {AMBER}; }}
.lx-pipe .step.stop {{ border-top:3px solid {RED}; }} .lx-pipe .step.skip {{ border-top:3px solid {LINE}; opacity:.6; }}
.lx-try {{ font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:{SLATE}; margin:.2rem 0 .3rem; }}
</style>
"""


def esc(value) -> str:
    """HTML-escape any value (text from a document, a question or the model must never reach the page unescaped)."""
    return html.escape(str(value), quote=True)


def brand() -> str:
    return ('<div class="lx-brand"><div class="mark">L</div><div><div class="name">Lexora</div>'
            '<div class="tag">Every answer has evidence</div></div></div>')


def hero(title: str, subtitle: str, kicker: str = "") -> str:
    return (f'<div class="lx-hero">{f"<div class=kicker>{esc(kicker)}</div>" if kicker else ""}'
            f'<div class="title">{esc(title)}</div><p class="sub">{esc(subtitle)}</p></div>')


def banner(text: str) -> str:
    return f'<div class="lx-banner">{esc(text)}</div>'


_LEVELS = ("LOW", "MEDIUM", "HIGH")


def meter(level: str) -> str:
    """Three segments for LOW / MEDIUM / HIGH; a refusal shows no segment lit and says INSUFFICIENT EVIDENCE."""
    if level in _LEVELS:
        lit = _LEVELS.index(level) + 1
        segs = "".join(f'<div class="seg {"on-" + level if i < lit else ""}"></div>' for i in range(3))
        return (f'<div class="lx-meter"><span class="label">Confidence</span><div class="bar">{segs}</div>'
                f'<span class="value {level}">{esc(level)}</span></div>')
    segs = '<div class="seg"></div>' * 3
    return (f'<div class="lx-meter"><span class="label">Confidence</span><div class="bar">{segs}</div>'
            f'<span class="value REFUSED">{esc(level)}</span></div>')


def stamp(status: str) -> str:
    cls = status if status in ("VERIFIED", "PARTIAL", "UNVERIFIED", "FABRICATED") else "UNVERIFIED"
    return f'<span class="lx-stamp {cls}">{esc(status)}</span>'


def checks(items: list[tuple[str, bool]]) -> str:
    """The six verification checks as chips: ``[('document', True), ...]``."""
    return '<div class="lx-chips">' + "".join(
        f'<span class="lx-chip{"" if ok else " bad"}">{"✅" if ok else "❌"} {esc(label)}</span>' for label, ok in items) + "</div>"


def quote_block(text: str) -> str:
    return f'<div class="lx-quote">“{esc(text)}”</div>'


def citation(label: str, status: str, quote: str, items: list[tuple[str, bool]]) -> str:
    return (f'<div class="lx-cite">{stamp(status)}<span class="where">{esc(label)}</span>{quote_block(quote)}{checks(items)}</div>')


def refusal_stage(result: dict) -> str:
    """Who said no: the evidence gate (before the model), the model itself, or the citation verifier (after it)."""
    reasons = (result.get("abstention") or {}).get("reasons", [])
    if any("could not be grounded" in r for r in reasons):
        return "verifier"
    if any("do not answer the question" in r for r in reasons):
        return "model"
    return "gate"


def pipeline(result: dict) -> str:
    """Retrieve, gate, generate, verify: what happened to this question, with the time of each stage."""
    t = result.get("timings", {})
    retr = t.get("retrieval_s", 0) + t.get("rerank_s", 0)
    gen = t.get("generation_s", 0)
    steps: list[tuple[str, str, str]] = []                                  # (stage, class, note)
    if not result.get("use_retrieval", True):
        steps = [("Retrieve", "skip", "off"), ("Gate", "skip", "off"), ("Generate", "warn", f"{gen:.1f} s, ungrounded"),
                 ("Verify", "skip", "no citations")]
    else:
        steps.append(("Retrieve", "ok", f"{retr:.1f} s, {len(result.get('retrieved', []))} passages"))
        stage = refusal_stage(result) if result.get("abstained") else ""
        if stage == "gate":
            steps += [("Gate", "stop", "refused: not enough evidence"), ("Generate", "skip", "not called"), ("Verify", "skip", "not needed")]
        else:
            steps.append(("Gate", "ok", "enough evidence"))
            if result.get("abstained") and stage == "model":
                steps += [("Generate", "stop", f"{gen:.1f} s, model declined"), ("Verify", "skip", "not needed")]
            else:
                steps.append(("Generate", "ok", f"{gen:.1f} s"))
                claims = result.get("claims", [])
                ok = sum(1 for c in claims if c["status"] == "VERIFIED")
                retries = len(result.get("retry_log", []))
                note = f"{ok} of {len(claims)} claims verified" + (f", {retries} retry" if retries == 1 else f", {retries} retries" if retries else "")
                if stage == "verifier":
                    steps.append(("Verify", "stop", "refused: nothing could be verified"))
                else:
                    steps.append(("Verify", "ok" if claims and ok == len(claims) else "warn", note))
    return '<div class="lx-pipe">' + "".join(
        f'<div class="step {cls}"><div class="name">{esc(name)}</div><div class="note">{esc(note)}</div></div>' for name, cls, note in steps) + "</div>"
