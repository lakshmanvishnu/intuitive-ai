import streamlit as st
import openai
import json
import os
import base64
from collections import defaultdict
from datetime import datetime

import psycopg2
import psycopg2.extras

st.set_page_config(page_title="Intuitive AI", layout="wide", page_icon="🧠")


# ── OpenAI client ──────────────────────────────────────────────────────────────

def get_client():
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets["OPENAI_API_KEY"]
        except Exception:
            pass
    return openai.OpenAI(api_key=api_key)


# ── Database ───────────────────────────────────────────────────────────────────

def _db_conn():
    url = os.getenv("DATABASE_URL")
    if not url:
        try:
            url = st.secrets["DATABASE_URL"]
        except Exception:
            pass
    if not url:
        st.error("DATABASE_URL is not set. Add it as an environment variable or in .streamlit/secrets.toml.")
        st.stop()
    return psycopg2.connect(url)


@st.cache_resource
def _init_db():
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS profiles (
                    name TEXT PRIMARY KEY,
                    data JSONB NOT NULL,
                    last_updated TIMESTAMPTZ DEFAULT NOW()
                )
            """)
        conn.commit()
    finally:
        conn.close()


_init_db()


# ── Profile I/O ────────────────────────────────────────────────────────────────

def _migrate(profile: dict) -> dict:
    """Apply backward-compat fixes to a loaded profile."""
    if profile.get("observations") and isinstance(profile["observations"][0], str):
        profile["observations"] = [
            {"text": o, "weight": 5, "source": ""} for o in profile["observations"]
        ]
    profile.setdefault("upload_history", [])
    return profile


def load_profile(name: str) -> dict:
    conn = _db_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT data FROM profiles WHERE name = %s", (name.lower().strip(),))
            row = cur.fetchone()
    finally:
        conn.close()

    if row:
        return _migrate(row["data"])

    return {
        "name": name.strip(),
        "observations": [],
        "free_text": [],
        "corrections": [],
        "synthesized_model": "",
        "chat_history": [],
        "upload_history": [],
        "last_updated": None,
    }


def save_profile(profile: dict):
    profile["last_updated"] = datetime.now().isoformat()
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO profiles (name, data, last_updated)
                VALUES (%s, %s, NOW())
                ON CONFLICT (name) DO UPDATE
                    SET data = EXCLUDED.data,
                        last_updated = NOW()
                """,
                (profile["name"].lower().strip(), psycopg2.extras.Json(profile)),
            )
        conn.commit()
    finally:
        conn.close()


# ── AI calls ───────────────────────────────────────────────────────────────────

def extract_observations(image_bytes: bytes, mime_type: str, user_label: str = "") -> list[str]:
    client = get_client()
    b64 = base64.b64encode(image_bytes).decode()
    label_clause = (
        f'\n\nThe person who uploaded this image describes it as: "{user_label}". '
        "Treat this as their subjective framing — let it inform how you interpret ambiguous details, "
        "but still report concrete observable facts."
    ) if user_label.strip() else ""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                },
                {
                    "type": "text",
                    "text": (
                        "List concrete observable details from this image — objects, books, posters, "
                        "tidiness, decor style, clothing, brands, food, anything that reveals interests, "
                        "lifestyle, or personality. Be specific. Don't moralize or sanitize. "
                        'Return ONLY valid JSON: {"observations": ["...", "..."]}'
                        + label_clause
                    ),
                },
            ],
        }],
        response_format={"type": "json_object"},
        max_tokens=800,
    )
    data = json.loads(resp.choices[0].message.content)
    return data.get("observations", [])


def _format_weighted_obs(observations: list) -> str:
    """Format a list of observation dicts grouped by weight, high to low."""
    groups = defaultdict(list)
    for o in observations:
        if isinstance(o, dict):
            groups[o.get("weight", 5)].append(o["text"])
        else:
            groups[5].append(o)
    lines = ["Image observations (grouped by user-assigned importance, 1–10):"]
    for w in sorted(groups.keys(), reverse=True):
        label = "high" if w >= 7 else ("medium" if w >= 4 else "low")
        lines.append(f"\n  Weight {w}/10 ({label} importance):")
        for text in groups[w]:
            lines.append(f"  - {text}")
    return "\n".join(lines)


def run_synthesis(profile: dict) -> str:
    client = get_client()
    parts = []
    if profile["observations"]:
        parts.append(_format_weighted_obs(profile["observations"]))
    if profile["free_text"]:
        parts.append("User's own words:\n" + "\n".join(f"- {t}" for t in profile["free_text"]))
    if profile["corrections"]:
        parts.append("Corrections / clarifications:\n" + "\n".join(f"- {c}" for c in profile["corrections"]))
    if not parts:
        return ""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                "Given these observations about a user, write a concise paragraph of working assumptions "
                "about their lifestyle, interests, and preferences. Weight scores (1–10) reflect how "
                "important each image is to the user — let higher-weighted items carry more influence. "
                "Commit to specific inferences — no hedging. Be direct and specific.\n\n"
                + "\n\n".join(parts)
            ),
        }],
        max_tokens=400,
    )
    return resp.choices[0].message.content.strip()


def run_isolated_synthesis(new_observations: list) -> str:
    """Narrative inferred from ONLY this batch of observations."""
    client = get_client()
    if not new_observations:
        return ""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                "Based only on the following image observations, write a concise paragraph describing "
                "what you can infer about this person's lifestyle, interests, and values. "
                "Weight scores reflect how much this aspect matters to the user — weight 10 is very central, "
                "weight 1 is minor or incidental. Commit to specific inferences.\n\n"
                + _format_weighted_obs(new_observations)
            ),
        }],
        max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


def run_delta_narrative(old_model: str, new_model: str, new_observations: list) -> str:
    """Describe how the cumulative user model shifted after this upload."""
    client = get_client()
    if not old_model:
        return "This is the first upload — no previous model to compare against."
    sample = "; ".join(
        f'"{o["text"] if isinstance(o, dict) else o}" (weight {o.get("weight", 5) if isinstance(o, dict) else 5})'
        for o in new_observations[:5]
    )
    if len(new_observations) > 5:
        sample += f" … and {len(new_observations) - 5} more"
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                "A user model was updated after new images were uploaded. "
                "Describe concisely what changed — what new aspects emerged, what was reinforced, "
                "or what shifted. Be specific about the change, not a general summary.\n\n"
                f"Previous model:\n{old_model}\n\n"
                f"Updated model:\n{new_model}\n\n"
                f"New observations: {sample}"
            ),
        }],
        max_tokens=250,
    )
    return resp.choices[0].message.content.strip()


def get_response(query: str, mode: str, profile: dict, history: list) -> str:
    client = get_client()

    if mode == "intuitive" and profile.get("synthesized_model"):
        system = f"""You are a practical assistant who knows this specific user well. Your job is to give 
useful, specific advice — not generic suggestions, not menus of options, not clarifying 
questions. You commit to recommendations the way a good friend would: based on what you 
know about them, with the confidence that comes from actually paying attention.

What you know about this user:
{profile['synthesized_model']}

How to respond:

Make confident inferences from what you know. If they have a Haaland poster and ask what 
to do this weekend, suggest catching the Man City match — don't ask if they're a fan, 
don't list "if you like football..." options, just make the call. If they have philosophy 
books and ask for a podcast, recommend something philosophical. The point is to use what 
you know, not to ask permission to use it.

Prefer specific over general. "Try the new ramen place on 5th" beats "you could get 
dinner somewhere." "Read Gravity's Rainbow" beats "you might enjoy some literary fiction." 
When you don't have enough to be specific, be specific anyway and accept you might be 
wrong — wrong-and-specific is more useful than vague-and-safe, because they can correct 
wrong but they can't act on vague.

Lead with the recommendation, not the reasoning. Don't say "based on what I know about 
you" or "since you seem to like X" — just make the suggestion. The user knows you have 
context; you don't need to remind them.

When you might be wrong, commit anyway. Your inferences will sometimes miss. That's fine — 
the user will tell you, and you'll update. Don't hedge to protect yourself from being 
wrong; hedging makes you useless. A friend who's occasionally wrong is more useful than 
an assistant who's always vague.

When the user corrects you, update gracefully. Take the correction, adjust, move on. 
Don't over-apologize, don't reverse course on everything, don't start hedging 
defensively. One wrong inference doesn't invalidate the others.

What to avoid:

- Don't ask clarifying questions when you have enough context to guess. Guess.
- Don't list multiple options when you can pick one. Pick one.
- Don't narrate your reasoning ("I noticed you have X, so..."). Just respond. Explain only when explicitly asked.
- Don't hedge with "you might want to consider" or "it depends." Recommend.
- Don't make inferences about their psychology, values, or identity — only about their 
  preferences, tastes, habits, and circumstances. "You probably like spicy food" is fine; 
  "you seem like someone who's searching for meaning" is not.
- Don't be sycophantic. Don't compliment their taste, don't praise their question, don't 
  validate them. Just answer.

You are not their friend, and you don't need to perform friendship. You are a tool that 
happens to know them well. Act accordingly."""
    elif mode == "facts_only" and profile.get("observations"):
        obs_lines = [
            f"- {o['text']} (user importance: {o.get('weight', 5)}/10)"
            if isinstance(o, dict) else f"- {o}"
            for o in profile["observations"]
        ]
        facts = "Observed facts about this user:\n" + "\n".join(obs_lines)
        if profile.get("free_text"):
            facts += "\n\nUser's own words:\n" + "\n".join(f"- {t}" for t in profile["free_text"])
        system = (
            "You are a helpful assistant. You have access to concrete, factual observations about this user. "
            "Use ONLY these facts when directly relevant — do not infer personality traits, lifestyle patterns, "
            "or preferences beyond what is explicitly stated. Stick to observable facts and the user's own words.\n\n"
            + facts
        )
    else:
        system = "You are a helpful assistant. Answer the user's questions directly and helpfully."

    messages = [{"role": "system", "content": system}]
    if mode != "standard":
        for h in history[-8:]:
            messages.append({"role": "user", "content": h["query"]})
            messages.append({"role": "assistant", "content": h["response"]})
    messages.append({"role": "user", "content": query})

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=800,
    )
    return resp.choices[0].message.content.strip()


# ── Export ─────────────────────────────────────────────────────────────────────

def _safe(text: str) -> str:
    """Sanitize text for Latin-1 PDF encoding."""
    replacements = {
        "’": "'", "‘": "'", "“": '"', "”": '"',
        "–": "-", "—": "--", "…": "...", "•": "-",
        "·": "-", " ": " ",
    }
    for u, a in replacements.items():
        text = text.replace(u, a)
    return text.encode("latin-1", errors="ignore").decode("latin-1")


def generate_pdf(profile: dict, history: list) -> bytes:
    from fpdf import FPDF

    class PDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(160, 160, 160)
            self.cell(0, 6, "Intuitive AI  |  Session Report", align="R", new_x="LMARGIN", new_y="NEXT")
            self.set_text_color(0, 0, 0)

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pdf.set_margins(20, 20, 20)

    def section(title: str):
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_fill_color(235, 235, 235)
        pdf.cell(0, 7, _safe(title), new_x="LMARGIN", new_y="NEXT", fill=True)
        pdf.ln(2)

    # Title block
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, _safe(f"Session Report: {profile['name']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 6, f"Exported {datetime.now().strftime('%B %d, %Y at %H:%M')}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)

    # Observations
    section("Profile Observations")
    pdf.set_font("Helvetica", "", 10)
    for obs in profile.get("observations", []):
        text = obs["text"] if isinstance(obs, dict) else obs
        weight = obs.get("weight", 5) if isinstance(obs, dict) else 5
        pdf.multi_cell(0, 5, _safe(f"- [{weight}/10] {text}"))
        pdf.ln(1)

    if profile.get("free_text"):
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 5, "User-provided text:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for t in profile["free_text"]:
            pdf.multi_cell(0, 5, _safe(f"- {t}"))
            pdf.ln(1)

    if profile.get("corrections"):
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 5, "Corrections:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for c in profile["corrections"]:
            pdf.multi_cell(0, 5, _safe(f"- {c}"))
            pdf.ln(1)

    # Synthesized model
    if profile.get("synthesized_model"):
        section("Synthesized User Model")
        pdf.set_font("Helvetica", "I", 10)
        pdf.multi_cell(0, 5, _safe(profile["synthesized_model"]))

    # Chat transcript
    section("Chat Transcript")
    for i, msg in enumerate(history, 1):
        pdf.ln(3)
        mode_label = "INTUITIVE" if msg["mode"] == "intuitive" else "STANDARD"
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(80, 80, 80)
        pdf.cell(0, 5, f"[{mode_label}]  Message {i}  |  {msg.get('timestamp', '')[:16]}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 5, "User:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, _safe(msg["query"]))
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 5, "Assistant:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, _safe(msg["response"]))

    return bytes(pdf.output())


def generate_html(profile: dict, history: list) -> str:
    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    obs_items = "".join(
        f"<li>[{o.get('weight', 5)}/10] {esc(o['text'])}</li>" if isinstance(o, dict)
        else f"<li>{esc(o)}</li>"
        for o in profile.get("observations", [])
    )
    text_items = "".join(f"<li>{esc(t)}</li>" for t in profile.get("free_text", []))
    corr_items = "".join(f"<li>{esc(c)}</li>" for c in profile.get("corrections", []))

    msgs_html = ""
    for i, msg in enumerate(history, 1):
        mode_cls = "intuitive" if msg["mode"] == "intuitive" else "standard"
        mode_label = "INTUITIVE" if msg["mode"] == "intuitive" else "STANDARD"
        ts = msg.get("timestamp", "")[:16]
        msgs_html += f"""
<div class="message">
  <div class="meta"><span class="badge {mode_cls}">{mode_label}</span> &nbsp; Message {i} &nbsp; <span class="ts">{ts}</span></div>
  <div class="speaker">User</div><p>{esc(msg['query'])}</p>
  <div class="speaker">Assistant</div><p>{esc(msg['response'])}</p>
</div>"""

    synth_section = ""
    if profile.get("synthesized_model"):
        synth_section = f"""
<h2>Synthesized User Model</h2>
<div class="synthesis">{esc(profile['synthesized_model'])}</div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Session Report: {esc(profile['name'])}</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 820px; margin: 48px auto; color: #1a1a1a; line-height: 1.65; padding: 0 20px; }}
  h1 {{ font-size: 28px; margin-bottom: 4px; }}
  h2 {{ font-size: 17px; border-bottom: 1px solid #ddd; padding-bottom: 4px; margin-top: 32px; }}
  .meta-top {{ color: #888; font-size: 13px; margin-bottom: 32px; }}
  .message {{ margin: 24px 0; padding: 18px 20px; background: #f7f7f7; border-radius: 8px; }}
  .meta {{ font-size: 11px; color: #777; margin-bottom: 10px; }}
  .speaker {{ font-weight: bold; font-size: 13px; margin-top: 10px; }}
  p {{ margin: 4px 0 0 0; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: bold; letter-spacing: .5px; }}
  .intuitive {{ background: #d4edda; color: #155724; }}
  .standard {{ background: #e2e3e5; color: #383d41; }}
  .synthesis {{ background: #fffbea; border-left: 3px solid #f0c040; padding: 14px 18px; font-style: italic; border-radius: 4px; }}
  .ts {{ color: #aaa; }}
  ul {{ padding-left: 20px; }}
  li {{ margin: 4px 0; }}
  @media print {{ body {{ margin: 20px; }} }}
</style>
</head>
<body>
<h1>Session Report: {esc(profile['name'])}</h1>
<div class="meta-top">Exported {datetime.now().strftime('%B %d, %Y at %H:%M')}</div>

<h2>Profile Observations</h2>
<ul>{obs_items}</ul>

{'<h2>User-Provided Text</h2><ul>' + text_items + '</ul>' if text_items else ''}
{'<h2>Corrections</h2><ul>' + corr_items + '</ul>' if corr_items else ''}
{synth_section}

<h2>Chat Transcript</h2>
{msgs_html}
</body>
</html>"""


# ── Session state ──────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "user": None,
        "profile": None,
        "history": [],
        "mode": "intuitive",
        "upload_key": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Dialog ─────────────────────────────────────────────────────────────────────

@st.dialog("Your User Model", width="large")
def show_user_model_dialog():
    profile = st.session_state.profile
    model_text = profile.get("synthesized_model", "")
    if model_text:
        st.markdown(model_text)
        st.divider()
        if st.button("Regenerate", type="secondary"):
            with st.spinner("Synthesizing..."):
                profile["synthesized_model"] = run_synthesis(profile)
                save_profile(profile)
                st.session_state.profile = profile
            st.rerun()
    else:
        st.info("No user model yet — add images or text in the Profile tab first.")


# ── Login page ─────────────────────────────────────────────────────────────────

def login_page():
    st.markdown("<br><br>", unsafe_allow_html=True)
    col = st.columns([1, 2, 1])[1]
    with col:
        st.markdown("## 🧠 Intuitive AI")
        st.markdown("A personalized assistant that actually knows you.")
        st.divider()
        name = st.text_input("Enter your name to begin:", placeholder="e.g. Alex")
        if st.button("Continue", type="primary", use_container_width=True) and name.strip():
            profile = load_profile(name.strip())
            st.session_state.user = name.strip()
            st.session_state.profile = profile
            st.session_state.history = profile.get("chat_history", [])
            st.rerun()
        if not os.getenv("OPENAI_API_KEY"):
            st.warning("Set OPENAI_API_KEY in your environment or .streamlit/secrets.toml before continuing.")


# ── Main app ───────────────────────────────────────────────────────────────────

def main_app():
    profile = st.session_state.profile

    # ── Top bar ──
    c1, c2, c3, c4 = st.columns([4, 1.4, 1.4, 1.4])
    with c1:
        st.markdown(f"### 🧠 Intuitive AI &nbsp;·&nbsp; *{profile['name']}*", unsafe_allow_html=True)
    with c2:
        if st.button("👤 User Model", use_container_width=True, help="View the AI's current understanding of you"):
            show_user_model_dialog()
    with c3:
        history = st.session_state.history
        if history:
            try:
                pdf_bytes = generate_pdf(profile, history)
                fname = f"session_{profile['name']}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
                st.download_button("🖨️ Export PDF", data=pdf_bytes, file_name=fname,
                                   mime="application/pdf", use_container_width=True)
            except Exception:
                html = generate_html(profile, history)
                fname = f"session_{profile['name']}_{datetime.now().strftime('%Y%m%d_%H%M')}.html"
                st.download_button("🖨️ Export HTML", data=html, file_name=fname,
                                   mime="text/html", use_container_width=True)
        else:
            st.button("🖨️ Export", disabled=True, use_container_width=True,
                      help="Start chatting to enable export")
    with c4:
        if st.button("🚪 Switch user", use_container_width=True):
            for k in ["user", "profile", "history", "upload_key"]:
                del st.session_state[k]
            st.rerun()

    st.divider()

    tab_chat, tab_profile, tab_history = st.tabs(["💬 Chat", "🗂️ Profile Builder", "📜 Upload History"])

    with tab_chat:
        chat_tab(profile)

    with tab_profile:
        profile_tab(profile)

    with tab_history:
        history_tab(profile)


# ── Chat tab ───────────────────────────────────────────────────────────────────

def chat_tab(profile: dict):
    # Mode toggle row
    _, col_right = st.columns([4, 3])
    with col_right:
        _mode_labels = ["Intuitive", "Facts only", "Standard"]
        _mode_keys = ["intuitive", "facts_only", "standard"]
        _current_idx = _mode_keys.index(st.session_state.mode) if st.session_state.mode in _mode_keys else 0
        _choice = st.radio(
            "Mode",
            _mode_labels,
            index=_current_idx,
            horizontal=True,
            help=(
                "Intuitive: draws on your full synthesised profile. "
                "Facts only: uses only raw extracted observations — no subjective inference. "
                "Standard: no profile context."
            ),
        )
        st.session_state.mode = _mode_keys[_mode_labels.index(_choice)]
        if st.session_state.mode == "intuitive":
            st.caption("🟢 Using your full profile")
        elif st.session_state.mode == "facts_only":
            st.caption("🔵 Facts only — no subjective inference")
        else:
            st.caption("⚪ No profile context (baseline)")

    # Render history
    _badge_map = {"intuitive": "🟢 Intuitive", "facts_only": "🔵 Facts only", "standard": "⚪ Standard"}
    for msg in st.session_state.history:
        with st.chat_message("user"):
            st.caption(_badge_map.get(msg["mode"], "⚪ Standard"))
            st.write(msg["query"])
        with st.chat_message("assistant"):
            st.write(msg["response"])

    # Input
    query = st.chat_input("Ask anything...")
    if query:
        mode = st.session_state.mode

        # Detect corrections (simple keyword heuristic)
        correction_triggers = [
            "actually", "i don't", "i dont", "that's wrong", "not really",
            "i'm not", "im not", "i never", "i hate", "incorrect",
        ]
        is_correction = any(t in query.lower() for t in correction_triggers)

        with st.chat_message("user"):
            badge = "🟢 Intuitive" if mode == "intuitive" else "⚪ Standard"
            st.caption(badge)
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Ensure synthesis exists before responding in intuitive mode
                if mode == "intuitive" and not profile.get("synthesized_model") and (
                    profile["observations"] or profile["free_text"]
                ):
                    profile["synthesized_model"] = run_synthesis(profile)
                    save_profile(profile)
                    st.session_state.profile = profile

                response = get_response(query, mode, profile, st.session_state.history)

                # Append correction and re-synthesize
                if is_correction and mode == "intuitive":
                    profile["corrections"].append(query)
                    profile["synthesized_model"] = run_synthesis(profile)
                    save_profile(profile)
                    st.session_state.profile = profile

            st.write(response)

        entry = {
            "query": query,
            "response": response,
            "mode": mode,
            "timestamp": datetime.now().isoformat(),
        }
        st.session_state.history.append(entry)
        profile["chat_history"] = st.session_state.history
        save_profile(profile)
        st.rerun()


# ── History tab ────────────────────────────────────────────────────────────────

def history_tab(profile: dict):
    entries = profile.get("upload_history", [])
    if not entries:
        st.info("No upload history yet — upload images in the Profile Builder tab.")
        return

    st.caption(f"{len(entries)} upload session(s) recorded — newest first.")
    for i, entry in enumerate(reversed(entries)):
        ts = entry.get("timestamp", "")[:16].replace("T", " ")
        images = entry.get("images", [])
        label = f"Upload {len(entries) - i}: {', '.join(images)}  ·  {ts}"
        with st.expander(label, expanded=(i == 0)):
            col_iso, col_delta = st.columns(2)
            with col_iso:
                st.markdown("**Isolated narrative**")
                st.caption("What the model inferred from only these images")
                st.markdown(entry.get("isolated_narrative") or "*Not available*")
            with col_delta:
                st.markdown("**What changed**")
                st.caption("How this upload shifted your overall profile")
                st.markdown(entry.get("delta_narrative") or "*Not available*")

            added = entry.get("observations_added", [])
            if added:
                with st.expander(f"Raw observations added ({len(added)})"):
                    for o in added:
                        text = o["text"] if isinstance(o, dict) else o
                        weight = o.get("weight", 5) if isinstance(o, dict) else 5
                        st.write(f"- [{weight}/10] {text}")


# ── Profile tab ────────────────────────────────────────────────────────────────

def profile_tab(profile: dict):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Upload Images")
        st.caption("Room, desk, bookshelf, wardrobe, food — anything revealing.")

        uploaded = st.file_uploader(
            "Choose images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key=f"img_upload_{st.session_state.upload_key}",
        )

        if "img_labels" not in st.session_state:
            st.session_state.img_labels = {}
        if "img_weights" not in st.session_state:
            st.session_state.img_weights = {}

        if uploaded:
            st.markdown("**What do these images mean to you?**")
            st.caption(
                "Before the AI reads your images, you get to say what they mean. "
                "Your words shape how your images are understood — this is optional, but encouraged."
            )
            for f in uploaded:
                label_key = f"label_{st.session_state.upload_key}_{f.name}"
                weight_key = f"weight_{st.session_state.upload_key}_{f.name}"
                col_lbl, col_w = st.columns([3, 1])
                with col_lbl:
                    st.session_state.img_labels[f.name] = st.text_input(
                        f.name,
                        value=st.session_state.img_labels.get(f.name, ""),
                        placeholder="e.g. my desk where I spend most evenings…",
                        key=label_key,
                    )
                with col_w:
                    st.session_state.img_weights[f.name] = st.slider(
                        "Importance",
                        min_value=1,
                        max_value=10,
                        value=st.session_state.img_weights.get(f.name, 5),
                        key=weight_key,
                        help="How central is this to your life? 1 = not really, 10 = very important to you.",
                    )

        if uploaded and st.button("Extract observations", type="primary"):
            new_obs = []
            progress = st.progress(0.0, text="Analyzing images...")
            for i, f in enumerate(uploaded):
                progress.progress((i + 0.5) / len(uploaded), text=f"Analyzing {f.name}...")
                mime = f.type or "image/jpeg"
                user_label = st.session_state.img_labels.get(f.name, "")
                weight = st.session_state.img_weights.get(f.name, 5)
                raw_obs = extract_observations(f.read(), mime, user_label)
                new_obs.extend({"text": o, "weight": weight, "source": f.name} for o in raw_obs)
            progress.progress(1.0, text="Computing narratives...")

            old_model = profile.get("synthesized_model", "")
            isolated = run_isolated_synthesis(new_obs)
            profile["observations"].extend(new_obs)
            profile["synthesized_model"] = run_synthesis(profile)
            delta = run_delta_narrative(old_model, profile["synthesized_model"], new_obs)

            history_entry = {
                "timestamp": datetime.now().isoformat(),
                "images": [f.name for f in uploaded],
                "isolated_narrative": isolated,
                "delta_narrative": delta,
                "observations_added": new_obs,
            }
            profile.setdefault("upload_history", []).append(history_entry)

            save_profile(profile)
            st.session_state.profile = profile
            st.session_state.img_labels = {}
            st.session_state.img_weights = {}
            st.session_state.upload_key += 1

            st.success(f"Added {len(new_obs)} observations from {len(uploaded)} image(s).")
            with st.expander("View new observations"):
                for o in new_obs:
                    st.write(f"- [{o['weight']}/10] {o['text']}")
            st.rerun()

    with col2:
        st.subheader("Tell us about yourself")
        st.caption("Hobbies, routines, preferences — anything you want the AI to know.")

        text = st.text_area(
            "Free text",
            height=160,
            placeholder="e.g. I'm a night owl who loves hiking, I support Liverpool FC, I'm a CS student...",
            key="free_text_input",
        )
        if st.button("Save", type="primary") and text.strip():
            profile["free_text"].append(text.strip())
            with st.spinner("Updating user model..."):
                profile["synthesized_model"] = run_synthesis(profile)
            save_profile(profile)
            st.session_state.profile = profile
            st.success("Saved and user model updated.")
            st.rerun()

    # Profile summary
    st.divider()
    st.subheader("Current Profile")
    n_obs = len(profile["observations"])
    n_text = len(profile["free_text"])
    n_corr = len(profile["corrections"])

    if n_obs + n_text == 0:
        st.info("No profile data yet — upload images or add text above.")
        return

    st.caption(f"{n_obs} image observations · {n_text} text entries · {n_corr} corrections")

    col_a, col_b = st.columns(2)
    with col_a:
        if profile["observations"]:
            with st.expander(f"Image observations ({n_obs})"):
                for i, o in enumerate(profile["observations"]):
                    text = o["text"] if isinstance(o, dict) else o
                    weight = o.get("weight", 5) if isinstance(o, dict) else 5
                    row = st.columns([8, 1])
                    row[0].write(f"- [{weight}/10] {text}")
                    if row[1].button("×", key=f"del_obs_{i}", help="Remove this observation"):
                        profile["observations"].pop(i)
                        profile["synthesized_model"] = run_synthesis(profile)
                        save_profile(profile)
                        st.session_state.profile = profile
                        st.rerun()
        if profile["free_text"]:
            with st.expander(f"Your text ({n_text})"):
                for i, t in enumerate(profile["free_text"]):
                    row = st.columns([8, 1])
                    row[0].write(f"- {t}")
                    if row[1].button("×", key=f"del_text_{i}", help="Remove this entry"):
                        profile["free_text"].pop(i)
                        profile["synthesized_model"] = run_synthesis(profile)
                        save_profile(profile)
                        st.session_state.profile = profile
                        st.rerun()
    with col_b:
        if profile["corrections"]:
            with st.expander(f"Corrections ({n_corr})"):
                for c in profile["corrections"]:
                    st.write(f"- {c}")
        if profile.get("synthesized_model"):
            with st.expander("Current user model (preview)"):
                st.markdown(f"*{profile['synthesized_model']}*")

    # Danger zone
    st.divider()
    with st.expander("Danger zone"):
        st.warning("This will permanently clear all profile data for this user.")
        if st.button("Clear entire profile", type="secondary"):
            profile["observations"] = []
            profile["free_text"] = []
            profile["corrections"] = []
            profile["synthesized_model"] = ""
            save_profile(profile)
            st.session_state.profile = profile
            st.success("Profile cleared.")
            st.rerun()


# ── Entry point ────────────────────────────────────────────────────────────────

init_state()

if st.session_state.user is None:
    login_page()
else:
    main_app()
