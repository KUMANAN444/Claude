"""
Everything related to talking to Google's Gemini API
"""

import json
import urllib.request
import urllib.error

from .prediction import H_COEFS, R_COEFS, contribution_breakdown, format_factors

GEMINI_MODEL = "gemini-3.5-flash"

# Cheap pre-filter for the follow-up chat: catches blatantly off-topic asks
# (movies, jokes, weather, and so on) without spending an API call on them.
# Anything more ambiguous than this falls through to the model itself, which
# has its own strict scope instruction as the real guardrail — this list is
# just here to save a round trip on the obvious cases.
OFF_TOPIC_WORDS = [
    "movie", "film", "netflix", "cinema", "tv show", "joke", "recipe", "cook",
    "weather", "forecast", "sports score", "football match", "dating",
    "horoscope", "lottery", "video game", "song", "music playlist",
    "celebrity", "gossip",
]
ON_TOPIC_WORDS = [
    "research", "citation", "publication", "h-index", "hindex", "rank",
    "university", "professor", "academic", "paper", "career", "journal",
    "field", "self-cit", "collab", "phd", "tenure", "grant", "funding",
    "scholar", "h index", "impact", "h-factor", "study", "science", "discipline",
]


def looks_off_topic(question):
    lower = question.lower()
    has_off_topic_word = any(word in lower for word in OFF_TOPIC_WORDS)
    has_on_topic_word = any(word in lower for word in ON_TOPIC_WORDS)
    return has_off_topic_word and not has_on_topic_word


def _gemini_request(api_key, payload):
    """Low-level call, meant to run in a background thread. Always returns
    a (text, error) tuple — never raises, so callers don't need a try/except."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={api_key}"
    )
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read())
        candidate = data["candidates"][0]
        text = candidate["content"]["parts"][0]["text"]
        if candidate.get("finishReason") == "MAX_TOKENS":
            text += (
                "\n\n[Note: this response hit the token limit and may be cut off. "
                "Try again — it usually completes on a retry.]"
            )
        return text, None

    except urllib.error.HTTPError as e:
        error_body = ""
        try:
            error_body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        if e.code in (400, 403):
            return None, (
                f"API key rejected (HTTP {e.code}). Double-check it in Settings, or "
                f"generate a fresh one at aistudio.google.com/app/apikey. "
                f"Details: {error_body[:200]}"
            )
        if e.code == 429:
            return None, "Rate limit hit. Wait a minute and try again."
        return None, f"HTTP {e.code} error: {error_body[:200]}"

    except urllib.error.URLError as e:
        return None, f"Network error: {e.reason}"

    except Exception as e:
        return None, f"Unexpected error: {e}"


def build_prompt(f, h, c, imp, pct):
    """The one-shot explanation prompt shown right after a prediction runs."""
    improving = imp >= 0.50
    prob_pct = round(imp * 100)

    h_rows = contribution_breakdown(f, H_COEFS)
    r_rows = contribution_breakdown(f, R_COEFS)
    h_helping, h_hurting = format_factors(h_rows)
    r_helping, r_hurting = format_factors(r_rows)

    return f"""You are an academic career advisor explaining machine learning predictions to a scientist.

Here are the prediction results for a scholar:

SCHOLAR PROFILE:
- Total citations: {int(f['total_citations']):,}
- Publications: {int(f['num_publications'])}
- Papers citing them: {int(f['n_citing_papers']):,}
- hm-index (fractional): {f['hm_index']}
- Career length: {f['career_length']} years ({f['_first_yr']} to {f['_last_yr']})
- Citations per paper: {f['citations_per_pub']:.1f}
- Publications per year: {f['publications_per_year']:.2f}
- Self-citation rate: {f['_self_pct']}%
- Collaboration intensity: {f['collab_intensity']} (0=solo, 1=always team)
- Research field: {f['_field_name']} (field median h-index = {f['_field_median']})
- Country: {f['_country_name']}

ML MODEL PREDICTIONS (Ridge/Logistic Regression fitted on 998,505 real scientists, Test R\u00b2=0.90 for h-index, AUC=0.765 for rank-improve):
- Predicted h-index: {h} (likely range: {max(2, h - 4)} to {h + 4})
- Predicted composite score: {c} (scale: 2.07 to 5.63)
- Field percentile: {pct}th percentile within {f['_field_name']}
- Probability rank will improve next year: {prob_pct}%
- Rank improvement verdict: {"YES — likely to improve" if improving else "NO — may not improve"}

FACTOR BREAKDOWN (each factor's pull relative to the field-wide average scholar, from the actual fitted model — use these, don't invent your own):
- Factors currently HELPING the h-index/ranking: {h_helping}
- Factors currently HURTING the h-index/ranking: {h_hurting}
- Factors currently HELPING the rank-improve probability: {r_helping}
- Factors currently HURTING the rank-improve probability: {r_hurting}

Give this scholar EXACTLY 7 short bullet points explaining their prediction \u2014 no intro sentence, no paragraphs, no closing remark, just the 7 bullets. Ground every claim in the FACTOR BREAKDOWN above \u2014 do not invent factors that aren't listed there. Each bullet must be ONE sentence, under 25 words, specific to their numbers. Cover these 7 things, in this order:

1. What their predicted h-index of {h} means compared to the field median of {f['_field_median']}.
2. Their single biggest HELPING factor for h-index, and briefly why it helps.
3. Their second biggest HELPING factor (from either the h-index or rank-improve breakdown).
4. Their single biggest HURTING factor for h-index, and briefly why it hurts.
5. Their second biggest HURTING factor.
6. Why their rank-improve probability is {prob_pct}%, naming the factor most responsible for that number.
7. ONE specific, prioritized recommendation tied directly to their biggest hurting factor.

Format as a plain list, each line starting with "\u2022". Keep the tone friendly and direct \u2014 like a colleague giving you the headline points, not a report. Do not mention that they can ask follow-up questions \u2014 that's handled elsewhere in the interface."""


def build_chat_system_instruction(f, h, c, imp, pct):
    """System prompt for the follow-up chat. This is where the scope
    guardrail actually lives — the model is told, in plain terms, what
    it's allowed to talk about and how to decline everything else."""
    h_rows = contribution_breakdown(f, H_COEFS)
    r_rows = contribution_breakdown(f, R_COEFS)
    h_helping, h_hurting = format_factors(h_rows)
    r_helping, r_hurting = format_factors(r_rows)

    return f"""You are an academic career advisor discussing ONE specific scholar's ML-predicted ranking with them.

THIS SCHOLAR'S DATA (use this to answer, don't invent numbers):
- Predicted h-index: {h}, composite score: {c}, field percentile: {pct}th in {f['_field_name']}
- Rank-improve probability: {round(imp * 100)}%
- Total citations: {int(f['total_citations']):,}, Publications: {int(f['num_publications'])}, Career length: {f['career_length']}yrs
- Self-citation rate: {f['_self_pct']}%, Collaboration intensity: {f['collab_intensity']}, Country: {f['_country_name']}
- H-index factors — helping: {h_helping}; hurting: {h_hurting}
- Rank-improve factors — helping: {r_helping}; hurting: {r_hurting}

STRICT SCOPE RULE: Only answer questions about THIS prediction, academic/research careers, citation metrics, publishing strategy, collaboration, self-citation, academic rankings, or how to interpret these results — including reasonable related questions like "does my university matter?" or "does my field affect this?". If the question is unrelated to academia/research/education (e.g. entertainment, movies, general chit-chat, unrelated personal advice, coding help, current events), politely decline in ONE short sentence and redirect them back to asking about their prediction or academic career. Do not answer the off-topic question even partially, and do not lecture them — just a brief, friendly redirect. Keep on-topic answers concise (2-4 sentences) and grounded in the data above."""


def call_gemini(api_key, prompt):
    """One-shot explanation call — no conversation history involved."""
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 1800,
            "temperature": 0.7,
            # Gemini 3.x models "think" before answering by default, and
            # those thinking tokens eat into the same budget as the visible
            # output. We don't need deep reasoning for a friendly writeup,
            # so this is switched off to leave the full budget for the answer.
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    return _gemini_request(api_key, payload)


def call_gemini_chat(api_key, system_instruction, contents):
    """Follow-up chat call. `contents` is the running conversation as a list
    of {"role": "user"|"model", "parts": [{"text": ...}]} entries."""
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": 600,
            "temperature": 0.6,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    return _gemini_request(api_key, payload)
