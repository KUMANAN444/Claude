"""

"""

import re
import threading
import queue
import tkinter as tk

from .theme import (
    PANEL, PANEL_2, BORDER, TEXT, TEXT_DIM, TEXT_FAINT, AMBER, AMBER_DIM_BG,
    GREEN, RED, BLUE, MONO, MONO_BOLD, SANS, SANS_BOLD, HERO_FONT,
)
from .reference_data import IMPORTANCES, MODELS
from .prediction import (
    H_COEFS, R_COEFS, contribution_breakdown,
    predict_h_index, predict_c_score, predict_improvement, field_percentile,
)
from .gemini_client import call_gemini, build_prompt
from . import chat_panel


def show_placeholder(app):
    _clear(app)
    placeholder = tk.Frame(app.results_inner, bg=PANEL)
    placeholder.pack(fill="both", expand=True, pady=140)
    tk.Label(placeholder, text="AWAITING INPUT", font=MONO_BOLD, fg=TEXT_DIM, bg=PANEL).pack()
    tk.Label(
        placeholder,
        text="Fill in your profile on the left and run the prediction\nto see your forecast and AI analysis here.",
        font=SANS, fg=TEXT_FAINT, bg=PANEL, justify="center",
    ).pack(pady=(8, 0))


def _clear(app):
    for widget in app.results_inner.winfo_children():
        widget.destroy()


def _bar(parent, pct, color, height=8, track=PANEL_2):
    """A simple horizontal progress bar, redrawn on resize since tkinter
    Canvas doesn't do this for us."""
    canvas = tk.Canvas(parent, height=height, bg=track, highlightthickness=0)
    canvas.pack(fill="x")

    def draw(event=None):
        canvas.delete("all")
        width = canvas.winfo_width()
        canvas.create_rectangle(0, 0, width, height, fill=track, width=0)
        canvas.create_rectangle(0, 0, int(width * pct / 100), height, fill=color, width=0)

    canvas.bind("<Configure>", draw)
    return canvas


def render_results(app, f, h, c, imp, pct):
    _clear(app)
    root = app.results_inner

    _render_hero(root, h)
    _render_stat_boxes(root, c, pct, f)
    _render_verdict(root, imp)
    _render_tornado_section(app, root, f)
    _render_static_importance_table(root)
    _render_model_comparison_table(root)
    _render_ai_section(app, root, f)

    app.chat_section = tk.Frame(root, bg=PANEL)
    app.chat_section.pack(fill="x")
    chat_panel.build_chat_ui(app, f)

    _render_recap(root, f)
    _render_actions(app, root, f, h, c, imp, pct)


def _render_hero(root, h):
    hero = tk.Frame(root, bg=PANEL)
    hero.pack(fill="x", padx=20, pady=(20, 10))
    tk.Label(hero, text="PREDICTED H-INDEX", font=MONO, fg=TEXT_FAINT, bg=PANEL).pack()
    tk.Label(hero, text=str(h), font=HERO_FONT, fg=AMBER, bg=PANEL).pack()
    tk.Label(hero, text=f"likely range: {max(2, h - 4)} \u2013 {h + 4}", font=MONO, fg=TEXT_FAINT, bg=PANEL).pack()


def _render_stat_boxes(root, c, pct, f):
    stats = tk.Frame(root, bg=PANEL)
    stats.pack(fill="x", padx=20, pady=10)
    for i in range(3):
        stats.columnconfigure(i, weight=1)
    _stat_box(stats, 0, "COMPOSITE SCORE", str(c), "scale 2.07\u20135.63")
    _stat_box(stats, 1, "FIELD PERCENTILE", f"{pct}th", f"within {f['_field_name']}")
    _stat_box(stats, 2, "FIELD MEDIAN H", str(f["_field_median"]), "baseline for field")


def _stat_box(parent, col, label, value, note):
    box = tk.Frame(parent, bg=PANEL_2, highlightbackground=BORDER, highlightthickness=1)
    box.grid(row=0, column=col, sticky="nsew", padx=4)
    tk.Label(box, text=label, font=("Segoe UI", 8), fg=TEXT_FAINT, bg=PANEL_2).pack(anchor="w", padx=10, pady=(8, 0))
    tk.Label(box, text=value, font=MONO_BOLD, fg=TEXT, bg=PANEL_2).pack(anchor="w", padx=10)
    tk.Label(box, text=note, font=("Segoe UI", 8), fg=TEXT_FAINT, bg=PANEL_2).pack(anchor="w", padx=10, pady=(0, 8))


def _render_verdict(root, imp):
    verdict = tk.Frame(root, bg=PANEL_2, highlightbackground=BORDER, highlightthickness=1)
    verdict.pack(fill="x", padx=20, pady=10)
    inner = tk.Frame(verdict, bg=PANEL_2)
    inner.pack(fill="x", padx=14, pady=12)

    prob_pct = round(imp * 100)
    if imp >= 0.5:
        badge_text, badge_color = "\u2713 LIKELY TO IMPROVE", GREEN
    else:
        badge_text, badge_color = "\u26a0 MAY NOT IMPROVE", AMBER

    tk.Label(inner, text=badge_text, font=MONO_BOLD, fg=badge_color, bg=PANEL_2).pack(anchor="w")
    _bar(inner, prob_pct, GREEN if imp >= 0.5 else AMBER)
    tk.Label(
        inner, text=f"{prob_pct}% probability rank improves next year",
        font=MONO, fg=TEXT_DIM, bg=PANEL_2,
    ).pack(anchor="w", pady=(4, 0))


def _render_tornado_section(app, root, f):
    header = tk.Frame(root, bg=PANEL)
    header.pack(fill="x", padx=20, pady=(14, 4))
    tk.Label(header, text="YOUR FACTOR BREAKDOWN", font=MONO_BOLD, fg=TEXT_DIM, bg=PANEL).pack(side="left")
    tk.Label(
        header, text="  vs. field-wide average scholar", font=("Segoe UI", 9), fg=TEXT_FAINT, bg=PANEL,
    ).pack(side="left")

    toggle_row = tk.Frame(root, bg=PANEL)
    toggle_row.pack(fill="x", padx=20, pady=(4, 8))
    app.tornado_view = "h"
    app.tt_h_btn = tk.Button(
        toggle_row, text="H-index drivers", font=MONO, fg=AMBER, bg=AMBER_DIM_BG,
        relief="flat", padx=10, pady=4, command=lambda: set_tornado_view(app, f, "h"),
    )
    app.tt_h_btn.pack(side="left", padx=(0, 6))
    app.tt_r_btn = tk.Button(
        toggle_row, text="Rank-improve drivers", font=MONO, fg=TEXT_FAINT, bg=PANEL_2,
        relief="flat", padx=10, pady=4, command=lambda: set_tornado_view(app, f, "r"),
    )
    app.tt_r_btn.pack(side="left")

    app.tornado_container = tk.Frame(root, bg=PANEL)
    app.tornado_container.pack(fill="x", padx=20, pady=(0, 6))
    _draw_tornado(app, f, "h")


def set_tornado_view(app, f, view):
    app.tornado_view = view
    app.tt_h_btn.config(fg=(AMBER if view == "h" else TEXT_FAINT), bg=(AMBER_DIM_BG if view == "h" else PANEL_2))
    app.tt_r_btn.config(fg=(AMBER if view == "r" else TEXT_FAINT), bg=(AMBER_DIM_BG if view == "r" else PANEL_2))
    _draw_tornado(app, f, view)


def _draw_tornado(app, f, view):
    for widget in app.tornado_container.winfo_children():
        widget.destroy()

    coefficients = H_COEFS if view == "h" else R_COEFS
    rows = contribution_breakdown(f, coefficients)
    max_abs = max((abs(r["contribution"]) for r in rows), default=0.001) or 0.001

    for row_data in rows:
        row = tk.Frame(app.tornado_container, bg=PANEL)
        row.pack(fill="x", pady=3)
        tk.Label(
            row, text=row_data["label"], font=("Segoe UI", 9), fg=TEXT_DIM, bg=PANEL,
            width=22, anchor="e",
        ).pack(side="left", padx=(0, 8))

        track = tk.Canvas(row, height=16, bg=PANEL_2, highlightthickness=0)
        track.pack(side="left", fill="x", expand=True)
        contribution = row_data["contribution"]
        helping = contribution >= 0
        color = GREEN if helping else RED

        def draw(event=None, track=track, contribution=contribution, helping=helping, color=color, max_abs=max_abs):
            track.delete("all")
            width = track.winfo_width()
            if width <= 1:
                return
            center = width // 2
            track.create_line(center, 0, center, 16, fill=BORDER)
            half_width = int(min(0.5, abs(contribution) / max_abs * 0.5) * width)
            if helping:
                track.create_rectangle(center, 2, center + half_width, 14, fill=color, width=0)
            else:
                track.create_rectangle(center - half_width, 2, center, 14, fill=color, width=0)

        track.bind("<Configure>", draw)

        value_text = f"{'+' if helping else ''}{contribution:.2f}"
        tk.Label(row, text=value_text, font=MONO, fg=color, bg=PANEL, width=8, anchor="w").pack(
            side="left", padx=(8, 0)
        )


def _render_static_importance_table(root):
    tk.Label(root, text="WHAT DRIVES YOUR PREDICTION", font=MONO_BOLD, fg=TEXT_DIM, bg=PANEL).pack(
        anchor="w", padx=20, pady=(14, 4)
    )
    tk.Label(
        root, text="model's global feature importance (offline)", font=("Segoe UI", 9),
        fg=TEXT_FAINT, bg=PANEL,
    ).pack(anchor="w", padx=20, pady=(0, 8))

    for name, val in IMPORTANCES:
        row = tk.Frame(root, bg=PANEL)
        row.pack(fill="x", padx=20, pady=3)
        tk.Label(row, text=name, font=SANS, fg=TEXT_DIM, bg=PANEL, width=20, anchor="w").pack(side="left")
        bar_holder = tk.Frame(row, bg=PANEL)
        bar_holder.pack(side="left", fill="x", expand=True, padx=8)
        _bar(bar_holder, val / 70 * 100, BLUE)
        tk.Label(row, text=f"{val}%", font=MONO, fg=TEXT_DIM, bg=PANEL, width=6, anchor="e").pack(side="left")


def _render_model_comparison_table(root):
    tk.Label(
        root, text="MODEL COMPARISON  (test R\u00b2 on 230,333 records)", font=MONO_BOLD,
        fg=TEXT_DIM, bg=PANEL,
    ).pack(anchor="w", padx=20, pady=(14, 8))

    for name, r2, is_best in MODELS:
        row = tk.Frame(root, bg=PANEL)
        row.pack(fill="x", padx=20, pady=2)
        color = GREEN if is_best else TEXT_DIM
        tag = "  \u2605 BEST" if is_best else ""
        tk.Label(row, text=name + tag, font=MONO, fg=color, bg=PANEL, anchor="w").pack(side="left")
        tk.Label(
            row, text=f"R\u00b2 = {r2:.4f}", font=MONO_BOLD if is_best else MONO, fg=color, bg=PANEL,
        ).pack(side="right")

    tk.Label(
        root,
        text=(
            "\u2191 figures from the capstone's offline model comparison.\n"
            "The live prediction above runs the Ridge Regression tier\n"
            "(R\u00b2=0.90, refit and verified on this exact test set)."
        ),
        font=("Segoe UI", 8), fg=TEXT_FAINT, bg=PANEL, justify="left",
    ).pack(anchor="w", padx=20, pady=(4, 0))


def _render_ai_section(app, root, f):
    tk.Label(root, text="AI EXPLANATION", font=MONO_BOLD, fg=TEXT_DIM, bg=PANEL).pack(
        anchor="w", padx=20, pady=(14, 2)
    )
    tk.Label(
        root, text="7 key takeaways \u2014 ask a follow-up below for more detail",
        font=("Segoe UI", 9), fg=TEXT_FAINT, bg=PANEL,
    ).pack(anchor="w", padx=20, pady=(0, 8))
    app.ai_panel = tk.Frame(root, bg=PANEL_2, highlightbackground=BORDER, highlightthickness=1)
    app.ai_panel.pack(fill="x", padx=20, pady=(0, 10))
    render_ai_panel(app, f)


def render_ai_panel(app, f):
    """Kicks off the AI explanation request. Called both right after a
    fresh prediction and again if the user changes their API key while
    a prediction is already showing."""
    for widget in app.ai_panel.winfo_children():
        widget.destroy()

    if not app.api_key:
        message = tk.Frame(app.ai_panel, bg=PANEL_2)
        message.pack(fill="x", padx=14, pady=16)
        tk.Label(
            message, text="No API key configured yet.", font=SANS, fg=TEXT_FAINT,
            bg=PANEL_2, wraplength=500, justify="left",
        ).pack(anchor="w")
        link = tk.Label(
            message, text="Add your free Gemini API key in Settings \u2192",
            font=("Segoe UI", 9, "underline"), fg=AMBER, bg=PANEL_2, cursor="hand2",
        )
        link.pack(anchor="w", pady=(4, 0))
        link.bind("<Button-1>", lambda e: app.open_settings())
        return

    tk.Label(app.ai_panel, text="Consulting AI advisor\u2026", font=MONO, fg=TEXT_DIM, bg=PANEL_2).pack(
        anchor="w", padx=14, pady=16
    )

    h = predict_h_index(f)
    c = predict_c_score(h, f)
    imp = predict_improvement(f)
    pct = field_percentile(h, f["field_encoded"])
    prompt = build_prompt(f, h, c, imp, pct)
    api_key = app.api_key

    def worker():
        text, error = call_gemini(api_key, prompt)
        app.ai_queue.put((text, error))

    threading.Thread(target=worker, daemon=True).start()
    app.after(150, lambda: _poll_ai_queue(app))


def _poll_ai_queue(app):
    try:
        text, error = app.ai_queue.get_nowait()
    except queue.Empty:
        app.after(150, lambda: _poll_ai_queue(app))
        return

    for widget in app.ai_panel.winfo_children():
        widget.destroy()

    if error:
        tk.Label(
            app.ai_panel, text=f"\u26a0 {error}", font=SANS, fg=RED, bg=PANEL_2,
            wraplength=500, justify="left",
        ).pack(anchor="w", padx=14, pady=14)
        return

    app.last_ai_text = text
    _render_bullets(app.ai_panel, text)


def _render_bullets(parent, text):
    """Renders the AI's response as a clean bullet list, regardless of
    exactly how it formatted things (with "•", "-", "1.", or nothing at
    all) — we strip whatever prefix it used and draw our own, consistent
    bullet marker so the panel doesn't look different every time."""
    container = tk.Frame(parent, bg=PANEL_2)
    container.pack(fill="both", expand=True, padx=14, pady=14)

    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    for line in lines:
        line = re.sub(r"^[\u2022\-\*]\s*", "", line)
        line = re.sub(r"^\d+[\.\)]\s*", "", line)

        row = tk.Frame(container, bg=PANEL_2)
        row.pack(fill="x", pady=(0, 9))
        tk.Label(row, text="\u2022", font=MONO_BOLD, fg=AMBER, bg=PANEL_2).pack(side="left", anchor="n", padx=(0, 8))
        tk.Label(
            row, text=line, font=SANS, fg=TEXT_DIM, bg=PANEL_2,
            wraplength=560, justify="left", anchor="w",
        ).pack(side="left", fill="x", expand=True)


def _render_recap(root, f):
    recap = tk.Frame(root, bg=PANEL)
    recap.pack(fill="x", padx=20, pady=(10, 6))
    recap_text = (
        f"Citations {int(f['total_citations']):,} \u00b7 Publications {int(f['num_publications'])} \u00b7 "
        f"hm-index {f['hm_index']} \u00b7 Career {f['career_length']}yrs\n"
        f"Self-cite {f['_self_pct']}% \u00b7 Collab {f['collab_intensity']:.2f} \u00b7 "
        f"Field {f['_field_name']} \u00b7 Country {f['_country_name']}"
    )
    tk.Label(recap, text=recap_text, font=MONO, fg=TEXT_FAINT, bg=PANEL, justify="left").pack(anchor="w")


def _render_actions(app, root, f, h, c, imp, pct):
    actions = tk.Frame(root, bg=PANEL)
    actions.pack(fill="x", padx=20, pady=(10, 20))
    tk.Button(
        actions, text="New prediction", font=SANS_BOLD, bg=PANEL_2, fg=TEXT_DIM,
        relief="flat", padx=14, pady=8, command=app.new_prediction,
        activebackground=BORDER, activeforeground=TEXT,
    ).pack(side="left")
    tk.Button(
        actions, text="\u2193 Export as PDF", font=SANS_BOLD, bg=AMBER, fg="#1a1204",
        relief="flat", padx=14, pady=8, command=lambda: app.export_report(f, h, c, imp, pct),
        activebackground="#ffc670",
    ).pack(side="left", padx=(8, 0))
