"""
The "Ask a follow-up" chat box that appears under the AI explanation.

"""

import threading
import queue
import tkinter as tk

from .theme import PANEL, PANEL_2, BORDER, TEXT, TEXT_DIM, TEXT_FAINT, AMBER, BLUE, SANS, SANS_BOLD, MONO, MONO_BOLD
from .prediction import predict_h_index, predict_c_score, predict_improvement, field_percentile
from .gemini_client import call_gemini_chat, build_chat_system_instruction, looks_off_topic


def build_chat_ui(app, f):
    """Rebuilds the chat box for a fresh prediction. Chat history always
    resets here — carrying an old conversation over to a new profile would
    just be confusing."""
    for widget in app.chat_section.winfo_children():
        widget.destroy()
    app.chat_history = []

    if not app.api_key:
        # No key, no chat — the AI explanation panel already prompts for one.
        return

    tk.Label(app.chat_section, text="ASK A FOLLOW-UP", font=MONO_BOLD, fg=TEXT_DIM, bg=PANEL).pack(
        anchor="w", padx=20, pady=(14, 2)
    )
    tk.Label(
        app.chat_section, text="about your academic profile only", font=("Segoe UI", 9),
        fg=TEXT_FAINT, bg=PANEL,
    ).pack(anchor="w", padx=20, pady=(0, 8))

    chat_box = tk.Frame(app.chat_section, bg=PANEL_2, highlightbackground=BORDER, highlightthickness=1)
    chat_box.pack(fill="x", padx=20, pady=(0, 10))

    app.chat_thread_frame = tk.Frame(chat_box, bg=PANEL_2)
    app.chat_thread_frame.pack(fill="x", padx=12, pady=(12, 8))

    input_row = tk.Frame(chat_box, bg=PANEL_2)
    input_row.pack(fill="x", padx=12, pady=(0, 4))
    app.chat_input_var = tk.StringVar()
    chat_entry = tk.Entry(
        input_row, textvariable=app.chat_input_var, font=SANS, bg=PANEL,
        fg=TEXT, insertbackground=TEXT, relief="flat",
    )
    chat_entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))
    chat_entry.bind("<Return>", lambda e: send_message(app, f))
    app.chat_send_btn = tk.Button(
        input_row, text="Send", font=SANS_BOLD, bg=AMBER, fg="#1a1204",
        relief="flat", padx=14, pady=6, command=lambda: send_message(app, f),
        activebackground="#ffc670",
    )
    app.chat_send_btn.pack(side="left")

    tk.Label(
        chat_box,
        text="Only answers questions about this prediction, academic careers, publishing, or research metrics.",
        font=("Segoe UI", 8), fg=TEXT_FAINT, bg=PANEL_2, wraplength=520, justify="left",
    ).pack(anchor="w", padx=12, pady=(2, 10))

    _render_thread(app)


def _render_thread(app):
    for widget in app.chat_thread_frame.winfo_children():
        widget.destroy()

    for message in app.chat_history:
        role = message["role"]
        who = "You" if role == "user" else "Advisor"
        name_color = BLUE if role == "user" else (TEXT_FAINT if role == "declined" else AMBER)
        text_color = TEXT if role == "user" else (TEXT_FAINT if role == "declined" else TEXT_DIM)

        block = tk.Frame(app.chat_thread_frame, bg=PANEL_2)
        block.pack(fill="x", pady=(0, 10))
        tk.Label(block, text=who, font=("Segoe UI", 8, "bold"), fg=name_color, bg=PANEL_2).pack(anchor="w")
        font = ("Segoe UI", 9, "italic") if role == "declined" else SANS
        tk.Label(
            block, text=message["text"], font=font, fg=text_color, bg=PANEL_2,
            wraplength=500, justify="left",
        ).pack(anchor="w", pady=(2, 0))

    if app.chat_busy:
        block = tk.Frame(app.chat_thread_frame, bg=PANEL_2)
        block.pack(fill="x")
        tk.Label(block, text="Advisor", font=("Segoe UI", 8, "bold"), fg=AMBER, bg=PANEL_2).pack(anchor="w")
        tk.Label(block, text="Thinking\u2026", font=MONO, fg=TEXT_DIM, bg=PANEL_2).pack(anchor="w", pady=(2, 0))


def send_message(app, f):
    if app.chat_busy or not app.api_key:
        return

    question = app.chat_input_var.get().strip()
    if not question:
        return

    app.chat_input_var.set("")
    app.chat_history.append({"role": "user", "text": question})
    _render_thread(app)

    if looks_off_topic(question):
        app.chat_history.append({
            "role": "declined",
            "text": (
                "That's outside what I can help with here \u2014 I can only discuss your "
                "prediction, academic career, or research metrics. Ask me something "
                "like \"does my field affect this?\" or \"how much would more "
                "collaboration help?\""
            ),
        })
        _render_thread(app)
        return

    app.chat_busy = True
    app.chat_send_btn.config(state="disabled")
    _render_thread(app)

    h = predict_h_index(f)
    c = predict_c_score(h, f)
    imp = predict_improvement(f)
    pct = field_percentile(h, f["field_encoded"])
    system_instruction = build_chat_system_instruction(f, h, c, imp, pct)

    contents = [
        {"role": ("user" if m["role"] == "user" else "model"), "parts": [{"text": m["text"]}]}
        for m in app.chat_history if m["role"] in ("user", "model")
    ]
    api_key = app.api_key

    def worker():
        text, error = call_gemini_chat(api_key, system_instruction, contents)
        app.chat_queue.put((text, error))

    threading.Thread(target=worker, daemon=True).start()
    app.after(150, lambda: _poll_queue(app))


def _poll_queue(app):
    try:
        text, error = app.chat_queue.get_nowait()
    except queue.Empty:
        app.after(150, lambda: _poll_queue(app))
        return

    app.chat_busy = False
    app.chat_send_btn.config(state="normal")
    if error:
        app.chat_history.append({"role": "declined", "text": f"Couldn't reach Gemini: {error}"})
    else:
        app.chat_history.append({"role": "model", "text": text})
    _render_thread(app)
