"""


"""

import tkinter as tk
from tkinter import ttk

from .theme import PANEL, PANEL_2, BORDER, TEXT, TEXT_FAINT, AMBER, SANS_BOLD, MONO, MONO_BOLD
from .reference_data import FIELDS, COUNTRIES


def build(app, parent):
    """Populates `parent` with the whole form and stashes the resulting
    tk variables on `app` (app.v_total_cit, app.v_num_pubs, and so on)."""
    _section(parent, "01", "CORE CITATION METRICS")
    app.v_total_cit = _labeled_entry(parent, "Total citations received", "e.g. 8500")
    app.v_num_pubs = _labeled_entry(parent, "Total publications", "e.g. 120")
    app.v_n_citing = _labeled_entry(parent, "Distinct papers citing your work", "Scopus / Web of Science, e.g. 5200")
    app.v_hm_index = _labeled_entry(parent, "Fractional h-index (hm-index)", "e.g. 28")

    _section(parent, "02", "CAREER INFORMATION")
    app.v_first_yr = _labeled_entry(parent, "Year of first publication", "e.g. 2005")
    app.v_last_yr = _labeled_entry(parent, "Year of most recent publication", "e.g. 2024")

    derived_row = tk.Frame(parent, bg=PANEL)
    derived_row.pack(fill="x", padx=16, pady=(4, 10))
    app.d_career = _derived_box(derived_row, "Career length")
    app.d_citpp = _derived_box(derived_row, "Citations / paper")
    app.d_pubpy = _derived_box(derived_row, "Papers / year")
    for var in (app.v_total_cit, app.v_num_pubs, app.v_first_yr, app.v_last_yr):
        var.trace_add("write", lambda *_: _update_derived(app))

    _section(parent, "03", "RESEARCH BEHAVIOUR")
    app.v_self_pct = _labeled_entry(
        parent, "Self-citation percentage (0-100)", "e.g. 8  \u00b7  population average: 13.4%"
    )
    _build_collab_slider(app, parent)

    _section(parent, "04", "RESEARCH FIELD & COUNTRY")
    _build_field_and_country_dropdowns(app, parent)

    run_button = tk.Button(
        parent, text="Run prediction  \u2192", font=SANS_BOLD, bg=AMBER, fg="#1a1204",
        relief="flat", pady=10, activebackground="#ffc670", command=app.calculate,
    )
    run_button.pack(fill="x", padx=16, pady=(18, 20))


def _section(parent, number, title):
    """A small 'STEP 01 whatever' heading that separates the form into stages."""
    frame = tk.Frame(parent, bg=PANEL)
    frame.pack(fill="x", padx=16, pady=(16, 4))
    tk.Label(frame, text=f"{number}  {title}", font=MONO_BOLD, fg=AMBER, bg=PANEL).pack(anchor="w")
    return frame


def _labeled_entry(parent, label, hint=""):
    frame = tk.Frame(parent, bg=PANEL)
    frame.pack(fill="x", padx=16, pady=6)
    tk.Label(frame, text=label, font=SANS_BOLD, fg=TEXT, bg=PANEL).pack(anchor="w")
    var = tk.StringVar()
    entry = tk.Entry(
        frame, textvariable=var, font=MONO, bg=PANEL_2, fg=TEXT,
        insertbackground=TEXT, relief="flat",
    )
    entry.pack(fill="x", ipady=6, pady=(4, 0))
    if hint:
        tk.Label(frame, text=hint, font=("Segoe UI", 8), fg=TEXT_FAINT, bg=PANEL).pack(anchor="w", pady=(2, 0))
    return var


def _derived_box(parent, label):
    """One of the three little 'career length / citations per paper / papers
    per year' readouts that update live as you type."""
    box = tk.Frame(parent, bg=PANEL_2, highlightbackground=BORDER, highlightthickness=1)
    box.pack(side="left", fill="x", expand=True, padx=3)
    tk.Label(box, text=label, font=("Segoe UI", 8), fg=TEXT_FAINT, bg=PANEL_2).pack(
        anchor="w", padx=8, pady=(6, 0)
    )
    value_label = tk.Label(box, text="\u2014", font=MONO_BOLD, fg=AMBER, bg=PANEL_2)
    value_label.pack(anchor="w", padx=8, pady=(0, 6))
    return value_label


def _update_derived(app):
    """Recomputes the three derived stats whenever a relevant field changes.
    Wrapped in a broad except because half the point is that this runs on
    every keystroke, including ones that leave the fields mid-typo."""
    try:
        total_citations = float(app.v_total_cit.get() or 0)
        num_publications = float(app.v_num_pubs.get() or 0)
        first_year = int(app.v_first_yr.get())
        last_year = int(app.v_last_yr.get())
        if last_year < first_year:
            raise ValueError
        career_length = max(0, last_year - first_year)
        app.d_career.config(text=f"{career_length} yrs")
        app.d_citpp.config(text=f"{total_citations / (num_publications + 1):.1f}")
        app.d_pubpy.config(text=f"{num_publications / (career_length + 1):.2f}")
    except Exception:
        app.d_career.config(text="\u2014")
        app.d_citpp.config(text="\u2014")
        app.d_pubpy.config(text="\u2014")


def _build_collab_slider(app, parent):
    collab_frame = tk.Frame(parent, bg=PANEL)
    collab_frame.pack(fill="x", padx=16, pady=6)
    tk.Label(collab_frame, text="Collaboration intensity", font=SANS_BOLD, fg=TEXT, bg=PANEL).pack(anchor="w")

    slider_row = tk.Frame(collab_frame, bg=PANEL)
    slider_row.pack(fill="x", pady=(4, 0))
    app.v_collab = tk.DoubleVar(value=0.45)
    scale = tk.Scale(
        slider_row, from_=0.0, to=1.0, resolution=0.01, orient="horizontal",
        variable=app.v_collab, showvalue=False, bg=PANEL, fg=TEXT,
        troughcolor=PANEL_2, highlightthickness=0, activebackground=AMBER,
    )
    scale.pack(side="left", fill="x", expand=True)
    app.collab_val_lbl = tk.Label(slider_row, text="0.45", font=MONO_BOLD, fg=AMBER, bg=PANEL, width=5)
    app.collab_val_lbl.pack(side="left")
    app.v_collab.trace_add("write", lambda *_: app.collab_val_lbl.config(text=f"{app.v_collab.get():.2f}"))

    tk.Label(
        collab_frame,
        text="0.0 = always solo \u00b7 1.0 = always team \u00b7 population average: 0.38",
        font=("Segoe UI", 8), fg=TEXT_FAINT, bg=PANEL,
    ).pack(anchor="w", pady=(2, 0))


def _build_field_and_country_dropdowns(app, parent):
    field_frame = tk.Frame(parent, bg=PANEL)
    field_frame.pack(fill="x", padx=16, pady=6)
    tk.Label(field_frame, text="Research field", font=SANS_BOLD, fg=TEXT, bg=PANEL).pack(anchor="w")
    app.v_field = tk.StringVar()
    field_combo = ttk.Combobox(
        field_frame, textvariable=app.v_field, state="readonly", values=[f[0] for f in FIELDS]
    )
    field_combo.pack(fill="x", pady=(4, 0), ipady=3)

    country_frame = tk.Frame(parent, bg=PANEL)
    country_frame.pack(fill="x", padx=16, pady=6)
    tk.Label(country_frame, text="Country", font=SANS_BOLD, fg=TEXT, bg=PANEL).pack(anchor="w")
    app.v_country = tk.StringVar()
    country_combo = ttk.Combobox(
        country_frame, textvariable=app.v_country, state="readonly", values=COUNTRIES
    )
    country_combo.pack(fill="x", pady=(4, 0), ipady=3)
