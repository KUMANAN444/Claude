"""

"""

import queue
import tkinter as tk
from tkinter import messagebox

from .theme import BG, PANEL, PANEL_2, TEXT, TEXT_FAINT, GREEN, AMBER, MONO, TITLE_FONT
from .widgets import ScrollFrame
from .api_key_store import load_api_key
from .methodology_dialog import MethodologyDialog
from .settings_dialog import SettingsDialog
from .reference_data import FIELDS
from .prediction import predict_h_index, predict_c_score, predict_improvement, field_percentile
from . import input_form
from . import results_view
from . import pdf_report


class ScholarPredictorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Scholar Ranking Predictor")
        self.geometry("1180x760")
        self.minsize(760, 560)
        self.configure(bg=BG)

        self.api_key = load_api_key()
        self.last_features = None
        self.last_ai_text = None
        self.chat_history = []  # [{"role": "user"|"model"|"declined", "text": str}]
        self.chat_busy = False
        self.ai_queue = queue.Queue()
        self.chat_queue = queue.Queue()

        self._build_header()
        self._build_body()
        self.update_ai_status()

    # ---------- header ----------
    def _build_header(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=20, pady=(16, 10))

        left = tk.Frame(header, bg=BG)
        left.pack(side="left")
        tk.Label(left, text="\u25cf", font=("Segoe UI", 10), fg=GREEN, bg=BG).pack(side="left")
        tk.Label(left, text=" SCHOLAR RANKING PREDICTOR", font=TITLE_FONT, fg=TEXT, bg=BG).pack(side="left")
        tk.Label(
            header, text="COMP 8960SEF \u00b7 Elancheliyan Kumanan \u00b7 s14045643",
            font=("Segoe UI", 9), fg=TEXT_FAINT, bg=BG,
        ).pack(side="left", padx=(14, 0))

        right = tk.Frame(header, bg=BG)
        right.pack(side="right")
        self.ai_status_lbl = tk.Label(
            right, text="\u25cf AI: not configured", font=MONO, fg=TEXT_FAINT, bg=BG, cursor="hand2"
        )
        self.ai_status_lbl.pack(side="left", padx=(0, 12))
        self.ai_status_lbl.bind("<Button-1>", lambda e: self.open_settings())

        tk.Button(
            right, text="\u24d8", font=("Segoe UI", 13), bg=PANEL, fg=TEXT_FAINT,
            relief="flat", width=3, command=self.open_methodology,
            activebackground=PANEL_2, activeforeground=AMBER,
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            right, text="\u2699", font=("Segoe UI", 13), bg=PANEL, fg=TEXT_FAINT,
            relief="flat", width=3, command=self.open_settings,
            activebackground=PANEL_2, activeforeground=AMBER,
        ).pack(side="left")

    def update_ai_status(self):
        if self.api_key:
            self.ai_status_lbl.config(text="\u25cf AI: connected", fg=GREEN)
        else:
            self.ai_status_lbl.config(text="\u25cf AI: not configured", fg=TEXT_FAINT)

    def open_settings(self):
        SettingsDialog(self, self)

    def open_methodology(self):
        MethodologyDialog(self)

    def refresh_ai_panel_if_available(self):
        """Called after the API key changes — if a prediction is already on
        screen, re-render its AI panel so it reflects the new key right away."""
        if self.last_features:
            results_view.render_ai_panel(self, self.last_features)

    # ---------- body ----------
    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)

        left_card = tk.Frame(body, bg=PANEL, highlightbackground="#232a38", highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.form_scroll = ScrollFrame(left_card, bg=PANEL)
        self.form_scroll.pack(fill="both", expand=True, padx=4, pady=4)
        input_form.build(self, self.form_scroll.inner)

        right_card = tk.Frame(body, bg=PANEL, highlightbackground="#232a38", highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew")
        self.results_scroll = ScrollFrame(right_card, bg=PANEL)
        self.results_scroll.pack(fill="both", expand=True, padx=4, pady=4)
        self.results_inner = self.results_scroll.inner
        results_view.show_placeholder(self)

    # ---------- prediction ----------
    def _get_float(self, var, min_value=0, max_value=None):
        value = float(var.get())
        if value < min_value or (max_value is not None and value > max_value):
            raise ValueError
        return value

    def calculate(self):
        try:
            total_citations = self._get_float(self.v_total_cit, 0)
            num_publications = self._get_float(self.v_num_pubs, 0)
            n_citing_papers = self._get_float(self.v_n_citing, 0)
            hm_index = self._get_float(self.v_hm_index, 0)
            first_year = int(self.v_first_yr.get())
            last_year = int(self.v_last_yr.get())
            self_pct = self._get_float(self.v_self_pct, 0, 100)
            collab_intensity = self.v_collab.get()

            if not (1950 <= first_year <= 2025):
                raise ValueError
            if not (first_year <= last_year <= 2026):
                raise ValueError
            if not self.v_field.get() or not self.v_country.get():
                messagebox.showwarning("Missing selection", "Please select both a research field and a country.")
                return

        except ValueError:
            messagebox.showerror(
                "Check your inputs",
                "Please make sure all fields are filled in with valid numbers:\n"
                "\u2022 Citations, publications, citing papers, hm-index \u2265 0\n"
                "\u2022 First-publication year: 1950\u20132025\n"
                "\u2022 Last-publication year: on/after first year, up to 2026\n"
                "\u2022 Self-citation %: 0\u2013100",
            )
            return

        field_name, field_encoded, field_median = FIELDS[[f[0] for f in FIELDS].index(self.v_field.get())]
        career_length = max(0, last_year - first_year)

        f = {
            "total_citations": total_citations,
            "num_publications": num_publications,
            "n_citing_papers": n_citing_papers,
            "hm_index": hm_index,
            "career_length": career_length,
            "citations_per_pub": total_citations / (num_publications + 1),
            "publications_per_year": num_publications / (career_length + 1),
            "self_pct": self_pct / 100,
            "collab_intensity": collab_intensity,
            "field_encoded": field_encoded,
            "_field_name": field_name,
            "_field_median": field_median,
            "_country_name": self.v_country.get(),
            "_first_yr": first_year,
            "_last_yr": last_year,
            "_self_pct": self_pct,
        }

        self.last_features = f
        h = predict_h_index(f)
        c = predict_c_score(h, f)
        imp = predict_improvement(f)
        pct = field_percentile(h, field_encoded)
        results_view.render_results(self, f, h, c, imp, pct)

    def new_prediction(self):
        for var in (self.v_total_cit, self.v_num_pubs, self.v_n_citing, self.v_hm_index,
                    self.v_first_yr, self.v_last_yr, self.v_self_pct):
            var.set("")
        self.v_collab.set(0.45)
        self.v_field.set("")
        self.v_country.set("")
        self.last_features = None
        self.last_ai_text = None
        self.chat_history = []
        results_view.show_placeholder(self)

    # ---------- PDF export ----------
    def export_report(self, f, h, c, imp, pct):
        pdf_report.export_report(f, h, c, imp, pct, ai_text=self.last_ai_text)
        messagebox.showinfo(
            "Report opened",
            "Your report opened in your browser. Use your browser's "
            "Print \u2192 Save as PDF option to save it as a PDF file.",
        )
