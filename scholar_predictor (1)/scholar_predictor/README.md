# Scholar Ranking Predictor

A desktop tool that predicts a researcher's h-index, composite score, and
probability of rank improvement, then explains the prediction in plain
English (via Google Gemini) and lets you ask follow-up questions.

COMP 8960SEF capstone project — Elancheliyan Kumanan (s14045643), Hong Kong
Metropolitan University.

## Running it

```
python run.py
```

That's it — everything is standard library (`tkinter`, `urllib`, `json`,
`threading`...). No `pip install` needed for the core app. The AI
explanation feature needs a free Gemini API key, which you can paste in
from the settings (gear icon) once the app is open — get one at
[aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey).

## Folder layout

```
scholar_predictor/
├── run.py                  <- start here
├── README.md
└── app/
    ├── __init__.py
    ├── main_window.py       the main Tk window — holds app state, wires
    │                        the header buttons, handles calculate()
    ├── input_form.py         builds the left-hand input form
    ├── results_view.py        builds/renders the right-hand results panel,
    │                          including the tornado chart and AI panel
    ├── chat_panel.py           the "ask a follow-up" chat box
    ├── settings_dialog.py      API key settings popup
    ├── methodology_dialog.py   the "how this works" popup
    ├── widgets.py               reusable ScrollFrame
    ├── prediction.py            the actual model: fitted coefficients +
    │                            predict_h_index / predict_c_score / etc.
    ├── gemini_client.py          talks to the Gemini API, builds prompts,
    │                             and guards the chat's topic scope
    ├── api_key_store.py           loads/saves the API key file
    ├── pdf_report.py                builds the exportable HTML report
    ├── reference_data.py            static dropdown lists + comparison tables
    └── theme.py                      colors and fonts
```

The rough idea: `main_window.py` owns the window and the app's state
(the last prediction, the chat history, the API key), and hands that state
off to plain functions in `input_form.py` / `results_view.py` /
`chat_panel.py` to actually build and update widgets. Nothing outside
`prediction.py` and `gemini_client.py` needs to know how a prediction is
computed — they just call `predict_h_index(features)` and get a number
back.

## On accuracy

The prediction engine here (Ridge Regression for h-index and composite
score, Logistic Regression for rank-improvement) is a smaller, dependency
-free version of the full pipeline built for the capstone research — the
best model there (XGBoost) scored R\u00b2 = 0.969, versus R\u00b2 = 0.9037 for what's
running in this app. That trade-off, and two real bugs that were caught
and fixed while validating this app's formula against the real dataset,
are both written up in the in-app "How this works" panel (the (i) button)
rather than buried in a comment somewhere.

## A note on the API key

Your Gemini key is stored in a file called `.gemini_api_key.json` right
next to `run.py`, created the first time you save one from the settings
panel. It's not tracked anywhere, not sent anywhere but Google's API, and
you can delete the file directly if you'd rather not keep it around.
