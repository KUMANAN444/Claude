#!/usr/bin/env python3
"""
Scholar Ranking Predictor
COMP 8960SEF | Elancheliyan Kumanan | s14045643
Hong Kong Metropolitan University

Run with:
    python run.py

Uses only the Python standard library — nothing to pip install.

What it does:
    1. Collects your academic profile through a desktop form
    2. Predicts your h-index, composite score, and rank-improvement probability
    3. Optionally sends the results to Google Gemini for a personalised,
       plain-English explanation (bring your own free API key)

Settings:
    Click the gear icon (top right) any time to paste, replace, or clear
    your Gemini API key. It's saved locally as ".gemini_api_key.json" next
    to this file — never hardcoded, never sent anywhere except directly
    to Google's API.

See README.md for how the app/ folder is organized.
"""

from app import ScholarPredictorApp

if __name__ == "__main__":
    app = ScholarPredictorApp()
    app.mainloop()
