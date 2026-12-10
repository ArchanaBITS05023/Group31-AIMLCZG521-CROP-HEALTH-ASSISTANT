"""Explicit confirmation and SQLite persistence around the existing orchestrator."""

import argparse
import json
import sqlite3
from typing import Optional

from src.hybrid_nlu import HybridParser, QwenExtractor
from src.orchestrator import CropHealthOrchestrator


class ConfirmedAssistant:
    def __init__(self, db_path: str = "reports.sqlite3", parser=None):
        self.bot = CropHealthOrchestrator(parser=parser)
        self.db_path = db_path
        self.pending: Optional[dict] = None
        self.saved: bool = False

    def handle_turn(self, text: str) -> str:
        command = text.strip().lower().rstrip(".!?")
        if command in {"reset", "start over", "new report", "clear"}:
            self.pending = None
            self.saved = False
            return self.bot.handle_turn(text)["reply"]

        if command in {"yes", "confirm", "correct", "yes, correct"}:
            if not self.pending:
                return "No report awaiting confirmation. Please provide observations."
            if self.saved:
                return "Report already saved. Type reset for a new report."
            try:
                with sqlite3.connect(self.db_path) as db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS reports ("
                        "id INTEGER PRIMARY KEY, payload TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
                    )
                    cur = db.execute(
                        "INSERT INTO reports(payload) VALUES (?)",
                        (json.dumps(self.pending),),
                    )
                    record_id = cur.lastrowid
                self.saved = True
                return f"Report saved locally. Record ID: {record_id}. Not submitted to an extension office."
            except sqlite3.Error:
                return "Unable to save report. Please retry confirmation."

        if command in {"no", "incorrect", "not correct"}:
            self.pending = None
            self.saved = False
            return "Please specify which observation needs correction."

        if self.saved:
            return "Report already saved. Type reset for a new report."

        result = self.bot.handle_turn(text)
        self.pending = result["summary"]
        if result["summary"] is not None:
            self.pending = result["summary"]
            return (
                result["reply"]
                + "\nReference match and priority are illustrative, not a diagnosis. "
                + "Confirm with yes or provide a correction."
            )
        return result["reply"]


def main() -> None:
    parser_cli = argparse.ArgumentParser()
    parser_cli.add_argument("--mode", choices=["rules", "hybrid"], default="rules")
    parser_cli.add_argument("--db", default="reports.sqlite3")
    opts = parser_cli.parse_args()

    nlu_parser = None
    if opts.mode == "hybrid":
        try:
            extractor = QwenExtractor()
        except Exception as exc:
            print(f"[Warning] Could not load Qwen ({type(exc).__name__}: {exc}). Falling back to rules-only.")
            extractor = None
        nlu_parser = HybridParser(extractor=extractor)

    bot = ConfirmedAssistant(opts.db, nlu_parser)
    while True:
        try:
            text = input("Farmer: ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() == "exit":
            break
        print("Assistant:", bot.handle_turn(text))


if __name__ == "__main__":
    main()