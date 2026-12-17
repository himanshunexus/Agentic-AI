"""Make Gemini return validated JSON using a Pydantic model.

Run:  python 00_gemini_basics/structured_output.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

from common.gemini import ask_json  # noqa: E402


class Ticket(BaseModel):
    category: str = Field(description="One of: billing, bug, feature_request, other")
    urgency: int = Field(description="1 (low) to 5 (critical)")
    summary: str = Field(description="One short sentence")


def main() -> None:
    text = "The app crashes every time I press Pay, and I was charged twice! Please fix ASAP."
    ticket = ask_json(f"Classify this support message:\n{text}", Ticket)
    print(ticket)            # a real Ticket object, not a string
    print(ticket.urgency + 1)  # proves it is typed data


if __name__ == "__main__":
    main()
