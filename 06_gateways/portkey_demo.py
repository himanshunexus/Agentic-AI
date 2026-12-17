"""The same ideas with Portkey, a hosted gateway (optional - needs a Portkey account).

Setup (one time, in the Portkey dashboard):
  1. Create an API key  -> PORTKEY_API_KEY
  2. Add a "Google" (Gemini) provider with your Gemini key; note its slug -> PORTKEY_PROVIDER_SLUG

Run:  python 06_gateways/portkey_demo.py
"""
import os
import pathlib
import sys
from typing import Any, cast

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402
from portkey_ai import Portkey  # noqa: E402

load_dotenv()

CONFIG = {
    "retry": {"attempts": 3},          # retry transient errors
    "cache": {"mode": "simple"},       # exact-match cache
}


def main() -> None:
    slug = os.environ["PORTKEY_PROVIDER_SLUG"]
    client = Portkey(api_key=os.environ["PORTKEY_API_KEY"], config=CONFIG)
    response = client.chat.completions.create(
        model=f"@{slug}/gemini-3.6-flash",       # "@provider-slug/model-name"
        messages=[{"role": "user", "content": "Explain an LLM gateway in one sentence."}],
    )
    print(cast(Any, response).choices[0].message.content)


if __name__ == "__main__":
    main()
