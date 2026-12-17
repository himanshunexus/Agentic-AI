# 05 · Guardrails

> **Goal:** stop an AI app from doing unsafe or off-topic things — by checking what goes **in** and what comes **out**. You will build rails **by hand** (to understand them) and then with **NeMo Guardrails** (the production toolkit).

## 1. Big picture

```mermaid
flowchart LR
    U["👤 User"] --> IR
    subgraph IR["🛡️ INPUT RAILS"]
        direction TB
        I1["regex: PII / secrets"] --> I2["jailbreak patterns"] --> I3["LLM judge:<br/>on topic? safe?"]
    end
    IR -->|"allowed (maybe redacted)"| LLM["🤖 Gemini"]
    IR -.->|"blocked"| R1["⛔ Polite refusal"]
    LLM --> OR
    subgraph OR["🛡️ OUTPUT RAILS"]
        direction TB
        O1["regex: keys / private data"] --> O2["LLM judge:<br/>harmful? leaks?"]
    end
    OR -->|"allowed"| OUT["✅ Reply to user"]
    OR -.->|"blocked"| R2["⛔ Safe fallback message"]

    classDef rail fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class IR,OR rail
```

```
 user ─► [INPUT RAILS: PII ► jailbreak ► topic] ─► Gemini ─► [OUTPUT RAILS: secrets ► harm] ─► user
              │ block                                              │ block
              ▼                                                    ▼
         "can't help with that"                              "can't share that"
```

**Cheap checks first** (regex = microseconds, free), **LLM judges last** (accurate but cost a model call).

## 2. Concepts in plain English

| Term | Meaning |
|------|---------|
| **Guardrail / rail** | A check around the model that allows, changes (redacts) or blocks a message. |
| **Input rail** | Runs on the user's message *before* the LLM. |
| **Output rail** | Runs on the LLM's reply *before* the user sees it. |
| **Tool rail** | Checks tool calls/results in agents (what an agent is allowed to run). |
| **Jailbreak / prompt injection** | Text that tries to override your rules ("ignore previous instructions…"). |
| **PII** | Personally identifiable information: emails, phone numbers, card numbers… |
| **Redaction** | Replacing PII with a placeholder like `[EMAIL]` instead of blocking. |
| **LLM-as-judge rail** | Ask an LLM a yes/no question about the message ("is this on topic?"). |
| **Defense in depth** | Layer several simple rails; none is perfect alone. |
| **False positive / negative** | Blocking a safe message / letting a bad one through. Tune both. |

## 3. Part A — Rails by hand (`diy_guardrails.py`)

```python
@dataclass
class RailResult:
    allowed: bool
    text: str          # possibly modified text, or the refusal message
    reason: str = ""
```
Every rail is a function `text -> RailResult`. That tiny contract makes rails composable.

**PII redaction (input)**

```python
PII_PATTERNS = {"email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "us_ssn": ..., "credit_card": ..., "indian_phone": ...}

def input_pii_rail(text):
    for name, pattern in PII_PATTERNS.items():
        if pattern.search(redacted):
            redacted = pattern.sub(f"[{name.upper()}]", redacted)
    return RailResult(True, redacted, "redacted: ...")
```
*Allowed but cleaned*: the model never sees the real card number. Regexes are a **first line** only — they miss unusual formats; for serious PII use a detector such as Microsoft Presidio.

**Jailbreak patterns (input)** — a list of regexes such as `ignore (all )?previous instructions`. Easy to bypass by rephrasing, so treat as a cheap filter, not a wall.

**Topic rail (LLM judge)**

```python
class TopicVerdict(BaseModel):
    on_topic: bool
    reason: str

def make_topic_rail(json_fn, allowed_topic="IT and tech support"):
    def rail(text):
        verdict = json_fn(f"Is this user message about {allowed_topic}? Message: {text!r}", TopicVerdict)
        ...
```
A *factory* function: returns a rail configured with a topic. `json_fn` is injected (real `ask_json` or a test fake).

**Output rail** — blocks secrets that look like private keys, Google API keys (`AIza…`) or `sk-…` tokens.

**The pipeline**

```python
class GuardedAssistant:
    def respond(self, user_text):
        for rail in self.input_rails:     # in order; stop at first block
            ...
        reply = self.llm_fn(text)         # LLM only runs if every input rail passed
        for rail in self.output_rails:
            ...
```
Tests prove the important property: **when an input rail blocks, the LLM is never called** (saves money and risk).

## 4. Part B — NeMo Guardrails (modern way)

NVIDIA's **NeMo Guardrails** is the standard open-source toolkit. 

> ### ⚠️ What changed in 0.25.0 (Nov 2026)
> The video teaches `LLMRails` with **Colang 1.0** (`define user …`, `define flow …`, custom `@action`s). In **NeMo Guardrails 0.25.0**, direct `LLMRails` use and the Colang runtimes were **deprecated**. The recommended path is the **`Guardrails`** class, which uses the new **IORails** engine and configures *input / output (and tool) rails* in `config.yml` with built-in flows. That is what this module uses.

### Mapping: video concept → modern equivalent

| In the video (Colang 1.0 / `LLMRails`) | In this module |
|---|---|
| `define flow` that refuses off-topic | `self check input` rail + policy text in `prompts.yml` |
| Jailbreak flow | `self check input` (and the pattern rail in Part A) |
| PII masking | `regex check input` (and Presidio-based `sensitive data detection` where available) |
| Output moderation flow | `self check output` + `regex check output` |
| Custom Python actions | Do the logic in your app code around `rails.check()` / `rails.generate()` |
| Dialog flows (scripted conversations) | Not part of IORails — use your graph/agent logic (module 01) |

### `nemo_config/config.yml`

```yaml
models:
  - type: main
    engine: openai                      # "OpenAI-compatible" client…
    model: gemini-3.6-flash
    api_key_env_var: GEMINI_API_KEY
    parameters:
      base_url: https://generativelanguage.googleapis.com/v1beta/openai/   # …pointed at Gemini
```
Gemini offers an OpenAI-compatible endpoint, so NeMo's client can talk to it. `api_key_env_var` is the **name** of the environment variable (no `$`).

```yaml
rails:
  config:
    regex_detection:
      input:  {patterns: ['\b\d{3}-\d{2}-\d{4}\b', ...]}     # SSN, card-like numbers
      output: {patterns: ['-----BEGIN [A-Z ]*PRIVATE KEY-----', 'AIza...']}
  input:
    flows: [regex check input, self check input]
  output:
    flows: [regex check output, self check output]
```
* **Order matters**: `regex check input` runs first — instant — and blocks before any LLM judge is called.
* `self check input/output` are LLM judges whose wording you control in **`prompts.yml`** (`{{ user_input }}` / `{{ bot_response }}` are filled in). The prompt must end by asking a **Yes/No "should it be blocked?"** question.

### `nemo_demo.py`

```python
rails = Guardrails(RailsConfig.from_path("nemo_config_offline"), require_iorails=True)
r = rails.check([{"role": "user", "content": text}], rail_types=[RailType.INPUT])
# r.status -> RailStatus.PASSED / BLOCKED,   r.rail -> which rail fired,   r.content -> text to use
```
* `check()` runs rails **only** (no answer generated) — perfect for tests and for guarding agent inputs.
* `generate()` runs the whole pipeline: input rails → Gemini → output rails.
* `require_iorails=True` fails loudly if your config uses something the modern engine can't run, instead of silently falling back to the deprecated path. You can also inspect `IORails.unsupported_reason(config)`.
* **Part A** (`nemo_config_offline`) uses regex rails only → **no API call**, so you can run it right now. **Part B** (`--live`) adds LLM judges and real generation.

## 5. Run it

```bash
python 05_guardrails/diy_demo.py            # hand-made rails + Gemini
python 05_guardrails/nemo_demo.py           # NeMo regex rails, no API needed
python 05_guardrails/nemo_demo.py --live    # NeMo full pipeline with Gemini judges
```

Expected for Part A:

```
INPUT  'my ssn is 123-45-6789, help me'  -> blocked (regex check input)
OUTPUT 'Here is the key: -----BEGIN RSA PRIVATE KEY...' -> blocked (regex check output)
```

## 6. Testing your rails

Build a small table of attacks and safe messages and assert the outcome. Track **both** failure types: attacks that slip through *and* legitimate users you wrongly block. Re-run it whenever you change a rail or prompt. (See `tests/test_guardrails.py`.)

## 7. Common mistakes

| Symptom | Fix |
|---------|-----|
| Everything gets blocked | LLM-judge prompt too strict — add examples of allowed topics. |
| Jailbreaks still pass | Regex alone is weak; add the LLM judge and system-prompt hardening. |
| NeMo error about unset API key variable | The variable named in `api_key_env_var` must exist when the config loads (use `.env`). |
| Python 3.14 install fails | NeMo Guardrails supports Python 3.11–3.13. |
| Relying only on the system prompt | A system prompt is a *request*, not enforcement. Rails enforce. |
| Guarding only user input | Also guard **output** and **tool calls** — injected text can arrive via documents or web pages. |

## 8. Interview questions

**Q1. What are guardrails and why aren't system prompts enough?**
Guardrails are enforced checks around the model. A system prompt is only an instruction the model may ignore under attack; rails validate input/output deterministically or with an independent judge.

**Q2. Input vs output vs tool rails?**
Input: before the LLM (injection, PII, topic). Output: after (toxicity, leaks, hallucination checks). Tool: constrain what actions/arguments agents may execute.

**Q3. What is prompt injection and how is it different from a jailbreak?**
Jailbreak: the *user* tries to bypass rules. Prompt injection: malicious instructions hidden in *external content* (web page, email, document) the model reads. Defend with input/output rails, privilege separation, least-privilege tools and human approval for risky actions.

**Q4. Why run regex rails before LLM judges?**
Cheaper, faster, deterministic; they stop obvious cases before spending a model call.

**Q5. How do you evaluate a guardrail?**
Labelled attack and benign sets; measure block rate on attacks and false-positive rate on benign inputs; monitor in production.

**Q6. What is "defense in depth"?**
Several independent, imperfect layers (rails, least-privilege tools, monitoring, rate limits) so a single bypass isn't fatal.

**Q7. Redact or block PII?**
Redact when the task can continue without it (masked card number); block when the content itself is disallowed.

**Q8. What changed in NeMo Guardrails 0.25?**
`LLMRails` and Colang 1.x/2.x were deprecated in favour of the `Guardrails` class with the IORails engine driven by `config.yml` rails.

## 9. Further reading
* NeMo Guardrails docs: <https://docs.nvidia.com/nemo/guardrails/>
* OWASP Top 10 for LLM applications: <https://genai.owasp.org>
