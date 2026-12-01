"""
05_run_agents.py — ask every synthetic household the UTDT survey question.

Run from the project folder, with the Ollama app open:
  python src/05_run_agents.py --show           print example prompts (no model call)
  python src/05_run_agents.py pilot            pilot, v1 (3 months)
  python src/05_run_agents.py pilot_v2b        pilot, v2b (3 months)
  python src/05_run_agents.py full             main run: v1 + v2b + leakage check

Information conditions:
  dated      (v1)   date + latest INDEC monthly and 12-month inflation (t-2 rule)
  nonumbers  (v2b)  date only, no numbers - like the real phone survey
  masked            numbers but no date - leakage check for v1

Answers are appended to outputs/agent_responses/responses.jsonl. If the script stops,
run it again: answers already saved are skipped.

Survey flow copies UTDT's questionnaire: the agent may say it doesn't know ("null");
then it gets the follow-up question in "centavos sobre cada peso", like a real respondent.
"""
import json
import re
import sys
import time
from pathlib import Path

import ollama
import pandas as pd
from tqdm import tqdm

MODEL = "qwen2.5:3b"            # the exact tag you pulled in Step 0
TEMPERATURE = 1.0
PROMPT_VERSION = "v1"
OUT = Path("outputs/agent_responses/responses.jsonl")

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
REGION_LABEL = {"CABA": "Ciudad de Buenos Aires", "GBA": "Gran Buenos Aires", "Interior": "interior del país"}

SYSTEM = (
    "Vas a responder una encuesta telefónica como la persona descrita. "
    "Respondé como respondería esa persona, con lo que sabe y su forma de pensar, "
    "no como un economista. No hay respuesta correcta."
)

# Exact UTDT wording
QUESTION = (
    "Comparando los precios de ahora con los de un año hacia delante, "
    "¿alrededor de qué porcentaje espera ud. que, en promedio, "
    "los precios suban en los próximos doce meses?"
)
# UTDT asks this only if the respondent says they don't know
FOLLOWUP = (
    "¿Cuántos centavos sobre cada peso espera ud. que, en promedio, "
    "los precios suban en los próximos doce meses?"
)

ANSWER_FORMAT = 'Respondé solo con este JSON: {"inflacion_12m": <número en %, o null si no sabés>, "razon": "<una frase corta>"}'
FOLLOWUP_FORMAT = 'Respondé solo con este JSON: {"centavos": <número, o null si no sabés>, "razon": "<una frase corta>"}'


def pct(x):
    """12.8 -> '12,8%' (Argentine decimal comma, as a household would hear it)."""
    return f"{x:.1f}".replace(".", ",") + "%"


def build_prompt(p, row, condition):
    fecha = f"Estamos en {MESES[row.month.month - 1]} de {row.month.year}."
    numeros = (f" El último dato de inflación que publicó el INDEC fue {pct(row.known_m)} en el mes "
               f"y {pct(row.known_12m)} en los últimos 12 meses.")
    if condition == "dated":          # v1: date + numbers
        contexto = fecha + numeros
    elif condition == "nonumbers":    # v2b: date only, like the real survey
        contexto = fecha
    elif condition == "masked":       # leakage check: numbers, no date
        contexto = "Imaginá un mes cualquiera de los últimos años." + numeros
    else:
        raise ValueError(f"unknown condition: {condition}")
    hogar = "Vivís solo/a." if p.household_size == 1 else f"En tu casa viven {p.household_size} personas."
    return (
        f"Tu perfil: tenés {p.age} años, sos {p.gender} y vivís en {p.place} ({REGION_LABEL[p.region]}). "
        f"Ocupación: {p.occupation}. Estudios: {p.education}. {hogar} {p.income_text}\n\n"
        f"{contexto}\n\n"
        f"Pregunta de la encuesta: {QUESTION}\n\n"
        f"{ANSWER_FORMAT}"
    )


def ask(messages):
    """One model call. Retries if Ollama errors (e.g. the app isn't open yet)."""
    for attempt in range(5):
        try:
            resp = ollama.chat(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM}] + messages,
                format="json",  # makes small models return valid JSON
                options={"temperature": TEMPERATURE, "num_predict": 200},
            )
            return resp["message"]["content"]
        except Exception as e:
            print(f"  model call failed ({e}); retrying in {2 ** attempt}s")
            time.sleep(2 ** attempt)  # wait 1, 2, 4, 8, 16 s
    return None


def parse(text, key="inflacion_12m"):
    """Return (number, reason). (None, ...) means 'no sé' or an unreadable answer."""
    try:
        d = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except (AttributeError, ValueError, TypeError):
        return None, None
    try:
        return float(d[key]), d.get("razon")
    except (KeyError, ValueError, TypeError):
        return None, d.get("razon")


def done_keys():
    if not OUT.exists():
        return set()
    with OUT.open(encoding="utf-8") as f:
        return {(r["month"], r["persona_id"], r["condition"]) for r in map(json.loads, f)}


def load_inputs(months):
    personas = pd.read_csv("data/processed/personas.csv")
    monthly = pd.read_csv("data/processed/monthly.csv", parse_dates=["month"])
    monthly = monthly[monthly["month"].isin(pd.to_datetime(months))]
    missing = set(pd.to_datetime(months)) - set(monthly["month"])
    assert not missing, f"months not in monthly.csv: {sorted(missing)}"
    return personas, monthly


def run(months, condition):
    personas, monthly = load_inputs(months)
    done = done_keys()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as f:
        for row in monthly.itertuples():
            m = row.month.strftime("%Y-%m")
            for p in tqdm(list(personas.itertuples()), desc=f"{m} {condition}"):
                if (m, p.persona_id, condition) in done:
                    continue

                # Question 1: percent
                msgs = [{"role": "user", "content": build_prompt(p, row, condition)}]
                text = ask(msgs)
                value, reason = parse(text)

                # Question 2 (only if "no sé"): centavos per peso, same as the real survey
                followup, text2 = False, None
                if value is None and text:
                    followup = True
                    msgs += [{"role": "assistant", "content": text},
                             {"role": "user", "content": f"{FOLLOWUP}\n\n{FOLLOWUP_FORMAT}"}]
                    text2 = ask(msgs)
                    value, reason = parse(text2, key="centavos")

                f.write(json.dumps({
                    "month": m, "persona_id": p.persona_id, "condition": condition,
                    "model": MODEL, "temperature": TEMPERATURE, "prompt_version": PROMPT_VERSION,
                    "value": value,            # None = still didn't know after the follow-up
                    "reason": reason,
                    "followup": followup,      # True = said "no sé" to the first question
                    "raw": text, "raw_followup": text2,
                }, ensure_ascii=False) + "\n")
                f.flush()


def summary():
    """Quick look at what is saved so far: answers, 'no sé' rate, spread."""
    if not OUT.exists():
        return
    r = pd.read_json(OUT, lines=True)
    s = r.groupby(["month", "condition"]).agg(
        answers=("persona_id", "size"),
        said_no_se=("followup", "mean"),
        no_number=("value", lambda v: v.isna().mean()),
        median=("value", "median"),
        mean=("value", "mean"),
        distinct_values=("value", "nunique"),
    ).round(2)
    print("\n" + s.to_string())


# Months (decided in Step 3, written in notes.md before running)
MAIN = [f"{y}-{m:02d}-01" for y in (2023, 2024) for m in range(1, 13)]           # 24 months
HOLDOUT = [f"2025-{m:02d}-01" for m in range(1, 13)]                              # all 12 months of 2025
LEAKAGE = ["2023-11-01", "2024-01-01", "2024-06-01", "2025-04-01", "2025-08-01", "2025-12-01"]
PILOT = ["2023-11-01", "2024-01-01", "2024-06-01"]

RUNS = {
    "pilot":     [(PILOT, "dated")],
    "pilot_v2b": [(PILOT, "nonumbers")],
    "full":      [(MAIN + HOLDOUT, "dated"),       # v1:  120 x 36 = 4,320 calls
                  (MAIN + HOLDOUT, "nonumbers"),   # v2b: 120 x 36 = 4,320 calls
                  (LEAKAGE, "masked")],            # leakage check: 120 x 6 = 720 calls
}

if __name__ == "__main__":
    if "--show" in sys.argv:
        personas, monthly = load_inputs(["2024-01-01"])
        p, row = next(personas.itertuples()), next(monthly.itertuples())
        for cond in ("dated", "nonumbers", "masked"):
            print(f"===== {cond}\n{build_prompt(p, row, cond)}\n")
        sys.exit()

    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in RUNS:
        sys.exit(f"Say which run: {', '.join(RUNS)}  (e.g. python src/05_run_agents.py pilot_v2b)")
    for months, condition in RUNS[name]:
        run(months, condition)
    summary()