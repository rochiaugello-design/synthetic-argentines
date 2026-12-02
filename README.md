# Synthetic Argentines

**Can AI agents stand in for real people in a survey? I built 120 AI "twins" of Argentine households and asked them the question Universidad Torcuato Di Tella has asked real Argentines every month since 2006: how much do you expect prices to rise over the next 12 months?**

**Result:** they don't think like Argentines. Shown the latest official inflation figures, the AI households repeat them, matching a naive "next year = last year" rule to within 0.7 points in 2025. Shown no numbers, they guess about 4% in every month, even when real inflation was above 200%. Meanwhile, real households predicted 2025 inflation to within 6 points, more accurately than professional economists.

![Shown an official number, AI households repeat it; real Argentines don't](outputs/charts/01_headline.png)

---

## Why this matters

Companies are starting to use AI personas ("synthetic respondents") instead of surveying real people. That only works if the personas reason like the people they stand for. Argentina is a hard, informative test: inflation went from about 100% to almost 300% and back down to about 30% between 2023 and 2025, and real people's expectations moved in ways that experts and simple rules did not. Rather than asking whether AI personas sound plausible, this project checks them against a long-running real survey.

## Data

| Source | What | Period |
|---|---|---|
| [UTDT Encuesta de Expectativas de Inflación](https://www.utdt.edu/cif) (Centro de Investigación en Finanzas, fieldwork by Poliarquía) | Real households' 12-month expectations: national mean and median ([datos.gob.ar](https://www.datos.gob.ar/dataset/sspm-expectativas-inflacion), CC BY 4.0); by region and income, transcribed from the monthly reports | 2023–2025 |
| BCRA REM | Professional forecasters' median 12-month forecast | 2023–2025 |
| INDEC | National CPI index, used for what agents were told and what actually happened | 2017–Oct 2026 |

Data issues found and fixed: in the datos.gob.ar file, mean and median are swapped for Nov 2022 – Mar 2023 (confirmed against the January 2023 UTDT report).

## Method

- **Personas:** 120 synthetic households, 20 in each region × income cell (CABA, Gran Buenos Aires, interior × low/high income), with age, gender, education, occupation and household size. Income is described in words, not pesos, since peso amounts lose meaning under high inflation. The same 120 personas answer every month.
- **Question:** UTDT's exact wording, in Spanish. As in the real survey, agents can say "no sé" and then get the follow-up question in "centavos sobre cada peso".
- **What agents know:** only information published before the survey's fieldwork. UTDT interviews in the first ~10 days of the month and INDEC publishes mid-month, so the latest figure available is from two months earlier.
- **Two information conditions**, decided before seeing full results and both reported:
  - **v1:** date + latest official monthly and 12-month inflation
  - **v2b:** date only, no numbers, like the real phone survey
- **Model:** `qwen2.5:3b`, run locally with Ollama, temperature 1.0. 9,360 model calls in total.
- **Aggregation:** like UTDT. Means trimmed at the 10th/90th percentiles, regions weighted by population (CABA 7%, GBA 24%, interior 69%, approximate).
- **Periods:** Jan 2023 – Dec 2024 (main window) and all of 2025 (holdout, after the model's training data).

## Results

**1. Shown numbers, AI households copy them.** About 40% of v1 answers exactly equal the 12-month figure in the prompt, and another ~10% (in 2023–24) equal the monthly figure. In 2025, v1's average distance from the naive "last 12 months" rule is 0.7 points.

**2. Neither version resembles real households.** Mean absolute distance from real households' expectations, in points:

| | 2023–24 | 2025 |
|---|---|---|
| Experts (REM) | 34.7 | 15.5 |
| AI households, shown numbers (v1) | 72.2 | 26.6 |
| AI households, no numbers (v2b) | 95.3 | 34.3 |

Professional economists are closer to what households think than the AI households are.

**3. AI households get group differences backwards.** In 2023–24, Gran Buenos Aires households expected 4.2 points more inflation than the interior, and low-income households 7.7 points less than high-income ones. v1 agents get both gaps the wrong way round; v2b shows no gaps at all.

![AI households get the differences between groups backwards](outputs/charts/02_group_gaps.png)

**4. Real households were the best forecasters of 2025.** Mean absolute error against realized 12-month inflation (2025 survey months with a full year of data): households 6 points, experts 10, AI without numbers 30, naive rule 36, AI with numbers 37.

![Real households predicted 2025 inflation better than economists, and far better than AI](outputs/charts/03_accuracy.png)

**5. Without numbers, agents lose all sense of scale.** v2b answers about 4% in every month of 2023–24, when real inflation was 100–290%, while writing crisis-sounding reasons ("la crisis económica ha afectado los precios"). They say "no sé" 14% of the time, closer to real respondents (~8% give no number) than v1 (under 1%).

**6. Answers cluster instead of spreading.** AI households give 5–10 distinct values out of 120 in a typical month. In November 2024 they split almost evenly between the monthly figure (3.5%) and the annual one (209%), so their median collapsed from 241% to 3.5% for a single month.

**Inconclusive:** reaction to the latest monthly print (regression of month-to-month changes) is too noisy to read for anyone, households included, with 95% confidence intervals spanning zero.

## Is it memory?

The model's training data likely covers 2023–24, so agents could be recalling history instead of reasoning. Two checks suggest they are not:

- **Hiding the date changes nothing.** With the same numbers but no date, the median is identical in 5 of 6 test months. The exception, June 2024, is a switch to copying the monthly figure, not recall.
- **v2b ignores the date entirely,** answering ~4% whether it is 2023 or 2025.

So the copying is a property of how the model uses the prompt, not leaked knowledge of the outcome.

## Limitations

- **One small model** (3B parameters, chosen to run free on a laptop). Larger models may behave differently; this shows how *this* model fails, not all models.
- **v1 assumes households know the official figures.** Real respondents get only the question. v2b brackets the other extreme, but real knowledge lies somewhere in between.
- **24 + 12 months** is a short series, so differences are described, not formally tested, except where noted.
- **Regional and income figures** for 2023–24 were transcribed from UTDT's monthly reports. For Feb–Oct 2023, income-group levels were derived from reported monthly changes (about 1 point off where checkable). From 2024, UTDT proxies income with education level.
- **Weights** for regions are approximate population shares (they reproduce UTDT's national mean closely).
- Agents always have a persona and a phone-survey framing; other framings could change results.

## Reproduce

Requires Python 3.11+ and [Ollama](https://ollama.com) with `qwen2.5:3b` pulled. Raw data is in `data/raw/`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b

python src/02_clean.py                 # build data/processed/monthly.csv
python src/02b_first_chart.py          # real data overview chart
python src/03_baseline.py              # naive baseline
python src/04_personas.py              # 120 personas
python src/05_run_agents.py full       # ~9,360 model calls, ~6 h on a MacBook Air (already saved in outputs/)
python src/06_evaluate.py              # results tables in outputs/results/
python src/07_charts.py                # charts in outputs/charts/
```

All 9,360 agent answers, with their reasons, are in `outputs/agent_responses/responses.jsonl`, so you can rerun the evaluation without the model.

## About

Built by Rosario Augello, Economics and Cognitive Science student at Barnard College (Columbia University). Questions and feedback welcome: [LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE).
