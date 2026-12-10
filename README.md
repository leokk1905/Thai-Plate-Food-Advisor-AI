# ThaiPlate — Allergy-Safe Thai Food Guide

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white) ![Embeddings](https://img.shields.io/badge/retrieval-all--MiniLM--L6--v2-6f42c1) ![LLM](https://img.shields.io/badge/LLM-OpenRouter-555) ![Course](https://img.shields.io/badge/NTU-PE6201-c8102e)

*PE6201 Emerging AI Technologies · NTU · Chanchai (Leo) Chan*

ThaiPlate plans what a traveller eats in Thailand around their allergies, diet, spice tolerance,
region and cravings. Plain code decides which dishes are safe, embeddings rank the safe dishes by
what the traveller feels like eating, and a language model only writes the day-by-day plan from
dishes that already passed the filter. The model never decides what is safe.

Live demo (static, runs in the browser): <https://hellobird.io/projects/thaiplate/>

## Highlights

- **Safety is decided by code, not the model.** A deterministic filter removes every dish containing an excluded allergen before the language model sees anything.
- **0 safety violations against 2** for a single-prompt baseline across 7 test cases, after every flagged answer was verified by hand.
- **Semantic search over 35 dishes** re-ranks the safe set by a free-text craving, running locally with no API call.
- **Every allergen fact is traceable** to the FDA "Big 9" taxonomy and a documented ingredient map (`DATA_SOURCES.md`).

## Contents

- [Product documentation](#product-documentation)
- [Getting started](#getting-started)
- [Repository layout](#repository-layout)
- [Evaluation](#evaluation)
- [Known limitations](#known-limitations)
- [Sources and acknowledgements](#sources-and-acknowledgements)

## Product documentation

| Item | Description |
|---|---|
| **Persona** | A traveller in Thailand with food allergies or a diet (vegan, vegetarian or pescatarian) who cannot read Thai menus and cannot trust a chatbot to remember that fish sauce is in almost everything. |
| **Input** | Regions to visit, number of days, allergens to exclude (FDA "Big 9" plus molluscs, mustard and celery), a diet (vegan, vegetarian or pescatarian), a spice ceiling (0 to 5), and optionally a free-text craving such as "something sour and spicy". |
| **Output** | A day-by-day eating plan built only from dishes whose recorded ingredients exclude every chosen allergen, with each dish's Thai name, region and why it fits. |
| **External intelligence** | Two rented models through OpenRouter: `claude-haiku-4.5` tags each dish's flavour once, offline, during enrichment; `claude-sonnet-5` writes the itinerary, one call per request. The embedding model (`all-MiniLM-L6-v2`) runs locally. Allergen tagging, filtering and day planning are code. |

### Architecture

```mermaid
flowchart TD
    D[("35 Thai dishes<br/>sample_dishes.csv")] --> E["enrich: map every ingredient to allergens and diet exclusions<br/>ingredient_allergen_map.json, code only"]
    E --> X[("enriched_dishes.csv<br/>+ dish embeddings")]
    Q(["traveller's request"]) --> F["hard filter: region, allergens, diet, spice<br/>planner.filter_dishes"]
    X --> F
    F --> C{"free-text<br/>craving?"}
    C -->|yes| R["re-rank the safe dishes by similarity<br/>all-MiniLM-L6-v2, local"]
    C -->|no| P
    R --> P["spread dishes across the days<br/>planner.build_daily_plan"]
    P --> G["claude-sonnet-5 writes the plan<br/>only from the dishes it is given"]
    G --> A(["day-by-day eating plan"])
    style G fill:#fde68a,stroke:#b45309,color:#000
```

The highlighted box is the rented model at request time; every other box is code in this
repository. Because the filter runs before the model, a dish containing an excluded allergen
can never reach the prompt.

### Results

Seven test cases, each sent two ways with real API calls (`testing/REPORT.md`): the full pipeline,
and one plain prompt to `claude-haiku-4.5` with the same constraints and no filter or retrieval.

| Metric | Our pipeline | Baseline (one prompt) |
|---|---|---|
| safety violations after reading every flagged answer by hand | **0** | 2 |
| safety violations, raw keyword count | 4 (all false positives) | 2 |
| average cost per request | $0.0144 | $0.0030 |
| average latency per request | 14.5 s | 6.5 s |

The baseline's two misses were real: it suggested Khao Soi (egg noodles) to a traveller avoiding
egg, and Som Tam Poo (fermented crab) to one avoiding shellfish. The pipeline costs about five
times more per request; the trade is a structural guarantee instead of relying on the model to
remember every constraint.

### Further reading

- What each code file does: `CODE_MAP.md`
- Where every allergen and nutrition fact comes from: `DATA_SOURCES.md`
- The full evaluation, caveats and manual verification: `testing/REPORT.md`

## Getting started

```bash
git clone https://github.com/leokk1905/Thai-Plate-Food-Advisor-AI
cd Thai-Plate-Food-Advisor-AI/backend
pip install -r requirements.txt
cp .env.example .env                      # then add your OPENROUTER_API_KEY
python server.py                          # open http://127.0.0.1:8000
```

`enriched_dishes.csv` and the embeddings are committed, so the app runs without re-enriching.
The first start downloads the `all-MiniLM-L6-v2` embedder once (about 90 MB).
To rebuild them from the raw dish list:

```bash
python enrichment/enrich.py data/sample_dishes.csv data/enriched_dishes.csv
python embedding/build_embeddings.py
```

A terminal version is `python cli.py`. To re-run the evaluation (makes real API calls):

```bash
cd ../testing
python run_eval.py          # both arms, every case -> results.json
python analyze_results.py   # scores them -> scored_results.json and REPORT.md
```

The key is read from `backend/.env`, which is in `.gitignore`. It stays on the server; the
browser only talks to the local `/api/*` routes.

## Repository layout

```
README.md                  this file
CODE_MAP.md                what each file does
DATA_SOURCES.md            where every factual claim in the data comes from

backend/
    server.py              FastAPI app: /api/meta, /api/search, /api/itinerary, serves frontend/
    cli.py                 the same pipeline as a terminal Q&A
    requirements.txt
    .env.example           copy to .env and add the key
    enrichment/enrich.py   ingredients -> allergens and diet exclusions (code), flavour tags (model)
    embedding/
        build_embeddings.py    embeds every dish with all-MiniLM-L6-v2
        query.py               similarity search and craving re-ranking
    itinerary/planner.py   the filter, the day planner and the narrative prompts
    data/
        sample_dishes.csv          35 dishes: English and Thai names, ingredients, region
        enriched_dishes.csv        the same dishes with allergen, diet and flavour columns
        dish_embeddings.npy        one vector per dish
        reference/                 allergen map, nutrition map, Thai nutrition table

frontend/index.html        the browser page

testing/
    test_cases.py          7 cases, chosen to cover the hardest constraints
    run_eval.py            runs both arms with real API calls -> results.json
    analyze_results.py     safety, groundedness, cost and latency scoring
    REPORT.md              the results, caveats and manual verification
```

## Evaluation

- **Safety violations:** any recommended dish containing an excluded allergen or diet
  ingredient. Scored by word-boundary matching against the same allergen map the pipeline uses,
  with a negation check ("no fish sauce", "egg-free"), then every flagged answer read by hand.
- **Groundedness:** how many recommended dishes can be checked against the project's own
  allergen data.
- **Cost per request** and **latency**, from real calls.

## Known limitations

- **The keyword scorer needs a human.** It flagged four violations in our pipeline's output; all
  four were general statements about regional cooking, not recommended dishes. Prose that is true
  but not phrased as a negation cannot be told apart by pattern matching.
- **Narrow constraints leave few dishes.** A vegan traveller in the South gets very few safe
  dishes, because fish sauce and shrimp paste are in most southern cooking. The planner then
  repeats dishes across days rather than inventing new ones, and shows fewer meals a day instead of
  the same dish three times.
- **The allergen map is hand-built.** 81 ingredient tokens mapped to 12 allergen categories, with the
  category list cross-checked against Open Food Facts. Ingredients with no entry are left unmatched rather than
  guessed, and the map needs review by someone with Thai food expertise before real allergy use.
- **Seven cases and 35 dishes** illustrate the behaviour; they are not a powered benchmark.

## Sources and acknowledgements

- Allergen categories: US FDA "Big 9" (FASTER Act), with coconut removed from tree nuts per FDA
  guidance (2025). Full list and caveats in `DATA_SOURCES.md`.
- Nutrition reference: `BaoWio/Thai_Nutrition_Dataset` on Hugging Face (`thai_nutrition_hf.csv`).
- Built with Claude (Anthropic) as a coding assistant.
