# Code map

The backend is plain Python modules grouped by step: `enrichment/` prepares the data once,
`embedding/` turns dishes into vectors, `itinerary/` holds the safety filter and the prompts, and
`server.py` and `cli.py` are two front doors onto the same functions. `testing/` is the evaluation,
kept separate so it imports the real pipeline instead of re-implementing it.

| File | Lines | What it does |
|---|---|---|
| `backend/itinerary/planner.py` | 232 | The core. `filter_dishes` is the safety-critical step: region, allergens, spice and diet checked with plain set and number comparisons, failing closed when a value is missing. `build_daily_plan` spreads the safe dishes across the days. `generate_narrative` and `generate_narrative_rag` build the prompts that tell the model to write only from the approved dishes. |
| `backend/enrichment/enrich.py` | 204 | Runs once over the raw dish list. Maps every ingredient to allergens and diet exclusions from `ingredient_allergen_map.json` in code, lists any ingredient it cannot match, and asks `claude-haiku-4.5` only for a flavour profile. |
| `backend/embedding/build_embeddings.py` | 96 | Embeds a sentence per dish (name, course, region, ingredients, flavour, spice) with `all-MiniLM-L6-v2`, locally, into `dish_embeddings.npy`. |
| `backend/embedding/query.py` | 114 | Similarity search, and `rank_candidates_by_preference`, which re-orders the already-safe dishes by how close they are to the traveller's craving. It can re-order, never add. |
| `backend/server.py` | 154 | FastAPI app. `/api/meta` lists regions and allergens, `/api/search` runs a craving search, `/api/itinerary` runs filter, optional re-rank, plan and narrative. Serves `frontend/`. Holds the API key server-side. |
| `backend/cli.py` | 128 | The same pipeline as a terminal question-and-answer session. |
| `frontend/index.html` | 407 | The browser page: the form, the dish search and the itinerary view. Talks only to `/api/*`. |
| `testing/test_cases.py` | 94 | Seven cases chosen to stress the design: an easy one, fish plus shellfish (the hardest for Thai food), vegan in the South, mild in the North-East, a multi-allergen case and two cravings. |
| `testing/run_eval.py` | 185 | Sends every case down both arms with real API calls and saves the raw text, tokens and timing to `results.json`. No scoring here. |
| `testing/analyze_results.py` | 363 | Scores `results.json`: safety violations with a negation check, groundedness, cost and latency, then writes `scored_results.json` and `REPORT.md`. |

## Suggested reading order

1. `backend/itinerary/planner.py`: `filter_dishes` first, since it is the guarantee.
2. `backend/server.py`: `/api/itinerary`, to see the order the steps run in.
3. `backend/embedding/query.py`: how a craving changes the order, and why it cannot change the set.
4. `testing/REPORT.md`: what the evaluation found, including the false positives.

## The shape of one request

```
request (regions, days, allergens, diet, spice, optional craving)
  -> filter_dishes: drop every dish with an excluded allergen, wrong region, wrong diet or too spicy
  -> if a craving: re-rank the survivors by embedding similarity (local model)
  -> build_daily_plan: up to 3 dishes a day, repeating only once every dish has appeared
  -> one call to claude-sonnet-5 with only those dishes -> the written plan
```
