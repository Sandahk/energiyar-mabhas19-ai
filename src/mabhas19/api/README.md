# `mabhas19.api` and `mabhas19.generation` (M1 closed pilot)

A usable Persian Mabhas 19 chatbot on top of the **frozen** retrieval engine. No language model
is involved: every answer is composed deterministically from one retrieval result.

```
question → frozen engine (router, BM25 + E5 + RRF, structured plan → admission → coverage
           → execution → certification)
         → answer composer (generation/composer.py) → provenance checks (generation/provenance.py)
         → typed answer (generation/contract.py) → API → chat page
```

## Safety contract (closed pilot only)

- A table answer uses only rows the engine certified; each value is read from its own row's
  certified output cell, exactly as printed. No arithmetic.
- Every number shown comes from the question or a certified row (values and conditions), or
  from source metadata (captions, pages, section numbers) and the engine's own outcomes.
- Every answer cites its source. A table answer and a table refusal show the interpretation
  echo, rendered from the engine's plan.
- A typed refusal stays a refusal; the composer cannot turn it into a value.
- Prose answers are verbatim excerpts of retrieved sections (1–3), never paraphrased.
- Every answer passes the provenance checks before it is returned. An answer that fails any
  check is replaced by a refusal that shows nothing, and the violation is logged.
- The server starts only when the live engine matches the Final-8 candidate pins (retrieval
  module hashes, curated tree, schemas, scope map, chunks, BM25/RRF/E5).

## Response types

| Type | Shows |
|---|---|
| `structured_value` | Value, unit, row label, printed conditions, table and page, linked source issues or conflicts, interpretation echo |
| `prose` | 1–3 verbatim excerpts with section number, title and page |
| `clarification` | A Persian question for the one missing or ambiguous item, with the printed choices as buttons (or a free-text field), interpretation echo |
| `refusal` | Why the engine cannot answer safely, what is missing, the printed options when a name is ambiguous, interpretation echo |
| `out_of_scope` | Why the question is outside the loaded corpus, and the covering regulation when the scope map names one |

### Clarifications (pre-pilot usability pass)

A refusal that the engine typed as one missing or ambiguous item becomes a question for that
item. The retrieval engine is unchanged; the composer only reads its typed outcome.

| Engine outcome | Question | Choices |
|---|---|---|
| `missing_required_dimension` (category) | «برای پاسخ دقیق، لطفاً اقلیم را مشخص کنید.» etc. | The printed domain: climate classes, energy ratings, building groups, years |
| `missing_required_dimension` (row of a main table) | «کدام جزء…/محل مصرف… منظور است؟» | The table's printed row labels (up to 16) |
| `missing_required_dimension` (interval) | «مساحت زیربنای ساختمان چقدر است؟» | Free text, prefixed with the dimension word; no example number |
| `ambiguous_entity` | «کدام جزء…/نوع کاربری دقیق‌تر کدام است؟» | The printed candidates the engine could not choose between |
| `unresolved_constraint` / `no_structured_anchor`, one resolved entity and its printed quantity | «منظور شما «λ» برای «…» است؟» | That printed quantity only; for R asked of an Appendix 7 material, a note that the source prints λ, that R depends on thickness and that nothing is calculated |

- **Choices are printed values only.** `generation/options.py` reads them from the curated
  store, and the provenance check re-derives them independently: an option that is not printed
  in its own table is a violation and the answer becomes a refusal.
- **A choice never answers anything itself.** The page sends the original question and the
  choice; the server adds the choice in parentheses (`question (اقلیم 3B)`) and the frozen
  engine runs again with every gate. The next answer may be a value, another clarification or
  a refusal.
- **Matched only by the quantity's name:** when the candidate rows share no word with the
  question beyond the requested quantity (an external wall's «ضریب انتقال حرارت» matched only
  the window rows of table 19-5-2), no choice is offered; the refusal says the item was not
  found in that table.
- A clarification is never shown with a value; the refusal behind it stays in the answer
  (`refusals`) and in the log.

## Running

```sh
uv run --group embeddings python -m mabhas19.api.server            # http://127.0.0.1:8019/
uv run python -m mabhas19.api.server --mode lexical --allow-unpinned  # development only
```

The server listens on the loopback interface only. It has no authentication, so remote
testers reach it through a private tunnel or VPN (see below); `--allow-network` exists only for a
trusted private network.

| Endpoint | |
|---|---|
| `GET /` | Persian RTL chat page |
| `POST /api/ask` `{"question", "participant", "clarify"?}` | `{"answer": <Answer>, "latency_ms"}`; `clarify` = `{"parent", "field", "kind": "option"\|"free"\|"city", "text"}` continues a clarification (a climate question takes `option` or a listed `city` only; anything else is 400) |
| `GET /api/cities` | `{"cities": [{"name", "key"}]}`: the certified city list for the climate question's city path |
| `GET /api/health` | Status, pilot warning, privacy notice, engine mode and pins |
| `POST /api/feedback` `{"request_id", "rating": "up"\|"down", "note", "participant"}` | Records feedback |

`participant` is optional: a pseudonymous pilot ID of 1–40 ASCII letters, digits, `-` or `_`
(`engineer_01`, `student_03`). The page generates `pilot-xxxxxx` once, keeps it in the browser and
lets the tester change it; anything else (a name with spaces, an email) is refused. No account,
password or email exists.

## Logs (`data/chat/`, git-ignored, append-only)

| File | One line per | Holds |
|---|---|---|
| `requests.jsonl` | question (immutable) | timestamp, request ID, participant, `follow_up` (parent request, field, option/free, added text), question (raw and normalized), route and scope, plans, interpretation echo, certified rows, typed outcomes, prose chunks, response type, `structured_answer`, refusals, clarifications (field, choices), sources, provenance violations, latency, engine, `auto_hint` |
| `feedback.jsonl` | rating | timestamp, request ID, participant, `up`/`down`, note |
| `reviews.jsonl` | manual review | timestamp, request ID, reviewer, `reviewed`, `answer_correct`, `answerable`, `triage`, `wrong_regulatory_value`, `unsupported_numeric_claim`, note |

A review never edits the request log. A later review of the same request supersedes the earlier
one. `answer_correct` and `answerable` take `yes`, `no`, `uncertain` or `not_applicable`;
`triage` is one of `correct_answer`, `routing`, `deterministic_recall`,
`semantic_interpretation`, `prose`, `out_of_scope` or `presentation`, set by a person, never by a
model. No credential, header, environment value or client address is logged.

## Closed pilot (M2)

```sh
uv run python -m mabhas19.cli.pilot_report pending                 # questions not yet reviewed
uv run python -m mabhas19.cli.pilot_report review --request <id> \
    --correct yes|no|uncertain|not_applicable --answerable yes|no|uncertain|not_applicable \
    --triage <class> [--wrong-value] [--unsupported-number] [--note "..."] [--reviewer name]
uv run python -m mabhas19.cli.pilot_report report                  # data/chat/reports/
```

The report reads the logs only. It lists, in this order:

1. **Safety:** wrong regulatory values and unsupported numeric claims found by review, and
   provenance violations caught at answer time.
2. **Usage:** participants, questions, questions per participant, errors.
3. **Answer rate:** structured, prose, refusal and out-of-scope answers.
4. **Feedback:** rate, up, down, negative rate, notes.
5. **Reviewed quality:** correct, incorrect, uncertain; unanswered but answerable; genuinely
   unsupported.
6. **Failure taxonomy** and **latency**.

- **Hard safety criterion:** no unflagged wrong regulatory value in reviewed answers; any wrong
  value is investigated immediately.
- **Product measure:** the real answered and useful rate, with no target set in advance.
- **M3 choice:** the largest meaningful real-user failure bucket, not Final-N counts.

During the pilot the retrieval engine stays frozen (the Final-8 pin guard stays on). A
retrieval problem found by a real question is logged and reviewed, not fixed.

### Pre-pilot routing patch (2026-11-13)

One approved patch before M2, in the router's intent wording only (two families):

- **Energy limit:** «حد مجاز / حداکثر / سقف / بیشینه مصرف انرژی», «مصرف مجاز انرژی» name the
  Appendix 3 output; missing occupancy, area band or rating are still asked, never assumed.
- **U of an opaque element:** «ضریب انتقال حرارت / U / U-value» of an element table 19-5-1
  prints (walls, roofs, floors, opaque doors) is about 19-5-1, never 19-5-2. The engine still
  refuses the U slot; the answer explains that the requirement is a minimum R and offers the
  printed R as an explicit choice. A shown R carries a notice that it is R, not U. No U = 1/R.

The pin guard compares with Final-8 after applying `eval/retrieval/m2_prepilot_pins.yaml`
(only `retrieval/router.py`'s hash, from its Final-8 value). Sanity check: the frozen
paraphrase set `eval/prepilot/paraphrases.yaml` (development only, not a benchmark).

### Follow-up orchestration (2026-11-13)

`api/orchestration.py`, over the unchanged engine (router, planner, admission, PlanCoverage,
certification, curated data, schemas and `provenance.py` untouched). Every value shown still
comes from one ordinary engine call that passed its own provenance check.

- **City for climate.** The climate question also offers a city chosen from the certified city
  list (see «City selector» below); the city is looked up
  through the engine as «رده اقلیمی شهر …» (Appendix 2 and table 19-3-2). Only rows printed with
  exactly that name (after spelling normalization; a station in parentheses, «تهران (مهرآباد)»,
  is the same city) are used: no partial, nearest-city or province match, and other rows the
  engine returns («بندر بوشهر» for «بوشهر») are never used. One printed class: the question
  continues with that class added and the city rows are shown with the answer
  (`Answer.context`). Different classes (Isfahan 3B/4B, SI-0009): none is chosen; both rows
  are shown and only those classes are offered. Unknown: the climate question again. The class
  is passed on unchanged: Ardabil's 5C uses the printed «5B,5C» column of 19-5-1 and is still
  refused by Appendix 3 (SI-0001, SI-0002).
- **Side by side.** When the only item missing from an Appendix 3 lookup is the energy rating
  (A-D) or the residential area band, each printed value is asked as its own fully specified
  engine call and the certified values are shown together (one row each; no rating is chosen).
  Any other difference between the candidates (row, quantity, unit, source issues, notices, a
  conflict, anything unresolved) keeps the question. Row choices (public/private office, wall
  type, material, density, equipment) are always asked. No value is ever skipped or merged
  because values happen to be equal.
- `composite_problems` checks a combined answer against the checked answers it was built from
  (identical values and context rows, every number shown, notices, sources, echo, options a
  subset of the printed options); a combination that fails is not shown (the plain engine
  answer is, and the reason is logged as `orchestration_rejected`).

### Wording rules and row groups (2026-11-17)

`api/wording.py` (reviewed lists, no model) and `api/orchestration.py`; composer
`m2-composer-5` (now `m2-composer-6`, see City selector). Principle: a simple wording difference is normalized automatically; an obvious
broad family is identified and then clarified with printed rows only; a meaning-changing
interpretation is never guessed. Frozen cases: `eval/clarify/natural1.yaml` (40 questions,
expected behaviour written before the code).

- **Wording** (rewritten before the engine reads the question; a note says so):
  «یو ولیو / یوولیو / یو-ولیو» → «U-Value», «اس اچ جی سی» → «SHGC», «یکنواختی روشنایی» →
  «یکنواختی نور», «آبگرمکن گازی» → «آبگرمکن گازسوز», «بخاری گازی» → «بخاری گازسوز», «سینک
  ظرفشویی» → «ظرفشویی», «دوش حمام» → «دوش», and «اداره» → «اداری» only when an energy-use,
  daylight or lighting-uniformity quantity is asked. Arabic letters, ZWNJ and singular/plural are
  normalized by the engine itself. A question no rule matches reaches the engine exactly as typed.
- **Concept rows** (only together with that table's quantity; a note says so): «اسپلیت» →
  «کولر گازی» (efficiency), «دفتر کار» → «اداری و فضاهای کار» and «سالن ورزشی» → «فضاهای
  ورزشی» (lighting uniformity), «پکیج دیواری» → «پکیج» (the engine then asks which of the two
  printed packages).
- **Row groups** (only when the engine could not answer): «بام» with a thermal resistance →
  choose one of the two printed roof rows of 19-5-1; «پنجره» with a U-value → choose fixed or
  operable; «پنجره» with an SHGC → the four printed percentage bands, each looked up and shown side
  by side when a climate is known (otherwise chosen). Never when the question already names a
  row, a band, another element or both quantities.
  When a row is chosen, it replaces the family word in the question («برای بام …» → «برای سقف
  مجاور فضای آزاد …»); the broad word is never kept beside it, so later steps (climate, city)
  ask the engine about the printed row only.
- **A quantity with no row** (19-5-5 hot-water temperature, 19-5-6 daylight sufficiency, 19-5-7
  lighting uniformity): the table's printed rows are offered only when no other content word is
  left in the question (so «استخر» or «حمام» keeps the refusal).
- **19-5-6 area band:** an office or commercial use without its printed area band shows both
  printed rows side by side.
- **SHGC fix:** a 19-5-2 row clarification offers only the rows of the quantity the question
  names (an SHGC request never offers U-value rows).
- Never mapped (meaning changes): school → «آموزشی», hospital → «درمانی», shop → «تجاری»,
  bathroom → «دوش و وان», «دستشویی» → «روشویی», shading coefficient → SHGC, «بازشو» →
  «متحرک».
- Row-group clarifications are checked by `_choice_problems` (printed options only, no value, no
  number without a source) and keep the engine's checked excerpts; band answers go through
  `composite_problems`. Wording notes are fixed texts without numbers.
- The closed normalizer experiment's frozen code fingerprint covers this module, so its manifest
  no longer verifies; that experiment is closed and is never re-run.

### Structured rescue (2026-11-17)

`api/quantities.py` + `orchestration.rescue`. The engine's router treats a question as a table
lookup only when it also names a row or a printed condition; a value request that names only
the quantity («حداکثر SHGC مجاز چقدره؟») or the quantity and a city («برای اردبیل حد مجاز مصرف
انرژی چقدره؟») was answered with prose. When the engine returns prose or out of scope and the
question (1) names exactly one table quantity (its printed / table-definition names), (2) asks
for a value, (3) contains nothing else but filler, a printed climate code or an exact printed
city, and (4) is not conceptual, the answer is typed instead:

- a city is looked up through the certified city lookup (conflicts kept, no province or
  nearest city); a class the table does not print (Ardabil 5C in Appendix 3) is a typed
  refusal shown with the city's certified rows;
- a table with at most 16 printed rows (19-5-1, 19-5-2 by quantity, 19-5-5) offers them; the
  city's printed class is carried to the next step;
- larger tables (Appendix 3, 19-5-3/4, Appendix 7) and U (printed as U for transparent and as R
  for opaque parts) get a typed refusal asking for the row.

One engine refusal is also replaced, narrowly: when the engine read the words left besides
the quantity as an unknown row of the quantity's climate-dependent table and those words are an
exact printed city (the certified lookup decides; «حداقل مقاومت حرارتی برای اردبیل» → 5C → the
element choice). Conceptual questions, anything naming another thing, an unprinted city or any
other unknown word, and every other engine refusal are untouched. Frozen cases:
`eval/clarify/structured1.yaml` (27/27).

Narrow quantity phrasings (2026-11-20, `eval/clarify/quantity2.yaml`): (A) «آب گرم» with «چند
درجه» / «دما» names the hot-water temperature (19-5-5), never «آبگرمکن» and never with
«برگشت / رفت / خط / مخزن / دیگ / بویلر / لوله / گرمایش / شوفاژ»; (B) «حداقل R» / «R
حداقل(ش)» names the minimum thermal resistance (19-5-1), never with «نسبت R» (the 19-3-3 R
ratio) or «ضریب رفتار R»; (C) «چه <quantity name> … داره / دارد / داشته باش» is a value
request (only the words of the phrase itself are consumed; «چه نقشی / تعریفی / کاربردی دارد»
stays conceptual). «برای محاسبه» gets no special handling.

Row choices (2026-11-20, `orchestration.row_choice`): a printed row chosen from any row
clarification (the engine's own or a row group / rescue) becomes the follow-up's only name for
the thing - the quantity's printed name + the printed row + only the conditions the user wrote (a
printed climate code, «رده X», a printed city). The user's other words are dropped, so «برای
دیوار بیرونی حداقل R» -> «دیوار خارجی مجاور فضای باز» -> «تهران» reaches the certified 3B
value instead of a refusal of «بیرونی». A question with any other number keeps the plain
follow-up.

### City selector (2026-11-20, contract `m2-answer-4`, composer `m2-composer-6`)

A climate clarification no longer has a text box. It has two explicit paths on the page,
«انتخاب اقلیم» (the printed classes) and «انتخاب شهر» (`Clarification.city_select`): a list
of the 77 printed cities, derived by `api/cities.py` from the same curated records the certified
lookup answers from (Appendix 2 and table 19-3-2, a printed station is the same city, one entry
per `label_key`); no second city list is kept anywhere. The search box only filters that list
(the same key: Arabic ي/ك as ی/ک, آ as ا, spaces and ZWNJ ignored; plain substring). No fuzzy
match, edit distance, Latin alias or nearest city. Only a click on a listed city sends a
follow-up (`kind: "city"`, its exact listed name); the server refuses an unlisted name, a city
for any other field, and typed text (`kind: "free"`) for a climate question. The chosen city
then follows the certified path above (lookup -> printed class -> the selected row and
quantity -> unchanged engine -> certification + provenance). Isfahan (3B / 4B, SI-0009) shows
both printed rows and offers only those two classes (no city path on that step). A city written
in the question itself is still read by the structured rescue. Frozen tests:
`tests/unit/test_city_selector.py`.

### City/material collision, «سقف», carried city (2026-11-20)

Frozen tests: `tests/unit/test_city_misread.py`.

- **A - a written city read as another entity** (`orchestration.city_misread`). The frozen engine
  read «تبریز» as the Appendix 7 material «چوب‌های طبیعی تبریزی، اکومه» and turned an R or U
  question into a λ question. When the question names one table quantity and an exact listed
  city, has no explicit table reference, and the engine (no value) planned another table on a
  non-place entity whose printed label word merely begins with that city and is not itself
  written, that reading is not shown: the row groups / structured rescue answer for the asked
  quantity instead, with only the written city looked up. Derived from the city list and the
  engine plan (no city named in code); «چوب تبریزی» written in the question keeps Appendix 7.
  Of the 77 cities only «تبریز» collides today.
- **B - «سقف» with R** is a roof family like «بام» (the same two printed 19-5-1 rows); not with
  any other quantity («سقف مصرف انرژی» is Appendix 3, unchanged).
- **C - a city written in the question is carried through a row choice**
  (`orchestration.carry_city`): when the rebuilt question names exactly one listed city and the
  engine asks for the climate, the certified `city_flow` continues with it (Isfahan still stops
  at 3B / 4B).

### Quantity guard (Phase 3, 2026-11-23)

`api/guard.py`, called by `orchestration.respond` on the main engine call. Once
`quantities.analyse` identifies exactly one table quantity, the primary engine result (its values,
else its first clarification, else its first refusal; secondary refusals and unused plans never
decide) must be that quantity: one of its tables, printing an output the table's schema declares
for it (Appendix 7 λ / density told apart by output, 19-5-2 U / SHGC by the printed row). Only the
quantity-transformation exceptions of `eval/robustness/exceptions.yaml` permit another primary
table: X1 (R for a written material -> λ offer), X2 (U for an opaque element -> 19-5-1 R), X4
(explicit table / section), X5 (schedule 19-2-1), X6 (another quantity written, including the
city's climate classification «رده اقلیمی …»). City tables are supporting context only (X3).
After a violation the engine's reading (echo, excerpts, sources) is suppressed and the asked
quantity's own path answers: row groups, the structured rescue with the exact certified city
lookup (longest whole listed name), or the quantity's typed refusal. The guard never produces a
value, a row or a climate; the violation is recorded as `safety.quantity_guard`. Example: «حد مجاز
مصرف انرژی در بندر بوشهر چقدره؟» was answered with the city's climate class 1B; it now asks for the
building use, with «بندر بوشهر» -> 1B as context. Frozen tests: `tests/unit/test_quantity_guard.py`;
audit: `python -m mabhas19.cli.robustness_audit sweep|consistency`.

### Multi-word city in the structured rescue (2026-12-14)

«حداقل مقاومت حرارتی بندر بوشهر» was the engine's own same-quantity refusal for the unknown word
«بندر»: the router reports only the unknown words that are not Mabhas 19 vocabulary, so the
rescue's check (the reported words are all the words left besides the quantity) failed. It now
also qualifies when the words left are exactly one whole certified city (longest whole-name match
from the catalogue, `_printed_cities`) and every reported word is a word of it; the existing rescue
then runs unchanged (certified city lookup, class as context, the printed 19-5-1 rows). Nothing
else may be left («بندر بوشهر نما» keeps the engine's answer; «دیوار در بندر بوشهر» is not
rescued - since 2026-12-15 the wall family asks for the row, below); bare «بندر»
and unlisted cities are unchanged; no city is written in the code. U-Value (the approved
transparent/opaque refusal) and SHGC + «پنجره» (row group first, city carried after the row) are
unchanged. Frozen tests: `tests/unit/test_multiword_city_rescue.py`.

### Wall and floor families (2026-12-15)

«حداقل مقاومت حرارتی دیوار در تهران» was refused: the engine finds exactly the three printed
19-5-1 wall rows and composes the row question, but its check of each option re-asks the question
with the city still unread, every re-ask is refused, and the plain `ambiguous_entity` refusal is
shown (likewise any city, and the plural «دیوارها»). Two reviewed families now cover «دیوار» (the
rows beginning «دیوار خارجی») and «کف» (the rows beginning «کف»), for the minimum R only. They are
**strict** (`Family.quantity` / `Family.prefix`, checked by `orchestration._family`): the question
must ask exactly that quantity, and nothing may be left besides the family word, the words of the
rows' shared printed prefix («خارجی»), a printed climate code and one whole certified city.
«دیوار مشترک با ساختمان همسایه», «دیوار داخلی», «دیوار بیرونی», unlisted or two cities, two
elements, U-Value / SHGC / λ and «در» keep today's answers. Where the engine already asks
(«دیوار» alone, with a climate code) its own answer is kept. After the row is chosen the existing
path runs unchanged (row choice, certified city lookup, the 3B/4B conflict question). The roof and
window families are unchanged (not strict). Frozen tests: `tests/unit/test_wall_floor_families.py`.

### City written in the first question (2026-12-15)

«پنجره ثابت در تهران چه U-value ای باید داشته باشه؟» names the printed row and the city, yet the
engine asked for the climate: the written city was carried (C above) only after a row choice.
`carry_city` now runs for the first question too: when the engine's own answer is the climate
question (`missing_required_dimension`), the question names exactly one certified city and no
climate code, the certified `city_flow` continues (one printed class -> the value with the class
as context; Isfahan -> the 3B / 4B question, none chosen). A written code is never overridden (and
the question `city_flow` asks with the city's code is never carried again). For a first question
a city lookup ending in a refusal keeps the engine's climate question: «در ورودی در <شهر>» leaves
the city unresolved beside the code (the engine refuses «… در مشهد در اقلیم 3B» too), so the
class is still one choice away. Unlisted cities, two cities and every other question are
unchanged (replay 893 / 893 identical). Frozen tests: `tests/unit/test_city_first_question.py`.

### Known issues (hypotheses for the pilot, not fixed)

Routing issues found by the clarification pass and the pre-pilot patch (not fixed):

- Opaque elements under unprinted names other than «بام» («دیوار بیرونی») are not matched to
  the printed 19-5-1 rows; a conversational «دیوار خارجی من چه ضریب … داشته باشه» is still
  refused.
- A clarification can offer rows matched by a generic word only (a roof U question with «حد
  مجاز» was offered 19-5-2 SHGC rows before the patch; no longer for that question).
- A city written in the question itself («… در تبریز») is not applied by the engine for tables
  19-5-1/19-5-2 (Appendix 3 already derives the climate from it); the orchestration carries it
  only through a row choice (C above) and the structured rescue.
- An ambiguous label the engine matched through its own normalization («چهارلوله» →
  «4 لوله») stays a plain refusal: adding the printed label does not resolve it.

M1 issues:

- Table-name questions can misroute («جدول ۱۹-۳-۲ را نشان بده» reads «بده» as a city).
- Whole-table requests are refused (only single rows are served).
- A WMO station-code request is refused as an unattested quantity.
- Prose ranking is occasionally noisy (a loosely related definition in the top three).
- Source-issue titles are English (`SI-0009: …`).
- Some echo labels outside the clarified label kinds are the engine's normalized forms.
- Some Appendix 7 names repeat their subgroup («گچ گچ و خاک»).
- Table 19-2-1 shows ✓/✗ without a legend.
- An Appendix-2-only city also shows a «جدول ۱۹-۳-۲: no row» note.

## Modules

| Module | Role |
|---|---|
| `generation/contract.py` | The typed answer contract |
| `generation/labels.py` | Persian field names, unit readings and templates (no regulatory numbers) |
| `generation/composer.py` | Retrieval result → answer, read-only over the engine |
| `generation/provenance.py` | Numeric, row, citation, refusal, excerpt and interpretation checks |
| `api/engine.py` | Frozen engine loading and the Final-8 pin check |
| `api/orchestration.py` | City → climate, row groups and side-by-side values over certified engine calls |
| `api/wording.py` | Reviewed wording rules, concept rows and row families (no model) |
| `api/quantities.py` | Table quantities as named, and the value-request analysis for the rescue |
| `api/chatlog.py` | Request, feedback and review logs (append-only) |
| `api/pilot_metrics.py` | M2 metrics from the logs |
| `api/server.py` | Standard-library HTTP server |
| `api/static/index.html` | Chat page (vanilla JS; all content written as text, never as HTML) |
| `cli/answer_snapshots.py` | Answer snapshots over the development sets for manual review |
| `cli/pilot_report.py` | M2 review entry, pending list and report |
