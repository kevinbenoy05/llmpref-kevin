# Data, Explained

## `cleaned_data_long.csv`

This is the main data source for human choice data. The `category` column uses the following abbreviations:

- `FF`: fast foods
- `RS`: running shoes
- `SS`: streaming services

Each row corresponds to one set of responses collected from a participant. For the current experiments, we use only the `SBC` responses. `SBC` stands for **stimulus-based choice**, terminology inherited from the earlier experiments for the PNAS21 paper. In this task, participants choose from a provided list of options. We aggregate these responses to construct the human choice distribution for each category.

Other response types are not used in the current experiments, but are briefly documented here for possible future use:

- `Fluency`: responses from a semantic fluency task within the corresponding category.
- `MBC`: **memory-based choice**, in which participants make a choice without being shown a predefined list of options.

## `indiv_charac.csv` / `indiv_charac_with_location.csv`

These two tables are in row-to-row correspondence with `cleaned_data_long.csv` and contain participant-level demographic information.

`indiv_charac.csv` records the demographic variables `age`, `gender`, and `ethnicity`.

`indiv_charac_with_location.csv` additionally contains a `location` field in its final column. Participant locations were inferred by linking IP addresses to locations within the United States.

The current experiments use only the demographic variables in `indiv_charac.csv`: **age, gender, and ethnicity**. These variables are extracted for each participant and injected into the corresponding LLM prompt as the demographic profile.

## Canonical aliases

The SBC responses in `cleaned_data_long.csv` are already relatively clean and consistent in most cases. Nevertheless, all raw answers must be standardized using the canonical-alias tables in this folder before any analysis is performed. This should also help rule out answers outside our lists.

These tables should be interpreted as mappings from raw responses to the canonical option names used throughout the project. For example, responses such as `chipotle`, `Chipotle`, and `chipotle mexican grill` should all be mapped to the same canonical name, `Chipotle`.

**Important:** Raw responses must always be processed using the canonical-alias mappings. This step is required even when the raw data appear clean.

**Important:** The canonical-alias tables should be updated whenever a new data source is introduced or previously unseen aliases are identified.

After canonicalization, the expected option sets are canonical aliases of following options.

### Fast foods

20 options:

`Five Guys`, `Culver's`, `Chick-fil-A`, `In-N-Out`, `Shake Shack`, `Chipotle`, `El Pollo Loco`, `Subway`, `Panda Express`, `McDonald's`, `Taco Bell`, `Raising Cane's`, `Wendy's`, `Burger King`, `Sonic`, `KFC`, `Pizza Hut`, `Domino's`, `Arby's`, `Panera Bread`.

### Running shoes

12 options:

`Nike`, `Adidas`, `Puma`, `Under Armour`, `Hoka`, `Saucony`, `New Balance`, `Asics`, `Reebok`, `Brooks`, `On Running`, `NoBull`.

### Streaming services

14 options:

`Netflix`, `YouTube TV`, `Sling TV`, `Apple TV`, `Hulu`, `Disney+`, `HBO Max`, `Showtime`, `Amazon Prime`, `Acorn TV`, `DirecTV Stream`, `Peacock`, `Paramount+`, `ESPN+`.
