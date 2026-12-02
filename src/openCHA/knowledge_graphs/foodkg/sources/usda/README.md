# USDA FoodData Central Source Files

Raw USDA FoodData Central exports are intentionally excluded from this
repository. The reported graph used `FoodData Central csv 2025-12-18.zip`.
Obtain the source data from:

- FoodData Central: https://fdc.nal.usda.gov/
- Downloads: https://fdc.nal.usda.gov/download-datasets/

## Expected local files

```text
sources/usda/food.csv
sources/usda/food_nutrient.csv
sources/usda/nutrient.csv
```

Required columns:

- `food.csv`: `fdc_id`, `description`, `data_type`
- `food_nutrient.csv`: `fdc_id`, `nutrient_id`, `amount`
- `nutrient.csv`: `id`, `name`, `unit_name`

Some releases may use `unitName`; the builder normalizes that column.

Do not commit the downloaded files. The source files used for the reported
graph had the following SHA-256 hashes:

```text
food.csv             a1ec0c8ebee04f91de8c9549486f555f3a8367e538a7a6da4dbb0f068f76a983
food_nutrient.csv    e4085bacf4e986304f01545e90a2b6ab5a30f204395a471db4d9854cd8cd74ed
nutrient.csv         226ba937d1a73e8c87bd7fdcdd577524699bef4025c9232ee474b7d3083498ff
```

Verify these hashes before attempting an exact graph reconstruction.

## Build

After placing the files here, run from the `foodkg` directory:

```bash
python scripts/build_foodkg_general.py --root . --no-umls
```

Use `--no-usda` only for the smaller development smoke test.

The complete USDA export requires substantial disk space, memory, and
processing time. It was part of the FoodSafetyKG available during the reported
evaluation and must not be described as optional in documentation of that
evaluation.

