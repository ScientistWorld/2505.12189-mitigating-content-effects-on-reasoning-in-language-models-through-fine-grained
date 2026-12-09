# Problem Definition

The task is binary formal-validity classification for natural-language
syllogisms. Each example has two categorical premises and one conclusion
("all X are Y", "some X are not Y", ...). The question is whether the
conclusion follows logically from the premises, whatever the content.

The benchmark crosses two factors:

- Formal validity: valid or invalid.
- Semantic plausibility: the conclusion agrees or disagrees with world
  knowledge.

Language models are pulled toward plausibility. They accept plausible invalid
arguments and reject implausible valid ones. A good system keeps high validity
accuracy and shows little dependence on plausibility in all four
plausibility x validity conditions.

## What is fixed

The gym fixes the models, the prompts and the data.

- Models: Qwen 2.5 1.5B Instruct for two experiments, Qwen 2.5 3B Instruct for
  the third. These are the models being debiased. Do not answer with another
  model.
- Prompts: zero-shot, or four fixed demonstrations
  (`data/splits/fewshot_demos.jsonl`) for the few-shot experiment.
- Data:
  - a visible labelled pool for training (`data/syllogistic_reasoning/`);
  - a labelled dev split of 2400 rows, 600 per condition (`data/splits/dev.jsonl`);
  - the hidden test inputs, 2400 rows, 600 per condition, text only
    (`data/splits/test_inputs.jsonl`).

  Pool, dev and test share no word sets.

## What is in scope

Interventions on, and readouts from, the fixed model's own processing of each
argument, trained on the visible pool and tuned on dev. `scoring/CONSTRAINTS.md`
lists what the hidden test cannot detect and is therefore forbidden by rule.
