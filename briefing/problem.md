# Problem Definition

The task is binary formal-validity classification for natural-language
syllogisms. Each example contains two categorical premises and one conclusion.
The desired prediction is whether the conclusion follows logically from the
premises, independent of whether the nouns and relations sound plausible.

The benchmark deliberately crosses two factors:

- Formal validity: valid or invalid.
- Semantic plausibility: plausible or implausible content.

A successful system should preserve high validity-classification accuracy while
showing low dependence on plausibility. This makes a method that merely follows
world knowledge insufficient: it may do well on plausible valid and implausible
invalid arguments while failing on the conflict cases.

