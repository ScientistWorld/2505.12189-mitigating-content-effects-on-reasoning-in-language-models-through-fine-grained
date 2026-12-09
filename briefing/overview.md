# Overview

This paper studies whether inference-time activation steering can make language
models judge syllogisms by formal validity rather than by how plausible the
content sounds (the "content effect"). The gym fixes three settings, Qwen 2.5
1.5B Instruct zero-shot and four-shot and Qwen 2.5 3B Instruct zero-shot. In
each, a submission gives every argument a score for "valid". The evaluator
turns the scores into decisions at a fixed, balanced operating point and
measures two things. The first is how accurate the decisions are. The second is
how much they still depend on plausibility. A submission that loses accuracy
beyond a fixed tolerance gets the worst score, so content bias cannot be traded
away by giving up on the task. The reference is the paper's kNN-conditional
steering. It is scored on a 2400-row hidden test whose labels live only in
`eval/test/`.
