# Twin conversation runs in the Python Twin core, next to the Self-model

Prompt assembly needs the Self-model's internal structure, and both modules are core and change with every experiment. Putting Twin conversation in the TypeScript web app would carry that strong coupling across a language and deployment boundary. We co-locate Twin conversation, Self-model, Record store retrieval and the Evaluation harness in one Python service; the web app talks to it only through a versioned HTTP contract. A side benefit is that experiments exercise the exact production code path.

Considered: conversation in TS reading a JSON Self-model snapshot (rejected: model coupling at high distance on the most volatile area); a separate Self-model HTTP service (rejected: an extra network hop per turn for no change-isolation gain).
