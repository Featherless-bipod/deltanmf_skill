This repository is an agent skill. To run DeltaNMF, follow the instructions in `SKILL.md`.

## When you change the skill itself

Keep these in step. A new script output or post-hoc analysis is not done until all of them are updated:
- `scripts/report.py`: `INPUT_CATALOG` (the Data Inputs table on the report's Summary tab, which tells users what they supplied and what else they can add), plus the loader in `main()` and a panel if the output should be shown.
- `README.md`: the report's input table and "What the agent does".
- `SKILL.md` (output layout, workflow step) and `reference/posthoc.md` (command, method choice, outputs).

After changing `scripts/report.py`, regenerate a report on a real output folder and open it: the page must load and the Data Inputs table must list the new input.
