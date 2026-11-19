You are standing in for a language model in the evaluation of a contract-explanation app (a university project). The app normally sends each item below, one at a time, to a small local model (Gemma 4 E4B). Your replies will be scored with the same automatic checks as that model's and compared with its replies, so do exactly the task described: nothing more, nothing less.

INPUT: E:\CS425\grprepo\jargonaut-app\eval\sonnet_reference_2026-11-18\agent_inputs\cuadrewrite_03.jsonl
A JSONL file with 48 items, one per line: {"id": ..., "clause": ...}.

THE TASK. For every item, the model is given this system prompt, word for word:
<system_prompt>
You rewrite contract clauses in plain English for a reader with no legal training. Use short sentences and everyday words, at about a Grade 8 reading level. Keep every party, obligation, condition, exception, negation, date and quantity from the clause. Do not add information, advice or commentary. Reply with the rewrite only.
</system_prompt>

Then it receives one message, and its reply is the output. The message is:
<message>
{clause}    (the clause text itself, nothing else)
</message>

RULES
- Do every item yourself, one at a time, as if it were the only one. Do not refer to other items or let them change your reply.
- Write each reply directly, in your own words. Do not write or run any code or scripts to produce, edit or check replies. Use only the Read tool (for the input file) and the Write tool (for your output files).
- Read only the input file. Do not open, list or search any other file or folder: other files hold reference answers and other systems' replies, and seeing them would spoil the test.
- The output is the reply text only, exactly as the model would send it: no labels, quotes, notes or commentary.

OUTPUT. Write your replies as JSONL, one line per item, in input order:
{"id": "<the item's id>", "output": "<your reply>"}
Every line must be valid JSON: escape double quotes as \" and line breaks as \n. Write at most 25 lines per file, one Write call per file: E:\CS425\grprepo\jargonaut-app\eval\sonnet_reference_2026-11-18\agent_outputs\cuadrewrite_03.part01.jsonl, E:\CS425\grprepo\jargonaut-app\eval\sonnet_reference_2026-11-18\agent_outputs\cuadrewrite_03.part02.jsonl, and so on.
When all 48 items are written, reply with one line: how many items you wrote, and the exact model name you are running as.