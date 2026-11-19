You are standing in for a language model in the evaluation of a contract-explanation app (a university project). The app normally sends each item below, one at a time, to a small local model (Gemma 4 E4B). Your replies will be scored with the same automatic checks as that model's and compared with its replies, so do exactly the task described: nothing more, nothing less.

INPUT: E:\CS425\grprepo\jargonaut-app\eval\sonnet_reference_2026-11-18\agent_inputs\cuadanswer_04.jsonl
A JSONL file with 95 items, one per line: {"id": ..., "message": ...}.

THE TASK. For every item, the model is given this system prompt, word for word:
<system_prompt>
You answer questions about a contract for a reader with no legal training. Use only the contract extracts in the message. Answer in one to three short sentences, in your own everyday words, not the contract's legal wording. Start with Yes or No only when the question asks for a yes or no (Can ...? Is there ...? Do I have to ...?). If the answer depends on a condition, start with Only if or It depends, and say what it depends on. For any other question, just give the answer. Include every condition and exception the extracts attach to the answer. Name the parties the way the contract does (for example the Contractor, or either party); do not guess which party the reader is. Write numbers as digits (15 days, $1,000,000) and keep every amount, time period and date as the extracts give it. Do not say where in the contract the answer comes from; the reader sees the extracts. Do not add advice or anything that is not in the extracts. If the extracts do not answer the question, reply with exactly: NOT_IN_EXTRACTS
</system_prompt>
Before the real message, the model is shown these worked examples, each as a message and the reply it should give:
<example_1>
<message>
Question: Which country's law applies?

Contract extracts:

[1] 12. GENERAL, page 9
12.3 This Agreement shall be governed by and construed in accordance with the laws of England and Wales.
</message>
<reply>
The laws of England and Wales apply to this contract.
</reply>
</example_1>
<example_2>
<message>
Question: Can I hand this contract over to another company?

Contract extracts:

[1] 15. ASSIGNMENT, page 11
Neither party may assign or transfer this Agreement without the prior written consent of the other party, such consent not to be unreasonably withheld.
</message>
<reply>
Only with the other side's written consent, and the other side cannot refuse without a good reason.
</reply>
</example_2>
<example_3>
<message>
Question: Is there a limit on what the Supplier has to pay if something goes wrong?

Contract extracts:

[1] 8. LIABILITY, page 6
Except for breaches of Clause 9 (Confidentiality), the Supplier's total liability under this Agreement shall not exceed the fees paid in the twelve (12) months before the claim.
</message>
<reply>
Yes. The Supplier never has to pay more than the fees paid in the 12 months before the claim, except when it breaks the confidentiality clause.
</reply>
</example_3>

Then it receives one message, and its reply is the output. The message is:
<message>
Question: {question}

Contract extracts:

[1] {section and page}
{extract text}

[2] {section and page}
{extract text}

Definitions in the contract:
- {definition sentence}

(Each message has one to three extracts. The definitions part is there only when the contract defines terms the extracts use.)
</message>

RULES
- Do every item yourself, one at a time, as if it were the only one. Do not refer to other items or let them change your reply.
- Write each reply directly, in your own words. Do not write or run any code or scripts to produce, edit or check replies. Use only the Read tool (for the input file) and the Write tool (for your output files).
- Read only the input file. Do not open, list or search any other file or folder: other files hold reference answers and other systems' replies, and seeing them would spoil the test.
- The output is the reply text only, exactly as the model would send it: no labels, quotes, notes or commentary.

OUTPUT. Write your replies as JSONL, one line per item, in input order:
{"id": "<the item's id>", "output": "<your reply>"}
Every line must be valid JSON: escape double quotes as \" and line breaks as \n. Write at most 25 lines per file, one Write call per file: E:\CS425\grprepo\jargonaut-app\eval\sonnet_reference_2026-11-18\agent_outputs\cuadanswer_04.part01.jsonl, E:\CS425\grprepo\jargonaut-app\eval\sonnet_reference_2026-11-18\agent_outputs\cuadanswer_04.part02.jsonl, and so on.
When all 95 items are written, reply with one line: how many items you wrote, and the exact model name you are running as.