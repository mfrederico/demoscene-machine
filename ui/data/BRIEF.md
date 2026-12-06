# Brief for writing natural tool requests

You are writing training data: descriptions of small record-keeping tools, and the things real
people would type to ask for them. Write the output file named in your instructions as JSON Lines
(one JSON object per line, no blank lines, no markdown fences, no commentary in the file).

Write exactly 60 lines, each a different kind of tool within your assigned area. Be specific and
varied ("Hive inspections", "Kiln firings", "Loaner tools"), not generic ("Items", "Records").

## One line

{"table": "Repairs", "one": "repair",
 "fields": [
   {"name": "Device", "type": "text"},
   {"name": "Owner", "type": "text"},
   {"name": "Fault", "type": "text", "long": true},
   {"name": "Cost", "type": "number", "figure": "sum"},
   {"name": "Received", "type": "date"},
   {"name": "Ready", "type": "yes/no"},
   {"name": "Stage", "type": "choice", "options": ["Waiting", "On the bench", "Done"]}],
 "asks": [
   {"text": "I fix phones and laptops. For every job I need to note the device, what it cost and whether it's ready to collect.", "fields": ["Device", "Cost", "Ready"]},
   {"text": "repair log pls - owner, what's wrong with it, date it came in, and a stage (waiting / on the bench / done)", "fields": ["Owner", "Fault", "Received", "Stage"]},
   {"text": "Can you make me a tracker for repairs? Each one has a device and an owner, and I want to tick it off when it's ready.", "fields": ["Device", "Owner", "Ready"]},
   {"text": "Need to track repair jobs: device, cost, stage (waiting, on the bench or done).", "fields": ["Device", "Cost", "Stage"]}],
 "vague": [
   "I run a small repair shop and keep losing track of what's on the bench.",
   "something to keep track of repairs",
   "Build me a repair job tracker."]}

## Rules

Fields
- "table": plural, 1-3 words, capitalised like a title. "one": what a single row is called, lower case.
- 5 to 8 fields. Names are 1-3 words, capitalised like a label, no punctuation.
- Types: "text", "number", "date", "yes/no", "choice". Each tool has at least one number, at least
  one yes/no, and at least one date or choice.
- "long": true only on text fields that hold a sentence or more (notes, description).
- "choice" fields have 2 to 4 "options", each 1-3 words.
- Every "number" field has "figure": "sum" if adding the column up is meaningful (cost, hours,
  quantity), "average" if only the average is (rating, temperature, score, age), "none" if neither
  is (year, room number, phone extension).

"asks": exactly 4 requests that name fields
- "fields" lists the field names the text asks for, IN THE ORDER the text mentions them. 2 to 5 of them.
- The text refers to each of those fields in ordinary words. It need not use the label ("what it
  cost" for Cost, "who it belongs to" for Owner) but it must be clear which field is meant, and it
  must not mention anything that is not in "fields".
- Never state a type in the text (no "a number", "a date field", "checkbox", "dropdown", "text").
  The type must be obvious from what the thing is.
- If a choice field is asked for, the text must list all its options, in the same order as "options".
- Do not mention layout, buttons, screens, colours, totals or charts. Only what to keep track of.
- Make the four different in voice: one chatty with some background, one terse or lower-case, one
  a polite question, one a plain instruction. Different field subsets where possible. Between them
  the four should cover most of the fields.

"vague": exactly 3 requests that name NO fields
- The person says what they do or what they want to track and nothing about which details.
- One with background, one very short, one a plain instruction.

General
- Plain ASCII punctuation. English. No real people, companies or products. No emoji.
- Nothing medical about real individuals; health-related tools are fine if generic (e.g. "Clinic rooms").
- Every line must be valid JSON on a single line.

When the file is written, read it back and check: 60 lines, each parses as JSON, each "asks"
entry's "fields" are real field names in the order the text mentions them, each asked choice field
has all its options in the text. Fix anything that fails. Your final message should be one line:
how many lines you wrote.
