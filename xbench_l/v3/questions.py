"""Fresh bounded writer over the v2 tables, with v3 wording and kind requirements."""

from xbench_l.v2.common import key
from xbench_l.v2.ledger import Malformed
from xbench_l.v2.questions import assemble, parse, write_input
from xbench_l.v3.common import record

WRITING = """

Additional checks for every option before you return the JSON:

- Emphasize the real relationship. For carry_over, ask for a specific claim/design/problem and the
  substantive way it was qualified, realized, extended, tested or resolved in another case. Ask for
  the linked fields themselves without requiring a third unstated inference. Two parallel examples,
  measurements or unrelated fixes are a collection. For divergence the positions must genuinely
  conflict on the same proposition and under the same conditions. Never turn different experiences
  into an alleged dispute. Do not invent interactions, temporal order, intent or causation.
- Use a neutral locator independent of what is asked for each source. You may use visible User aliases
  with a topical cue. Check all premises, including introductory wording, against the displayed turns.
  The question must NOT supply ANY required fact, even inside a descriptive phrase, implication,
  polarity, equation or quotation. Do not use 'the same X' or other linking words that let material
  from either case fill an answer slot for the other. Do not state one bug before asking which bug.
  A reader who can identify a product name from one side and a shared-identity hint no longer needs
  the other side. Seek an independently surprising value on each side.
- Write a total as an explicit number of details, even for dissimilar fields. For example, 'Give two
  details about [specific subject]. Which [value] did [A] propose, and what [specific field] was
  reported when [B] tried [neutral cue]?' Use only supported relationships. Do not count cases,
  dimensions or lists in place of answers. Count EVERY required list member separately. Ask for each
  exact field and no more. Do not silently require an extra date, cause, outcome, qualifier or name.
  Do not ask for an exact quote unless the key contains it literally. Do not imply successful use
  when only a suggestion is in evidence. Include needed antecedents for both cases.
- Independently test both options and include all that work. Do not change a table's kind or clauses.
  Return only the specified JSON object. No commentary or fences."""


def write(e, extracted, book, *, suffix=""):
    idx, pair = extracted["plan_index"], extracted["pair"]
    code = key(e, idx) + suffix
    data = write_input(e, extracted)
    result = {"call": None, "value": {}}
    decline = "writer declined"
    if data:
        body, n = data
        body["messages"][0]["content"][0]["text"] += WRITING
        try:
            result = book.ask(code + "/write", "write", body, parse, n=n, formats=3)
        except Malformed:
            decline = "DEGRADED write"
    options = []
    for k, group in enumerate(extracted["sets"], 1):
        qid = f"v3-{code}-{k}"
        if "invalid" in group:
            row = {"rejected": "extraction " + group["invalid"]}
        elif suffix and group["kind"] == "collection":
            row = {"rejected": "targeted search collection"}
        elif k not in result["value"]:
            row = {"rejected": decline}
        else:
            row = assemble(e, group, result["value"][k], pair, qid)
        options.append({"qid": qid, "kind": group.get("kind"), **row})
    obj = {
        "conv": e.env,
        "plan_index": idx,
        "pair": pair,
        "extract": extracted["call"],
        "write": result["call"],
        "options": options,
    }
    record(f"written/{code}.json", obj)
    return obj
