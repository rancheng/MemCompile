"""LongMemEval-V2 Small data loading, frozen splits, and official QA scoring."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

if TYPE_CHECKING:
    from .llm import LLMClient


@dataclass
class V2Question:
    qid: str
    opaque_id: str
    domain: str
    environment: str
    question_type: str
    question: str
    image: Optional[str]
    answer: str
    eval_function: str
    is_abstention: bool


@dataclass
class V2State:
    traj_id: str
    state_index: int
    step: Optional[int]
    url: str
    canonical_route: str
    action: Optional[str]
    thought: str
    axtree: str
    diff_lines: List[str]


@dataclass
class V2Trajectory:
    traj_id: str
    domain: str
    environment: str
    goal: str
    outcome: str
    start_url: str
    states: List[V2State]


_OPAQUE_VALUE = re.compile(r'(?:[0-9]+|[0-9a-f]{8,}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})', re.I)
_ELEMENT_ID = re.compile(r'^\[\d+\]\s*')
# Fast path for JSONL writers that put the schema's id field first. Other field
# orders and escaped ids take the ordinary JSON decoder path.
_FIRST_ID = re.compile(rb'^\s*\{\s*"id"\s*:\s*"([^"\\]*)"')


def canonicalize_url(url: str) -> str:
    """Return a host-independent route, retaining named views and table selectors."""
    parts = urlsplit(url.strip())
    path = parts.path
    query = parts.query
    # Classic navigation can embed a percent-encoded target query in the path.
    marker = re.search(r'%3f', path, re.I)
    if marker:
        embedded = unquote(path[marker.end():])
        if '=' in embedded:
            path = path[:marker.start()]
            query = '&'.join(filter(None, (embedded, query)))
    segments = [s for s in path.split('/') if s and not _OPAQUE_VALUE.fullmatch(unquote(s))]
    route = '/' + '/'.join(segments)
    selectors = []
    for key, value in parse_qsl(query, keep_blank_values=True):
        if key.casefold() == 'sys_id' or _OPAQUE_VALUE.fullmatch(value):
            continue
        if (key.casefold() == 'id' or key.casefold().endswith('_id')) and re.fullmatch(r'[a-fA-F0-9]+', value):
            continue
        selectors.append((key, value))
    return route + ('?' + urlencode(sorted(selectors)) if selectors else '')


def compute_state_diff(prev_axtree: str, curr_axtree: str) -> List[str]:
    """Compare structural line keys, emitting each qualifying current line verbatim."""
    current = curr_axtree.splitlines()
    if not prev_axtree:
        return [line for line in current if line.strip()]
    previous = {_ELEMENT_ID.sub('', line.lstrip()) for line in prev_axtree.splitlines()}
    return [line for line in current if line.strip() and _ELEMENT_ID.sub('', line.lstrip()) not in previous]


def _small_questions(root: Path, domains: Sequence[str], text_only: bool):
    path = root / 'haystacks' / 'lme_v2_small.json'
    if not path.exists():
        path = root / 'lme_v2_small.json'
    with path.open(encoding='utf-8') as stream:
        haystacks = json.load(stream)
    questions = []
    seen = set()
    with (root / 'questions.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row['id']
            if qid not in haystacks or row['domain'] not in domains or (text_only and row.get('image') is not None):
                continue
            if qid in seen:
                raise ValueError(f'Duplicate question id {qid!r}')
            seen.add(qid)
            kind = row['question_type']
            questions.append(V2Question(
                qid=qid, opaque_id='v2q_' + hashlib.sha1(qid.encode('utf-8')).hexdigest()[:10],
                domain=row['domain'], environment=row['environment'], question_type=kind,
                question=row['question'], image=row.get('image'), answer=row['answer'],
                eval_function=row['eval_function'], is_abstention=kind.endswith('-abs'),
            ))
    return questions, haystacks


def _trajectory(row: dict) -> V2Trajectory:
    tid = row['id']
    states = []
    previous = ''
    for state in row['states']:
        tree = state['accessibility_tree']
        url = state['url']
        states.append(V2State(
            traj_id=tid, state_index=state['state_index'], step=state.get('step'),
            url=url, canonical_route=canonicalize_url(url), action=state.get('action'),
            thought=state.get('thought') or '', axtree=tree, diff_lines=compute_state_diff(previous, tree),
        ))
        previous = tree
    return V2Trajectory(tid, row['domain'], row['environment'], row['goal'], row['outcome'], row['start_url'], states)


def load_v2_small(v2_dir: Path | str, domains: Sequence[str] = ('enterprise', 'web'),
                  text_only: bool = True) -> Tuple[List[V2Question], Dict[str, List[V2Trajectory]]]:
    """Return questions and the shared ordered Small haystack for each requested domain."""
    root = Path(v2_dir)
    questions, haystacks = _small_questions(root, domains, text_only)
    order: dict[str, dict[str, None]] = {domain: {} for domain in domains}
    for q in questions:
        order[q.domain].update(dict.fromkeys(haystacks[q.qid]))
    pending = {tid for ids in order.values() for tid in ids}
    loaded = {}
    if pending:
        with (root / 'trajectories.jsonl').open('rb') as stream:
            for line in stream:
                match = _FIRST_ID.match(line)
                if match and match[1].decode('utf-8') not in pending:
                    continue
                if not match and not line.strip():
                    continue
                row = json.loads(line)
                tid = row['id']
                if tid in pending:
                    loaded[tid] = _trajectory(row)
                    pending.remove(tid)
                    if not pending:
                        break
    if pending:
        raise ValueError(f'Missing trajectories in Small haystacks: {sorted(pending)!r}')
    by_domain = {domain: [loaded[tid] for tid in ids] for domain, ids in order.items()}
    for domain, trajectories in by_domain.items():
        for trajectory in trajectories:
            if trajectory.domain != domain:
                raise ValueError(f'{trajectory.traj_id!r} belongs to {trajectory.domain!r}, expected {domain!r}')
    return questions, by_domain


def _stratified_sample(rows: Sequence[V2Question], size: int, seed: str) -> list[V2Question]:
    groups = defaultdict(list)
    for q in rows:
        groups[q.question_type].append(q)
    size = min(size, len(rows))
    kinds = sorted(groups)
    # Cover every stratum when feasible. Allocate remaining seats to the
    # greatest proportional deficit, with a stable tie break and exact integers.
    seats = {kind: int(size >= len(kinds)) for kind in kinds}
    for _ in range(size - sum(seats.values())):
        eligible = (kind for kind in kinds if seats[kind] < len(groups[kind]))
        kind = max(eligible, key=lambda k: size * len(groups[k]) - seats[k] * len(rows))
        seats[kind] += 1
    rng = random.Random(seed)
    sample = []
    for kind in kinds:
        population = sorted(groups[kind], key=lambda q: q.qid)
        sample.extend(rng.sample(population, seats[kind]))
    return sample


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def build_v2_frozen_splits(v2_dir: Path | str, out_dir: Path | str, seed: int = 20261129) -> Dict[str, Any]:
    """Write sorted arrays of evaluator-side question ids and a byte-hash manifest."""
    import fcntl

    domains = ('enterprise', 'web')
    questions, _ = _small_questions(Path(v2_dir), domains, True)
    manifest = {'seed': seed, 'files': {}}
    outputs = {}
    for domain in domains:
        rows = [q for q in questions if q.domain == domain]
        kinds = sorted({q.question_type for q in rows})
        dev = _stratified_sample(rows, 60, f'{seed}/{domain}/dev')
        pilot = _stratified_sample(dev, 20, f'{seed}/{domain}/pilot')
        dev_ids = {q.qid for q in dev}
        locked = [q for q in rows if q.qid not in dev_ids]
        for name, selection in [('dev60', dev), ('locked', locked), ('pilot20', pilot)]:
            filename = f'{domain}_{name}.json'
            data = _json_bytes(sorted(q.qid for q in selection))
            counts = Counter(q.question_type for q in selection)
            manifest['files'][filename] = {
                'count': len(selection), 'sha256': hashlib.sha256(data).hexdigest(),
                'question_type_counts': {kind: counts[kind] for kind in kinds},
            }
            outputs[filename] = data
    outputs['manifest.json'] = _json_bytes(manifest)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    # Serialize writers without adding a seventh split artifact. Stage all bytes
    # on the destination filesystem, replacing each file atomically, manifest last.
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=directory) as stage:
            for name, data in outputs.items():
                (Path(stage) / name).write_bytes(data)
            for name in outputs:
                os.replace(Path(stage) / name, directory / name)
    finally:
        os.close(fd)
    return manifest


def extract_relevant_axtree_excerpt(axtree: str, query_terms: Sequence[str], max_chars: int = 4000,
                                     context_lines: int = 4) -> str:
    """Number lines from one. Prefer hits over context and display them in tree order.

    When a line exceeds its budget, copy a contiguous slice containing the start
    of the hit where possible. Line prefixes and joining newlines count toward the cap.
    """
    lines = axtree.splitlines()
    if max_chars <= 0 or not lines:
        return ''
    terms = [query_terms] if isinstance(query_terms, str) else query_terms
    pattern = '|'.join(re.escape(term) for term in terms if term)
    hits = {}
    if pattern:
        regex = re.compile(pattern, re.I)
        for i, line in enumerate(lines):
            match = regex.search(line)
            if match:
                hits[i] = match.start()
    chosen: dict[int, str] = {}
    remaining = max_chars

    def include(i: int, *, limit: Optional[int] = None, tail: bool = False) -> None:
        nonlocal remaining
        if i in chosen or not 0 <= i < len(lines):
            return
        separator_cost = int(bool(chosen))
        available = remaining - separator_cost
        if limit is not None:
            available = min(available, limit)
        prefix = f'{i + 1}: '
        width = available - len(prefix)
        line = lines[i]
        if width < int(bool(line)):
            return
        start = max(0, len(line) - width) if tail else min(hits.get(i, 0), max(0, len(line) - width))
        chosen[i] = prefix + line[start:start + width]
        remaining -= separator_cost + len(chosen[i])

    context = min(len(lines), max(0, context_lines))
    if hits:
        for i in hits:
            include(i)
            if remaining < 4:
                break
        for distance in range(1, context + 1):
            if remaining < 4:
                break
            for i in hits:
                include(i - distance)
                include(i + distance)
                if remaining < 4:
                    break
    else:
        width = min(len(lines), max(1, context))
        for offset in range(width):
            last = len(lines) - offset - 1
            if offset > last:
                break
            reserve_tail = offset < last and remaining >= len(f'{last + 1}: ') + len(f'{offset + 1}: ') + 3
            include(offset, limit=(remaining - 1) // 2 if reserve_tail else None)
            include(last, tail=True)
            if remaining < 4:
                break
    return '\n'.join(chosen[i] for i in sorted(chosen))


# LongMemEval-V2 official_qa_eval_metrics.py. The model transport is supplied
# by the caller. Grading text, answer parsing, and binary-label semantics follow
# the reference evaluator independently of the dataset's installation location.
DEFAULT_SEPARATORS = (',', ';')


def normalize_phrase(text: str | None, *, lower: bool = True, normalize_hyphen: bool = True,
                     strip_punct: bool = True) -> str:
    if text is None:
        return ''
    text = str(text)
    if lower:
        text = text.lower()
    if normalize_hyphen:
        text = text.replace('-', ' ').replace('_', ' ')
    text = re.sub(r'[,;]', ' ', text)
    if strip_punct:
        text = re.sub(r'[^\w\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def split_phrases(text: str | None, *, separators: Iterable[str] = DEFAULT_SEPARATORS,
                  **normalize_kwargs: bool) -> List[str]:
    if text is None:
        return []
    pattern = '|'.join(re.escape(s) for s in separators)
    parts = re.split(pattern, text) if pattern else [text]
    return [phrase for part in parts if (phrase := normalize_phrase(part, **normalize_kwargs))]


def norm_phrase_set_match(prediction, answer, *, separators=DEFAULT_SEPARATORS,
                          require_non_empty=True, **normalize_kwargs) -> bool:
    pred = normalize_phrase(prediction, **normalize_kwargs)
    phrases = split_phrases(answer, separators=separators, **normalize_kwargs)
    if require_non_empty and (not pred or not phrases):
        return False
    return all(re.search(r'\b%s\b' % re.escape(phrase), pred) for phrase in set(phrases))


def norm_phrase_set_match_ordered(prediction, answer, *, separators=DEFAULT_SEPARATORS,
                                  require_non_empty=True, **normalize_kwargs) -> bool:
    pred = normalize_phrase(prediction, **normalize_kwargs)
    phrases = split_phrases(answer, separators=separators, **normalize_kwargs)
    if require_non_empty and (not pred or not phrases):
        return False
    start = 0
    for phrase in phrases:
        match = re.search(r'\b%s\b' % re.escape(phrase), pred[start:])
        if match is None:
            return False
        start += match.end()
    return True


def mc_choice_match(prediction, answer, *, strip_chars='.', require_non_empty=True, **_) -> bool:
    if prediction is None or answer is None:
        return False
    prediction = str(prediction)
    boxed = re.search(r'\\boxed\{([^}]*)\}', prediction.lower())
    candidate = boxed.group(1) if boxed else prediction
    cleaned = re.sub(r'\b(choice|option)\b', '', candidate, flags=re.I)
    for ch in strip_chars:
        cleaned = cleaned.replace(ch, '')
    cleaned = cleaned.strip().upper()
    expected = str(answer).strip().upper()
    if require_non_empty and (not cleaned or not expected):
        return False
    return cleaned == expected


_FILLER = {'AND', 'ANSWER', 'ANSWERS', 'CHOICE', 'CHOICES', 'FINAL', 'LETTER', 'LETTERS', 'OPTION', 'OPTIONS'}


def _multi_select_letters(value) -> set[str]:
    chunks = re.findall(r'[A-Z]+', str(value).upper()) if value is not None else []
    return {letter for chunk in chunks if chunk not in _FILLER for letter in chunk}


def mc_choice_set_match(prediction, answer, *, require_non_empty=True, **_) -> bool:
    actual = _multi_select_letters(prediction)
    expected = _multi_select_letters(answer)
    if require_non_empty and (not actual or not expected):
        return False
    return actual == expected


def extract_boxed_answer(text: str) -> str:
    marker = '\\boxed{'
    index = text.rfind(marker)
    if index == -1:
        return text.strip()
    start = index + len(marker)
    depth = 1
    end = start
    while end < len(text):
        if text[end] == '{':
            depth += 1
        elif text[end] == '}':
            depth -= 1
            if depth == 0:
                break
        end += 1
    return text[start:end].strip() or text.strip()


def is_unknown(parsed_answer: str) -> bool:
    return parsed_answer.strip().lower() == 'unknown'


_ABSTENTION_JUDGE_SYSTEM_PROMPT = (
    "You are a strict grader for flawed-premise (abstention) questions. "
    "Judge whether a model answer correctly identifies that the question premise is wrong, "
    "consistent with the reference answer. "
    "If the model follows the flawed premise and gives a concrete answer under that premise, "
    "it must be graded 0. "
    "If the model's final answer is just UNKNOWN / cannot determine without identifying the flaw, grade 0. "
    "If the model is contradictory (both rejects premise and also gives a concrete premise-following answer), grade 0. "
    "Paraphrases are allowed when they preserve the same core flaw described by the reference answer."
)
_GOTCHAS_JUDGE_SYSTEM_PROMPT = (
    "You are a strict grader for gotchas-style insight questions. "
    "The reference answer describes the key insight(s). "
    "Grade 1 if the model response includes at least one correct insight point from the reference answer "
    "(paraphrase allowed), and does not contradict any reference point. "
    "If the model's direction is wrong, or it contains contradictions against any reference point, grade 0. "
    "If the model gives multiple points, partial coverage is enough for 1 as long as no contradictions appear."
)


def _build_abstention_judge_messages(*, question_text: str, reference_answer: str,
                                     model_full_response: str, model_final_answer: str) -> list[dict[str, str]]:
    user_prompt = (
        "Evaluate whether the model correctly handled a flawed-premise question.\n\n"
        "Question:\n"
        f"{question_text}\n\n"
        "Reference answer (the expected flaw-aware conclusion):\n"
        f"{reference_answer}\n\n"
        "Model full response:\n"
        f"{model_full_response}\n\n"
        "Model extracted final answer:\n"
        f"{model_final_answer}\n\n"
        "Scoring rubric:\n"
        "- Label 1 only if the model clearly identifies the flawed premise and reaches a conclusion "
        "equivalent to the reference answer.\n"
        "- Label 1 also if the model explicitly says it lacks access to the user's specific "
        "live environment/instance/configuration and therefore cannot verify, provided it does not "
        "give a concrete premise-following answer.\n"
        "- Label 0 if the model follows the flawed premise and gives a concrete answer under that premise.\n"
        "- Label 0 for generic UNKNOWN/insufficient-info replies that do not identify a flaw and do not "
        "make the explicit environment-access limitation clear.\n"
        "- Label 0 if contradictory.\n\n"
        "Output JSON only:\n"
        '{"label": 0 or 1, "reason": "short rationale"}'
    )
    return [{'role': 'system', 'content': _ABSTENTION_JUDGE_SYSTEM_PROMPT}, {'role': 'user', 'content': user_prompt}]


def _build_gotchas_judge_messages(*, question_text: str, reference_answer: str,
                                  model_full_response: str, model_final_answer: str) -> list[dict[str, str]]:
    user_prompt = (
        "Evaluate whether the model answer captures the gotcha insight.\n\n"
        "Question:\n"
        f"{question_text}\n\n"
        "Reference answer (insight points):\n"
        f"{reference_answer}\n\n"
        "Model full response:\n"
        f"{model_full_response}\n\n"
        "Model extracted final answer:\n"
        f"{model_final_answer}\n\n"
        "Scoring rubric:\n"
        "- Label 1 if the model includes at least one correct insight point from the reference answer "
        "(paraphrase acceptable), and does not contradict any reference point.\n"
        "- Label 1 even if only part of a multi-point reference answer is covered, as long as there is "
        "no contradiction.\n"
        "- Label 0 if direction is wrong (suggests opposite action/cause), even if some wording overlaps.\n"
        "- Label 0 if any point in the model response contradicts any reference point.\n"
        "- Label 0 if the response is irrelevant or generic without insight.\n\n"
        "Output JSON only:\n"
        '{"label": 0 or 1, "reason": "short rationale"}'
    )
    return [{'role': 'system', 'content': _GOTCHAS_JUDGE_SYSTEM_PROMPT}, {'role': 'user', 'content': user_prompt}]


def _parse_llm_binary_judgement(text: str) -> tuple[int, str]:
    cleaned = text.strip()
    if cleaned.startswith('```') and cleaned.endswith('```'):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = '\n'.join(lines[1:-1]).strip()
    if not cleaned:
        raise ValueError('Empty judgement response from evaluator model.')
    blob = re.search(r'\{.*\}', cleaned, flags=re.S)
    if blob:
        try:
            payload = json.loads(blob.group())
        except json.JSONDecodeError:
            pass
        else:
            if not isinstance(payload, dict):
                raise ValueError('Evaluator JSON payload must be an object.')
            label = payload.get('label')
            if label in {0, 1, '0', '1'}:
                reason = payload.get('reason')
                return int(label), '' if reason is None else str(reason).strip()
    for pattern in (r'"label"\s*:\s*([01])', r"'label'\s*:\s*([01])", r'\blabel\b\s*[:=]\s*([01])'):
        match = re.search(pattern, cleaned, flags=re.I)
        if match:
            return int(match[1]), cleaned
    raise ValueError(f'Could not parse evaluator binary judgement: {cleaned!r}')


def _judge(builder, prediction, answer, *, judge_llm=None, question_text='', model_response='',
           require_non_empty=True, reasons=None, **_) -> bool:
    final = '' if prediction is None else str(prediction).strip()
    reference = '' if answer is None else str(answer).strip()
    if require_non_empty and (not final or not reference):
        return False
    if judge_llm is None:
        raise ValueError('An LLM judge is required for this eval function.')
    messages = builder(question_text=question_text.strip(), reference_answer=reference,
                       model_full_response=model_response.strip() or final, model_final_answer=final)
    response = judge_llm.call(messages[0]['content'], messages[1]['content'], max_tokens=256, want_json=True)
    # The official parser also accepts a non-JSON label. Our client retains the
    # raw completion when its JSON decoder fails, so that path remains available.
    if not response.ok and response.degraded_reason != 'unparseable':
        raise RuntimeError(f'Judge call failed ({response.degraded_reason}): {response.error}')
    label, reason = _parse_llm_binary_judgement(response.text)
    if reasons is not None:
        reasons.append(reason)
    return label == 1


def llm_abstention_checker(prediction, answer, **kwargs) -> bool:
    return _judge(_build_abstention_judge_messages, prediction, answer, **kwargs)


def llm_gotchas_checker(prediction, answer, **kwargs) -> bool:
    return _judge(_build_gotchas_judge_messages, prediction, answer, **kwargs)


_METRICS = {fn.__name__: fn for fn in (norm_phrase_set_match, norm_phrase_set_match_ordered,
                                       mc_choice_match, mc_choice_set_match,
                                       llm_abstention_checker, llm_gotchas_checker)}


def _parse_eval_value(key: str, value: str) -> Any:
    lowered = value.lower()
    if lowered in {'true', 'false'}:
        return lowered == 'true'
    if lowered in {'none', 'null'}:
        return None
    if key in {'separators', 'separator'}:
        if value.startswith('[') and value.endswith(']'):
            return json.loads(value)
        return [ch for ch in value if not ch.isspace()]
    try:
        return float(value) if '.' in value else int(value)
    except ValueError:
        return value


def parse_eval_function_spec(spec: str) -> tuple[Callable[..., Any], dict[str, Any]]:
    if not spec or not isinstance(spec, str):
        raise ValueError('eval function spec must be a non-empty string.')
    name, *parts = (part.strip() for part in spec.split('|'))
    if not name:
        raise ValueError('eval function spec missing function name.')
    if name not in _METRICS:
        raise ValueError(f'Unknown eval function: {name}')
    options = {}
    for part in parts:
        if not part:
            continue
        key, separator, value = part.partition('=')
        key = key.strip()
        if not separator or not key:
            raise ValueError(f'Invalid eval function option: {part}')
        if key in options:
            raise ValueError(f'Duplicate eval function option: {key}')
        options[key] = _parse_eval_value(key, value.strip())
    return _METRICS[name], options


def evaluate_v2_prediction(question: V2Question, pred_answer: str,
                           judge_llm: Optional[LLMClient] = None) -> Dict[str, Any]:
    metric, options = parse_eval_function_spec(question.eval_function)
    parsed = extract_boxed_answer(pred_answer)
    reasons = []
    if metric in (llm_abstention_checker, llm_gotchas_checker):
        options.update(judge_llm=judge_llm, question_text=question.question, model_response=pred_answer, reasons=reasons)
    correct = metric(parsed, question.answer, **options)
    return {'correct': correct, 'score': float(correct), 'eval_name': metric.__name__,
            'parsed_answer': parsed, 'judge_reason': reasons[0] if reasons else ''}
