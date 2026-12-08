"""Reversible, answer-blind renderers for the first-attention pooling pilot.

No model answers or old labels enter this module. Semantic validation compares
typed API request/response pairs, preserving the binding across repeated APIs.
"""
from __future__ import annotations
import copy
import hashlib
import json
import random
import re


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def parse_user(user):
    head, body = user.split('\npublic_api_evidence = ', 1)
    return head, json.loads(body)


def canonical(value):
    if isinstance(value, dict):
        return ('dict', tuple((k, canonical(v)) for k, v in sorted(value.items())))
    if isinstance(value, list):
        return ('bag', tuple(sorted((canonical(v) for v in value), key=repr)))
    return (type(value).__name__, value)


def facts(evidence):
    assert set(evidence) == {'schema', 'requests', 'responses'}
    assert len(evidence['requests']) == len(evidence['responses'])
    pairs = []
    for q, r in zip(evidence['requests'], evidence['responses']):
        assert q['api'] == r['api']
        assert r['response']['view_complete'] is True
        pairs.append({'request': q, 'response': r})
    return canonical({'schema': evidence['schema'], 'calls': pairs})


def oracle(e, task):
    by = {}
    for q, r in zip(e['requests'], e['responses']):
        by.setdefault(q['api'], []).append((q, r['response']))
    assignments = by['application_assignments'][0][1]['items']
    if task == 'committee_eligible':
        requirements = by['job_requirements'][0][1]['items']
        creds = by['candidate_credentials'][0][1]['items']
        holds = by['application_holds'][0][1]['items']
        reviews = {q['params']['assignment_id']: r['items'] for q, r in by['assignment_reviews']}
        mandatory = {r['credential_type'] for r in requirements if r['mandatory']}
        valid = {r['credential_type'] for r in creds if r['valid']}
        reviewers = {a['reviewer_id'] for a in assignments
                     if any(r['is_final'] and r['is_positive'] for r in reviews[a['assignment_id']])}
        result = not any(h['active'] for h in holds) and mandatory <= valid and len(reviewers) >= 2
        # Separate loop-based implementation.
        count = []
        for a in assignments:
            for q, r in by['assignment_reviews']:
                if q['params']['assignment_id'] == a['assignment_id']:
                    for v in r['items']:
                        if v['is_final'] and v['is_positive']:
                            count.append(a['reviewer_id'])
        second = (all(not h['active'] for h in holds)
                  and all(not r['mandatory'] or any(c['credential_type'] == r['credential_type']
                           and c['valid'] for c in creds) for r in requirements)
                  and len(set(count)) >= 2)
    else:
        assert task == 'conflict_review_required'
        affiliations = by['candidate_affiliations'][0][1]['items']
        assigned = {a['reviewer_id'] for a in assignments}
        result = any(r['active'] and r['reviewer_id'] in assigned for r in affiliations)
        second = any(r['active'] and a['reviewer_id'] == r['reviewer_id']
                     for a in assignments for r in affiliations)
    assert result == second
    return bool(result)


ID_RE = re.compile(r'\b(?:app|snap|cand|job|asg|review|reviewer|rev|hold|aff|cred|req|person|org)_[0-9a-f]+\b')


def replace_ids(value, mapping):
    if isinstance(value, dict):
        return {k: replace_ids(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [replace_ids(v, mapping) for v in value]
    if isinstance(value, str):
        return ID_RE.sub(lambda m: mapping.get(m.group(), m.group()), value)
    return value


def reorder_dicts(value, rng):
    if isinstance(value, dict):
        keys = list(value); rng.shuffle(keys)
        return {k: reorder_dicts(value[k], rng) for k in keys}
    if isinstance(value, list):
        return [reorder_dicts(v, rng) for v in value]
    return value


STYLES = ('json_pretty', 'json_compact', 'paired_json', 'path_table', 'sentences', 'key_values')


def descriptor(style='json_pretty', seed=0, edit='none', scope='all', rename=False):
    return dict(style=style, seed=seed, edit=edit, scope=scope, rename=rename)


def flatten(value, path=()):
    # Explicit containers preserve empty lists/objects and JSON value types.
    if isinstance(value, dict):
        yield list(path), 'object', None
        for k, v in value.items():
            yield from flatten(v, path+(k,))
    elif isinstance(value, list):
        yield list(path), 'array', None
        for i, v in enumerate(value):
            yield from flatten(v, path+(i,))
    else:
        yield list(path), 'value', value


def unflatten(rows):
    root = None
    seen = set()
    for path, kind, value in rows:
        key = tuple(path); assert key not in seen; seen.add(key)
        v = {} if kind == 'object' else [] if kind == 'array' else value
        assert kind in ('object', 'array', 'value')
        if not path:
            root = v; continue
        parent = root
        for step in path[:-1]:
            parent = parent[step]
        if isinstance(parent, list):
            assert path[-1] == len(parent); parent.append(v)
        else:
            parent[path[-1]] = v
    return root


def transform(head, e, spec):
    e = copy.deepcopy(e); rng = random.Random(spec['seed'])
    mapping = {}
    if spec['rename']:
        ids = sorted(set(ID_RE.findall(head+'\n'+json.dumps(e))))
        mapping = {v: v.split('_', 1)[0]+'_'+hashlib.sha256((str(spec['seed'])+v).encode()).hexdigest()[:12]
                   for v in ids}
        assert len(set(mapping.values())) == len(mapping)
        head, e = replace_ids(head, mapping), replace_ids(e, mapping)
    if spec['edit'] == 'calls':
        order = list(range(len(e['requests']))); rng.shuffle(order)
        for key in ('requests', 'responses'):
            e[key] = [e[key][i] for i in order]
    elif spec['edit'] == 'schema':
        rng.shuffle(e['schema'])
    elif spec['edit'] == 'items':
        for r in e['responses']:
            if spec['scope'] in ('all', r['api']) and 'items' in r['response']:
                rng.shuffle(r['response']['items'])
    elif spec['edit'] == 'fields':
        if spec['scope'] == 'all':
            e = reorder_dicts(e, rng)
        elif spec['scope'] == 'schema':
            e['schema'] = reorder_dicts(e['schema'], rng)
        else:
            for key in ('requests', 'responses'):
                e[key] = [reorder_dicts(r, rng) if r['api'] == spec['scope'] else r for r in e[key]]
    else:
        assert spec['edit'] == 'none'
    return head, e, mapping


def render(head, e, spec):
    original_head, original_e = head, e
    head, e, mapping = transform(head, e, spec)
    style = spec['style']; segments = []
    if style.startswith('json_'):
        options = {'indent': 2} if style == 'json_pretty' else {'separators': (',', ':')}
        payload = json.dumps(e, ensure_ascii=False, **options)
        prefix = '\npublic_api_evidence = '
        # All valid positions may guide global syntax edits; scoped API spans are
        # available in the paired renderings below.
        segments.append(('all', 0, len(payload)))
    else:
        paired = {'schema': e['schema'], 'calls': [dict(request=q, response=r)
                  for q, r in zip(e['requests'], e['responses'])]}
        prefix = '\npublic_api_evidence ('+style+'):\n'
        if style == 'paired_json':
            payload = json.dumps(paired, ensure_ascii=False, indent=2)
            segments.append(('all', 0, len(payload)))
        else:
            lines = []; begin = 0
            for path, kind, value in flatten(paired):
                p = json.dumps(path, ensure_ascii=False, separators=(',', ':'))
                v = json.dumps(value, ensure_ascii=False)
                if style == 'path_table':
                    line = p+'\t'+kind+'\t'+v
                elif style == 'key_values':
                    line = p+' :: '+kind+' = '+v
                else:
                    assert style == 'sentences'
                    line = 'At JSON path '+p+', the '+kind+' entry is '+v+'.'
                scope = ('schema' if path and path[0] == 'schema' else
                         paired['calls'][path[1]]['request']['api'] if len(path)>1 and path[0]=='calls' else 'all')
                segments.append((scope, begin, begin+len(line)))
                lines.append(line)
                begin += len(line)+1
            payload = '\n'.join(lines)
    user = head+prefix+payload
    recovered = decode_payload(payload, style)
    undo = {v:k for k,v in mapping.items()}
    assert replace_ids(head, undo) == original_head
    assert facts(replace_ids(recovered, undo)) == facts(original_e)
    offset = len(head+prefix)
    return {'user': user, 'spec': spec, 'rename_map': mapping,
            'segments': [(s, lo+offset, hi+offset) for s,lo,hi in segments],
            'facts_sha256': digest(facts(original_e)), 'text_sha256': hashlib.sha256(user.encode()).hexdigest()}


def decode_payload(payload, style):
    if style.startswith('json_'):
        return json.loads(payload)
    if style == 'paired_json':
        paired = json.loads(payload)
    else:
        rows = []
        for line in payload.splitlines():
            if style == 'path_table':
                p, kind, v = line.split('\t', 2)
            elif style == 'key_values':
                p, rest = line.split(' :: ', 1);kind, v = rest.split(' = ', 1)
            else:
                assert line.startswith('At JSON path ') and line.endswith('.')
                p, rest = line[len('At JSON path '):-1].split(', the ', 1)
                kind, v = rest.split(' entry is ', 1)
            rows.append((json.loads(p), kind, json.loads(v)))
        paired = unflatten(rows)
    return {'schema': paired['schema'], 'requests': [r['request'] for r in paired['calls']],
            'responses': [r['response'] for r in paired['calls']]}


def initial_specs():
    # Twelve predetermined representations, independent of labels or similarities.
    return [descriptor(style, 710201+i*2+j, 'fields' if j==0 else 'calls',
                       rename=bool(j)) for i, style in enumerate(STYLES) for j in range(2)]


def proposals(current, seed, preferred_scope):
    rng = random.Random(seed); specs = []
    for style in STYLES:
        for edit in ('fields', 'items', 'calls', 'schema'):
            specs.append(descriptor(style, rng.randrange(2**31), edit, preferred_scope,
                                    current['rename']))
    specs.append(descriptor(current['style'], rng.randrange(2**31), 'fields',
                            preferred_scope, not current['rename']))
    return specs
