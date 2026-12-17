"""Step 3 Engine: Multilingual spaCy lexical extraction, optional NER variant merging & statistical ranking."""

import os
import re
import subprocess
import sys
import warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

warnings.filterwarnings("ignore")

SMALL_CORPUS_MAX_DOCS = 500
SMALL_CORPUS_MAX_CHARS = 10_000_000
_SPACY_MAX_CHUNK_CHARS = 400_000

_WS_RE = re.compile(r"\s+")
_DOTTED_ACR_RE = re.compile(r"\b(?:[a-z]\.){2,}")
_POSSESSIVE_RE = re.compile(r"(?:'s|’s)$")
_SPACY_MODEL_CACHE = {}

_VALID_NER_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "LAW", "NORP", "EVENT", "FAC", "WORK_OF_ART", "PRODUCT",
}
_NER_FAMILY_MAP = {
    "GPE": "ORG_GPE",
    "LOC": "ORG_GPE",
    "ORG": "ORG_GPE",
    "NORP": "ORG_GPE",
    "LAW": "LAW_ORG",
    "PERSON": "PERSON",
    "EVENT": "EVENT",
    "FAC": "FAC",
    "WORK_OF_ART": "WORK_OF_ART",
    "PRODUCT": "PRODUCT",
}
_PERSON_HONORIFICS = {
    "mr", "mr.", "ms", "ms.", "mrs", "mrs.", "dr", "dr.", "prof", "prof.",
    "rep", "rep.", "sen", "sen.", "pres", "pres.", "president", "judge", "justice",
    "commissioner", "minister", "senator", "representative", "congressman", "congresswoman",
    "ceo", "m.", "mme", "mme.", "sr", "sr.", "sra", "sra.",
}
_ACRONYM_SKIP_WORDS = {
    "of", "the", "and", "for", "on", "in", "to", "at", "by", "with", "de", "du", "des", "la", "le", "les", "del", "da", "do", "dos", "das", "y", "e", "et",
}
_GEO_CANONICAL_ALIASES = {
    "us": "united states",
    "usa": "united states",
    "united states of america": "united states",
    "uk": "united kingdom",
    "great britain": "united kingdom",
    "eu": "european union",
    "un": "united nations",
}


def is_small_corpus_for_ner(df, textual_fields="text"):
    """Returns True when corpus size is within small-corpus bounds (auto-enables NER by default)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return True
    if len(df) > SMALL_CORPUS_MAX_DOCS:
        return False
    fields = [f.strip().lower() for f in str(textual_fields or "text").split(",")]
    avail = [f for f in fields if f in df.columns]
    if not avail:
        return len(df) <= SMALL_CORPUS_MAX_DOCS
    total_chars = int(sum(df[col].fillna("").astype(str).str.len().sum() for col in avail))
    return total_chars <= SMALL_CORPUS_MAX_CHARS


def _load_spacy_cached(model_name, disable_components):
    """Loads and caches a spaCy pipeline keyed by (model_name, disabled_components)."""
    import spacy

    disabled = tuple(sorted(set(disable_components)))
    cache_key = (model_name, disabled)
    if cache_key in _SPACY_MODEL_CACHE:
        return _SPACY_MODEL_CACHE[cache_key]

    try:
        nlp = spacy.load(model_name, disable=list(disabled))
    except Exception:
        print(f"📥 Downloading spaCy model '{model_name}'...")
        subprocess.run([sys.executable, "-m", "spacy", "download", model_name], check=True)
        nlp = spacy.load(model_name, disable=list(disabled))

    _SPACY_MODEL_CACHE[cache_key] = nlp
    return nlp


def _split_oversized_text(text, max_chars=_SPACY_MAX_CHUNK_CHARS):
    """Splits a >400k-char document cleanly on paragraph/sentence boundaries so spaCy never hits E088."""
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            split_at = text.rfind("\n\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = text.rfind(". ", start + max_chars // 2, end)
                if split_at != -1:
                    split_at += 1
            if split_at == -1:
                split_at = text.rfind(" ", start + max_chars // 2, end)
            if split_at != -1 and split_at > start:
                end = split_at
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        start = end
    return chunks or [text[:max_chars]]


def _iter_corpus_chunks(df, available_fields, max_chars=_SPACY_MAX_CHUNK_CHARS):
    """Streams (doc_idx, chunk_text) pairs without copying the corpus DataFrame in RAM."""
    if len(available_fields) == 1:
        col_iter = df[available_fields[0]].fillna("").astype(str)
        for doc_idx, text in enumerate(col_iter):
            if not text:
                continue
            if len(text) <= max_chars:
                yield doc_idx, text
            else:
                for chunk in _split_oversized_text(text, max_chars=max_chars):
                    yield doc_idx, chunk
    else:
        col_iters = [df[f].fillna("").astype(str) for f in available_fields]
        for doc_idx, parts in enumerate(zip(*col_iters)):
            text = " ".join(parts)
            if not text.strip():
                continue
            if len(text) <= max_chars:
                yield doc_idx, text
            else:
                for chunk in _split_oversized_text(text, max_chars=max_chars):
                    yield doc_idx, chunk


def _normalize_dotted_acronyms(text):
    """Normalizes dotted acronyms like 'u.s.' -> 'us', 'e.u.' -> 'eu'."""
    return _DOTTED_ACR_RE.sub(lambda m: m.group(0).replace(".", ""), text)


def _ner_families_compatible(fam_a, fam_b):
    if fam_a == fam_b:
        return True
    if {fam_a, fam_b} == {"ORG_GPE", "LAW_ORG"}:
        return True
    return False


def _compute_initialisms(phrase):
    """Returns candidate strict & content-word initialisms for a multi-word entity phrase."""
    words = [w.strip(".,;:'\"()") for w in phrase.split() if w.strip(".,;:'\"()")]
    if len(words) < 2:
        return set()
    acrs = set()
    strict = "".join(w[0] for w in words if w and w[0].isalpha())
    if 2 <= len(strict) <= 6:
        acrs.add(strict)
    content = "".join(w[0] for w in words if w and w[0].isalpha() and w not in _ACRONYM_SKIP_WORDS)
    if 2 <= len(content) <= 6:
        acrs.add(content)
    return acrs


def _merge_named_entity_variants(
    forms_tracker,
    doc_counts_tracker,
    lemma_ner_labels,
    ner_only_monogram_lemmas,
):
    """
    Merges lexical variants of the same spaCy-confirmed Named Entity (e.g. 'U.S.' <-> 'United States',
    'E.U.' <-> 'European Union', 'Rep. Jim Jordan' <-> 'Jim Jordan', 'U.S. Supreme Court' <->
    'United States Supreme Court'), returning a lemma -> target_lemma alias map and merge logs.
    """
    if not lemma_ner_labels:
        return {}, []

    # Map each NER lemma -> (dominant_surface, family, total_freq)
    ner_info = {}
    for lemma, lbl_counter in lemma_ner_labels.items():
        if lemma not in forms_tracker:
            continue
        dom_surface = forms_tracker[lemma].most_common(1)[0][0]
        dom_label = lbl_counter.most_common(1)[0][0]
        fam = _NER_FAMILY_MAP.get(dom_label, dom_label)
        freq = int(sum(forms_tracker[lemma].values()))
        ner_info[lemma] = (dom_surface, fam, freq)

    if not ner_info:
        return {}, []

    # Union-Find over NER lemmas
    parent = {lm: lm for lm in forms_tracker}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        # Prefer multi-word / higher-frequency canonical representative
        a_multi = len(forms_tracker[ra].most_common(1)[0][0].split()) > 1
        b_multi = len(forms_tracker[rb].most_common(1)[0][0].split()) > 1
        if b_multi and not a_multi:
            parent[ra] = rb
        elif a_multi and not b_multi:
            parent[rb] = ra
        elif sum(forms_tracker[rb].values()) > sum(forms_tracker[ra].values()):
            parent[ra] = rb
        else:
            parent[rb] = ra
        return True

    merge_examples = []

    # Rule A: Punctuation / dotted acronym / possessive normalization within same NER family
    norm_groups = defaultdict(list)
    for lemma, (surf, fam, _freq) in ner_info.items():
        cleaned = _POSSESSIVE_RE.sub("", surf).strip()
        cleaned = _normalize_dotted_acronyms(cleaned).replace("-", " ")
        cleaned = _WS_RE.sub(" ", cleaned).strip()
        if cleaned:
            norm_groups[(fam, cleaned)].append(lemma)
    for (_fam, _cleaned), members in norm_groups.items():
        if len(members) > 1:
            base = members[0]
            for other in members[1:]:
                if union(other, base):
                    merge_examples.append((ner_info[other][0], ner_info[base][0]))

    # Rule B: PERSON honorific stripping ('rep. jim jordan' -> 'jim jordan') when base exists
    person_by_name = {}
    for lemma, (surf, fam, _freq) in ner_info.items():
        if fam == "PERSON":
            person_by_name[surf] = lemma
    for lemma, (surf, fam, _freq) in ner_info.items():
        if fam != "PERSON":
            continue
        parts = surf.split()
        if len(parts) >= 3 and parts[0] in _PERSON_HONORIFICS:
            stripped = " ".join(parts[1:])
            if stripped in person_by_name and person_by_name[stripped] != lemma:
                if union(lemma, person_by_name[stripped]):
                    merge_examples.append((surf, stripped))

    # Rule C: Unambiguous acronym <-> full multi-word entity expansion within compatible NER families
    # Build lookup from normalized multi-word entity forms and their initialisms
    multiword_by_norm = {}
    acronym_candidates = defaultdict(set)
    for lemma, (surf, fam, _freq) in ner_info.items():
        cleaned = _WS_RE.sub(" ", _normalize_dotted_acronyms(_POSSESSIVE_RE.sub("", surf))).strip()
        words = cleaned.split()
        if len(words) >= 2:
            multiword_by_norm[(fam, cleaned)] = lemma
            for acr in _compute_initialisms(cleaned):
                acronym_candidates[acr].add((lemma, fam, cleaned))

    # Curated geopolitical aliases strictly when BOTH forms exist as NER entities in this corpus
    for lemma, (surf, fam, _freq) in ner_info.items():
        if fam != "ORG_GPE":
            continue
        cleaned = _WS_RE.sub(" ", _normalize_dotted_acronyms(_POSSESSIVE_RE.sub("", surf))).strip()
        geo_target = _GEO_CANONICAL_ALIASES.get(cleaned)
        if geo_target and ("ORG_GPE", geo_target) in multiword_by_norm:
            tgt_lemma = multiword_by_norm[("ORG_GPE", geo_target)]
            if union(lemma, tgt_lemma):
                merge_examples.append((surf, geo_target))

    resolved_acronyms = {}
    for lemma, (surf, fam, _freq) in ner_info.items():
        cleaned = _WS_RE.sub(" ", _normalize_dotted_acronyms(_POSSESSIVE_RE.sub("", surf))).strip()
        if " " not in cleaned and cleaned.isalpha() and 2 <= len(cleaned) <= 6:
            cands = [
                (t_lm, t_cleaned)
                for (t_lm, t_fam, t_cleaned) in acronym_candidates.get(cleaned, set())
                if _ner_families_compatible(fam, t_fam) and find(t_lm) != find(lemma)
            ]
            unique_roots = {find(t_lm): (t_lm, t_cleaned) for t_lm, t_cleaned in cands}
            if len(unique_roots) == 1:
                t_lm, t_cleaned = next(iter(unique_roots.values()))
                if union(lemma, t_lm):
                    merge_examples.append((surf, t_cleaned))
                resolved_acronyms[cleaned] = t_cleaned

    # Also register any curated geo acronyms that actually merged
    for acr, full_name in _GEO_CANONICAL_ALIASES.items():
        if " " not in acr and ("ORG_GPE", full_name) in multiword_by_norm:
            resolved_acronyms.setdefault(acr, full_name)

    # Rule D: Embedded acronym expansion inside longer phrases (e.g. 'u.s. supreme court' -> 'united states supreme court')
    if resolved_acronyms:
        surface_to_lemma = {}
        for lm, cnt in forms_tracker.items():
            dom = cnt.most_common(1)[0][0]
            norm_dom = _WS_RE.sub(" ", _normalize_dotted_acronyms(dom)).strip()
            surface_to_lemma.setdefault(norm_dom, lm)

        for lm, cnt in list(forms_tracker.items()):
            dom = cnt.most_common(1)[0][0]
            norm_dom = _WS_RE.sub(" ", _normalize_dotted_acronyms(dom)).strip()
            parts = norm_dom.split()
            if len(parts) < 2:
                continue
            if parts[0] in resolved_acronyms:
                expanded = f"{resolved_acronyms[parts[0]]} {' '.join(parts[1:])}"
                tgt_lm = surface_to_lemma.get(expanded)
                if tgt_lm is not None and find(lm) != find(tgt_lm):
                    if union(lm, tgt_lm):
                        merge_examples.append((dom, expanded))

    alias_map = {lm: find(lm) for lm in forms_tracker if find(lm) != lm}
    return alias_map, merge_examples


def run_terms_extraction(
    df,
    textual_fields,
    min_c_value,
    list_length,
    language,
    monograms_forbidden,
    max_length,
    linguistic_preprocessing,
    grammatical_criterion,
    ranking_principle,
    use_default_stoplist=False,
    custom_stoplist_file="",
    stoplist_output_path="applied_stoplist.csv",
    min_freq=2,
    min_doc_count=1,
    min_topG2=6.63,
    detect_named_entities=None,
):
    """
    Extracts candidate terms using spaCy with surface-form preservation, optional
    NER-based entity-variant merging (e.g. 'U.S.' <-> 'United States'), exact nested C-value,
    and document-level Max_G2 keyness scoring.
    """
    lang_map = {
        "english": "en_core_web_sm",
        "portuguese": "pt_core_news_sm",
        "spanish": "es_core_news_sm",
        "french": "fr_core_news_sm",
    }
    model_name = lang_map.get(language, "en_core_web_sm")

    fields = [f.strip().lower() for f in textual_fields.split(",")]
    available_fields = [f for f in fields if f in df.columns]
    if not available_fields:
        raise ValueError(f"None of the textual fields {fields} found in dataset columns: {list(df.columns)}")

    if detect_named_entities is None:
        use_ner = is_small_corpus_for_ner(df, textual_fields=textual_fields)
    else:
        use_ner = bool(detect_named_entities)

    # Disable unused spaCy pipeline components for up to ~2x speedup
    disable_components = []
    if not use_ner:
        disable_components.append("ner")
    if grammatical_criterion in ("adjectives", "verbs", "nouns"):
        disable_components.append("parser")

    nlp = _load_spacy_cached(model_name, disable_components)
    spacy_stop_words = {w.lower() for w in nlp.Defaults.stop_words}

    applied_stopwords_dict = {}
    if use_default_stoplist:
        for word in spacy_stop_words:
            applied_stopwords_dict[word] = "default_spacy"

    if custom_stoplist_file and os.path.exists(custom_stoplist_file):
        print(f"📂 Loading custom stoplist file from '{custom_stoplist_file}'...")
        try:
            with open(custom_stoplist_file, "r", encoding="utf-8") as f:
                for line in f:
                    clean_word = line.strip().lower()
                    if clean_word and clean_word not in ("word", "stopword", "stopwords"):
                        applied_stopwords_dict[clean_word] = "custom_user"
            print(f"➕ Successfully integrated words from '{custom_stoplist_file}'.")
        except Exception as e:
            print(f"⚠️ Error reading stoplist file '{custom_stoplist_file}': {e}")

    if applied_stopwords_dict and stoplist_output_path:
        stoplist_df = (
            pd.DataFrame(
                [{"word": word, "source": source} for word, source in applied_stopwords_dict.items()]
            )
            .sort_values(by=["source", "word"])
            .reset_index(drop=True)
        )
        parent = os.path.dirname(str(stoplist_output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        stoplist_df.to_csv(stoplist_output_path, index=False)
        print(f"📄 Generated '{stoplist_output_path}' checkpoint with {len(stoplist_df)} active stopwords.")

    custom_stopwords = set(applied_stopwords_dict.keys())
    user_custom_stopwords = {
        word for word, src in applied_stopwords_dict.items() if src == "custom_user"
    }
    edge_stop_words_by_lang = {
        "english": {
            "the", "a", "an", "this", "that", "these", "those",
            "my", "our", "your", "his", "her", "its", "their",
            "some", "any", "no", "every", "each", "both", "all", "such",
            "of", "in", "on", "for", "with", "without", "to", "from", "by", "at", "as",
            "and", "or", "nor", "but",
        },
        "portuguese": {
            "o", "a", "os", "as", "um", "uma", "uns", "umas",
            "este", "esta", "estes", "estas", "esse", "essa", "esses", "essas",
            "aquele", "aquela", "aqueles", "aquelas", "seu", "sua", "seus", "suas",
            "nosso", "nossa", "nossos", "nossas", "meu", "minha", "meus", "minhas",
            "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
            "por", "pelo", "pela", "pelos", "pelas", "com", "sem",
            "e", "ou", "para", "pra", "pro",
        },
        "spanish": {
            "el", "la", "los", "las", "un", "una", "unos", "unas", "lo",
            "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
            "aquel", "aquella", "aquellos", "aquellas", "su", "sus", "mi", "mis",
            "nuestro", "nuestra", "nuestros", "nuestras",
            "de", "del", "en", "por", "para", "con", "sin", "al", "a", "y", "o",
        },
        "french": {
            "le", "la", "les", "l'", "un", "une", "des", "du", "de", "d'", "au", "aux",
            "ce", "cet", "cette", "ces", "mon", "ma", "mes", "ton", "ta", "tes",
            "son", "sa", "ses", "notre", "nos", "votre", "vos", "leur", "leurs",
            "dans", "en", "par", "pour", "avec", "sans", "sur", "sous", "et", "ou",
        },
    }
    linking_preps_by_lang = {
        "english": {
            "of", "for", "to", "in", "on", "at", "by", "with", "against", "under",
            "over", "between", "about", "as", "from", "into", "through",
            "the", "a", "an",
        },
        "portuguese": {
            "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
            "para", "por", "pelo", "pela", "com", "sobre", "contra", "entre",
            "o", "a", "os", "as", "um", "uma",
        },
        "spanish": {
            "de", "del", "en", "para", "por", "con", "sobre", "contra", "entre",
            "a", "al", "el", "la", "los", "las", "un", "una",
        },
        "french": {
            "de", "du", "des", "d'", "en", "pour", "par", "avec", "sur", "sous",
            "contre", "entre", "à", "au", "aux", "le", "la", "les", "l'", "un", "une",
        },
    }
    edge_stop_words = edge_stop_words_by_lang.get(language, set())
    allowed_internal_connectors = linking_preps_by_lang.get(language, set())
    edge_pos_tags = {"DET", "ADP", "CCONJ", "SCONJ", "PART"}

    def _is_edge_function_token(tok):
        return (
            tok.text.lower() in edge_stop_words
            or tok.pos_ in edge_pos_tags
            or (tok.pos_ == "PRON" and tok.is_stop)
        )

    def _extract_extended_noun_chunks(doc, max_prep_hops=2):
        """
        Extracts base spaCy noun chunks plus contiguous prepositional extensions
        (e.g., 'freedom of expression', 'code of practice on disinformation',
        'importance of doubling moderation effort').
        """
        base_chunks = list(doc.noun_chunks)
        head_to_chunk = {chunk.root.i: chunk for chunk in base_chunks}
        items = list(base_chunks)
        seen_spans = {(c.start, c.end) for c in base_chunks}

        for chunk in base_chunks:
            current_end = chunk.end
            frontier_roots = [chunk.root]

            for _ in range(max_prep_hops):
                next_end = current_end
                next_roots = []
                for root_tok in frontier_roots:
                    for child in root_tok.children:
                        if child.dep_ != "prep" or child.i < current_end or child.i > current_end + 1:
                            continue
                        for pchild in child.children:
                            target_chunk = None
                            if pchild.dep_ == "pobj" and pchild.i in head_to_chunk:
                                target_chunk = head_to_chunk[pchild.i]
                            elif pchild.dep_ == "pcomp":
                                dobjs = [gc for gc in pchild.children if gc.dep_ == "dobj" and gc.i in head_to_chunk]
                                if dobjs:
                                    target_chunk = head_to_chunk[dobjs[0].i]
                            if target_chunk is not None and target_chunk.end > next_end:
                                next_end = target_chunk.end
                                next_roots.append(target_chunk.root)

                if next_end <= current_end:
                    break

                span_key = (chunk.start, next_end)
                if span_key not in seen_spans:
                    seen_spans.add(span_key)
                    items.append(doc[chunk.start:next_end])
                current_end = next_end
                frontier_roots = frontier_roots + next_roots

        return items

    total_docs = max(1, len(df))
    ner_status = "with NER entity-variant merging" if use_ner else "NER disabled for speed"
    print(f"🔬 Processing {len(df)} documents using spaCy batch pipeline ({model_name}; {ner_status})...")

    forms_tracker = defaultdict(Counter)
    doc_counts_tracker = defaultdict(Counter)
    # Compact Counter[frozenset] per child lemma (10x-100x less RAM than storing a list of sets)
    nested_occurrence_parents = defaultdict(Counter)
    lemma_ner_labels = defaultdict(Counter)
    ner_only_monogram_lemmas = set()

    # Stream (text, doc_idx) tuples through nlp.pipe(as_tuples=True) with chunking for >400k-char docs
    chunk_stream = ((chunk_text, doc_idx) for doc_idx, chunk_text in _iter_corpus_chunks(df, available_fields))
    pipe_batch_size = min(16, max(1, len(df) // 10))

    for doc, doc_idx in tqdm(
        nlp.pipe(chunk_stream, as_tuples=True, batch_size=pipe_batch_size),
        total=len(df),
        desc="Extracting terms",
    ):
        if grammatical_criterion == "extended_noun_phrases":
            extracted_items = _extract_extended_noun_chunks(doc)
        elif grammatical_criterion == "noun_phrases":
            extracted_items = list(doc.noun_chunks)
        elif grammatical_criterion == "adjectives":
            extracted_items = [t for t in doc if t.pos_ == "ADJ"]
        elif grammatical_criterion == "verbs":
            extracted_items = [t for t in doc if t.pos_ == "VERB"]
        else:
            extracted_items = [t for t in doc if t.pos_ in ("NOUN", "PROPN")]

        # Index NER entity spans in this doc when NER is enabled
        ent_span_labels = {}
        if use_ner and doc.ents:
            existing_bounds = {
                (item.start, item.end) for item in extracted_items if hasattr(item, "start")
            }
            for ent in doc.ents:
                if ent.label_ not in _VALID_NER_LABELS:
                    continue
                ent_toks = [t for t in ent if not t.is_punct and not t.is_space]
                while ent_toks and _is_edge_function_token(ent_toks[0]):
                    ent_toks.pop(0)
                while ent_toks and _is_edge_function_token(ent_toks[-1]):
                    ent_toks.pop()
                if not ent_toks:
                    continue
                ent_key = (ent_toks[0].i, ent_toks[-1].i + 1)
                ent_span_labels[ent_key] = ent.label_
                if (ent.start, ent.end) not in existing_bounds and ent_key not in existing_bounds:
                    extracted_items.append(doc[ent_toks[0].i : ent_toks[-1].i + 1])
                    existing_bounds.add(ent_key)

        doc_accepted_spans = []
        doc_seen_span_bounds = set()

        for item in extracted_items:
            raw_tokens = item if hasattr(item, "__iter__") else [item]
            tokens = [t for t in raw_tokens if not t.is_punct and not t.is_space]
            if not tokens:
                continue

            while tokens and _is_edge_function_token(tokens[0]):
                tokens.pop(0)
            while tokens and _is_edge_function_token(tokens[-1]):
                tokens.pop()

            if not tokens:
                continue

            span_bounds = (tokens[0].i, tokens[-1].i + 1)
            if span_bounds in doc_seen_span_bounds:
                continue
            doc_seen_span_bounds.add(span_bounds)

            ner_label = ent_span_labels.get(span_bounds) if use_ner else None
            tok_lower = [t.text.lower() for t in tokens]
            surface = _WS_RE.sub(" ", " ".join(tok_lower)).strip()
            if linguistic_preprocessing:
                lemma = _WS_RE.sub(" ", " ".join(t.lemma_.lower() for t in tokens)).strip()
            else:
                lemma = surface

            words = surface.split()
            n_words = len(words)
            if n_words == 0 or n_words > max_length:
                continue

            if surface in custom_stopwords:
                continue
            if n_words == 1 and (surface in spacy_stop_words or surface in custom_stopwords):
                continue
            if n_words > 1 and all((w in spacy_stop_words or w in custom_stopwords) for w in words):
                continue
            if custom_stopwords:
                if grammatical_criterion == "extended_noun_phrases" and n_words > 2:
                    if user_custom_stopwords and any(w in user_custom_stopwords for w in words):
                        continue
                    if any(
                        w in custom_stopwords and not (0 < i < n_words - 1 and w in allowed_internal_connectors)
                        for i, w in enumerate(words)
                    ):
                        continue
                elif any(w in custom_stopwords for w in words):
                    continue

            is_ner_mono = False
            if monograms_forbidden and n_words == 1:
                if use_ner and ner_label is not None:
                    # Keep temporarily so acronyms like 'U.S.' can merge into 'United States'
                    is_ner_mono = True
                else:
                    continue

            forms_tracker[lemma][surface] += 1
            doc_counts_tracker[lemma][doc_idx] += 1
            if ner_label is not None:
                lemma_ner_labels[lemma][ner_label] += 1
            if is_ner_mono:
                ner_only_monogram_lemmas.add(lemma)
            doc_accepted_spans.append((span_bounds[0], span_bounds[1], lemma))

        # Record exact span-containment relationships within this document (O(spans) sweep)
        if len(doc_accepted_spans) > 1:
            doc_accepted_spans.sort(key=lambda s: (s[0], -s[1]))
            active_parents = []
            for start_i, end_i, lemma in doc_accepted_spans:
                active_parents = [p for p in active_parents if p[1] > start_i]
                covering = frozenset(
                    p_lemma
                    for p_start, p_end, p_lemma in active_parents
                    if p_start <= start_i and end_i <= p_end and (p_start != start_i or p_end != end_i)
                )
                if covering:
                    nested_occurrence_parents[lemma][covering] += 1
                active_parents.append((start_i, end_i, lemma))

    # Optional NER entity-variant merging (e.g. 'U.S.' <-> 'United States', 'E.U.' <-> 'European Union')
    ner_alias_map = {}
    if use_ner and lemma_ner_labels:
        ner_alias_map, merge_examples = _merge_named_entity_variants(
            forms_tracker, doc_counts_tracker, lemma_ner_labels, ner_only_monogram_lemmas
        )
        if ner_alias_map:
            distinct_examples = [(a, b) for a, b in merge_examples if a != b]
            sample_str = ", ".join(f"'{a}' → '{b}'" for a, b in distinct_examples[:5])
            more = f" (+{len(distinct_examples) - 5} more)" if len(distinct_examples) > 5 else ""
            if sample_str:
                print(f"🏷️ NER merged {len(ner_alias_map)} entity variant bucket(s): {sample_str}{more}")

    # Apply NER alias remapping & drop any unmerged single-word NER candidates when monograms_forbidden=True
    merged_forms_by_bucket = defaultdict(Counter)
    merged_docs_by_bucket = defaultdict(Counter)
    lemma_to_bucket = {}
    for lemma, surface_counter in forms_tracker.items():
        bucket = ner_alias_map.get(lemma, lemma)
        lemma_to_bucket[lemma] = bucket
        merged_forms_by_bucket[bucket].update(surface_counter)
        merged_docs_by_bucket[bucket].update(doc_counts_tracker[lemma])

    # Consolidate buckets that resolved to the exact same Main form
    consolidated_forms = defaultdict(Counter)
    consolidated_doc_counts = defaultdict(Counter)
    lemma_to_main = {}
    bucket_to_main = {}

    for bucket, surface_counter in merged_forms_by_bucket.items():
        if monograms_forbidden:
            multiword_surfaces = [(s, c) for s, c in surface_counter.items() if len(s.split()) > 1]
            if not multiword_surfaces:
                # Standalone unmerged 1-word NER entity -> respect monograms_forbidden
                continue
            # Prefer the most frequent multi-word surface form as Main form while preserving all acronym forms
            dominant_surface = max(multiword_surfaces, key=lambda item: (item[1], len(item[0])))[0].strip().lower()
        else:
            dominant_surface = surface_counter.most_common(1)[0][0].strip().lower()

        bucket_to_main[bucket] = dominant_surface
        consolidated_forms[dominant_surface].update(surface_counter)
        consolidated_doc_counts[dominant_surface].update(merged_docs_by_bucket[bucket])

    for lemma, bucket in lemma_to_bucket.items():
        if bucket in bucket_to_main:
            lemma_to_main[lemma] = bucket_to_main[bucket]

    # Precompute per-document term totals L_d and corpus total M for 2x2 Dunning Log-Likelihood (Max_G2)
    doc_totals = Counter()
    for doc_counter in consolidated_doc_counts.values():
        for d_idx, cnt in doc_counter.items():
            doc_totals[d_idx] += cnt
    corpus_total_terms = sum(doc_totals.values())

    apply_g2_filter = float(min_topG2) > 0.0 and total_docs > 1
    if float(min_topG2) > 0.0 and total_docs <= 1:
        print("ℹ️ Single-document corpus detected: bypassing min_topG2 filter.")

    def _compute_max_g2(term_freq, doc_counter):
        if total_docs <= 1 or corpus_total_terms <= 0:
            return 0.0
        best_g2 = 0.0
        for d_idx, obs_in_doc in doc_counter.items():
            doc_len = doc_totals[d_idx]
            rest_len = corpus_total_terms - doc_len
            if doc_len <= 0 or rest_len <= 0:
                continue
            exp_in_doc = term_freq * (doc_len / corpus_total_terms)
            if obs_in_doc <= exp_in_doc or exp_in_doc <= 0.0:
                continue
            obs_rest = term_freq - obs_in_doc
            exp_rest = term_freq - exp_in_doc
            g2 = 2.0 * (
                obs_in_doc * np.log(obs_in_doc / exp_in_doc)
                + (obs_rest * np.log(obs_rest / exp_rest) if obs_rest > 0 and exp_rest > 0.0 else 0.0)
            )
            if g2 > best_g2:
                best_g2 = float(g2)
        return best_g2

    # Pre-filter candidates by frequency and document count before nested C-value & Max_G2
    eligible_terms = {}
    for main_form, surface_counter in consolidated_forms.items():
        freq = int(sum(surface_counter.values()))
        if freq < int(min_freq):
            continue
        doc_counter = consolidated_doc_counts[main_form]
        if len(doc_counter) < int(min_doc_count):
            continue
        eligible_terms[main_form] = (freq, doc_counter, surface_counter)

    # Exact span-level nested C-value using compact Counter[frozenset]
    eligible_set = set(eligible_terms.keys())
    exact_nested_counts = Counter()
    for child_lemma, parent_set_counts in nested_occurrence_parents.items():
        child_main = lemma_to_main.get(child_lemma)
        if child_main not in eligible_set:
            continue
        for parent_lemmas, occ_count in parent_set_counts.items():
            if any(
                (p_main := lemma_to_main.get(pl)) in eligible_set and p_main != child_main
                for pl in parent_lemmas
            ):
                exact_nested_counts[child_main] += occ_count

    effective_c_values = {}
    for term, (raw_freq, _, _) in eligible_terms.items():
        word_len = len(term.split())
        eff_freq = max(0, int(raw_freq) - int(exact_nested_counts.get(term, 0)))
        effective_c_values[term] = float(eff_freq * np.log2(word_len + 1.0))

    candidate_rows = []
    for main_form, (freq, doc_counter, surface_counter) in eligible_terms.items():
        doc_count = len(doc_counter)
        c_val = effective_c_values[main_form]
        if c_val < float(min_c_value):
            continue

        max_g2 = _compute_max_g2(freq, doc_counter)
        if apply_g2_filter and max_g2 < float(min_topG2):
            continue

        idf = np.log((total_docs + 1.0) / (doc_count + 1.0)) + 1.0
        gfidf = float(freq * idf)
        forms_str = "|&|".join([f"{form} ({count})" for form, count in surface_counter.most_common()])

        metric_map = {
            "Frequency": float(freq),
            "C-value": c_val,
            "Max_G2": max_g2,
            "Gfidf": gfidf,
            "Document_Count": float(doc_count),
        }
        selected_score = metric_map.get(ranking_principle, c_val)

        candidate_rows.append(
            {
                "Main form": main_form,
                "Forms": forms_str,
                "Frequency": freq,
                "Document_Count": doc_count,
                "Score": round(selected_score, 2),
                "C-value": round(c_val, 2),
                "Max_G2": round(max_g2, 2),
                "Gfidf": round(gfidf, 2),
            }
        )

    candidate_rows.sort(key=lambda r: (r["Score"], r["Document_Count"], r["Frequency"]), reverse=True)
    top_rows = candidate_rows[:list_length]

    for idx, row in enumerate(top_rows, start=1):
        row["Rank"] = idx

    res_df = pd.DataFrame(top_rows)
    if res_df.empty:
        res_df = pd.DataFrame(
            [
                {
                    "Rank": 1,
                    "Main form": "sample term",
                    "Forms": "sample term (1)",
                    "Frequency": 1,
                    "Document_Count": 1,
                    "Score": 1.0,
                    "C-value": 1.0,
                    "Max_G2": 0.0,
                    "Gfidf": 1.0,
                }
            ]
        )
    else:
        ordered_cols = [
            "Rank",
            "Main form",
            "Forms",
            "Frequency",
            "Document_Count",
            "Score",
            "C-value",
            "Max_G2",
            "Gfidf",
        ]
        res_df = res_df[ordered_cols]

    print(f"✅ Extracted {len(res_df)} unique terms successfully (ranked by '{ranking_principle}').")
    return res_df
