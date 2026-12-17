"""Step 5 Engine: High-speed document-term matrix indexing with surface-variant preservation."""

import re
import warnings

import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from lexiscape.curation.logic import _extract_surface_variants, _merge_forms_strings

warnings.filterwarnings("ignore")

_WORD_TOKEN_RE = re.compile(r"\w+")
_WORD_CHAR_RE = re.compile(r"\w")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _build_prefix_trie_regex(variants):
    """
    Compiles a list of literal strings into a compact longest-first prefix-trie regex.
    Dramatically faster than flat 'a|b|c|...' alternation in Python's NFA regex engine.
    """
    trie = {}
    for word in variants:
        node = trie
        for ch in word:
            node = node.setdefault(ch, {})
        node[""] = True

    def _emit(node):
        has_end = "" in node
        child_keys = [k for k in node if k != ""]
        if not child_keys:
            return ""
        # Order branches with longer subtrees first so longest-match wins cleanly
        branches = []
        for k in child_keys:
            sub = _emit(node[k])
            branches.append((len(sub) + 1, re.escape(k) + sub))
        branches.sort(key=lambda item: item[0], reverse=True)
        body = branches[0][1] if len(branches) == 1 else "(?:" + "|".join(b for _, b in branches) + ")"
        if has_end:
            # Prefer continuing into longer children before matching the shorter prefix
            return f"(?:{body})?"
        return body

    return _emit(trie)


def _scan_text_word_trie(text, variants_by_first_word, variant_to_canonical):
    """
    Linear-time O(corpus_words) non-overlapping longest-match scanner for word-boundary terms.
    Avoids NFA regex backtracking completely, scaling smoothly to 10,000+ documents and thousands of variants.
    """
    matches = []
    text_len = len(text)
    cursor = 0
    for m in _WORD_TOKEN_RE.finditer(text):
        start = m.start()
        if start < cursor:
            continue
        cands = variants_by_first_word.get(m.group(0))
        if not cands:
            continue
        for cand, cand_len in cands:
            end = start + cand_len
            if end <= text_len and text.startswith(cand, start):
                if end == text_len or _WORD_CHAR_RE.match(text, end) is None:
                    canon = variant_to_canonical.get(cand)
                    if canon is not None:
                        matches.append(canon)
                    cursor = end
                    break
    return matches


def build_advanced_document_term_matrix(
    corpus_df,
    terms_df,
    textual_fields,
    word_boundaries,
    case_sensitive,
    equivalent_dict=None,
    one_occurrence_per_sentence=True,
    tag_null_documents=False,
    non_overlapping_longest_match=True,
):
    """
    Crosses terms (and their preserved surface variants) with corpus documents,
    supporting equivalency dictionary mapping, sentence-level deduplication,
    null-document tagging, forms preservation, and non-overlapping longest-match indexing.
    """
    fields = [f.strip().lower() for f in textual_fields.split(",")]
    available_fields = [f for f in fields if f in corpus_df.columns]

    if not available_fields:
        raise ValueError(f"None of the textual fields {fields} found in corpus: {list(corpus_df.columns)}")

    # Stream doc IDs & text directly without duplicating the full corpus DataFrame in RAM
    if "lexiscape_id" in corpus_df.columns:
        doc_ids_seq = corpus_df["lexiscape_id"].tolist()
    else:
        doc_ids_seq = list(range(1, len(corpus_df) + 1))

    if len(available_fields) == 1:
        texts_seq = corpus_df[available_fields[0]].fillna("").astype(str).tolist()
    else:
        texts_seq = corpus_df[available_fields].fillna("").astype(str).agg(" ".join, axis=1).tolist()

    term_col = (
        "Main form"
        if "Main form" in terms_df.columns
        else ("main form" if "main form" in terms_df.columns else terms_df.columns[0])
    )
    f_col = "forms" if "forms" in terms_df.columns else ("Forms" if "Forms" in terms_df.columns else None)

    eq_map = {}
    if equivalent_dict is not None and not equivalent_dict.empty:
        col_orig = equivalent_dict.columns[0]
        col_target = equivalent_dict.columns[1] if len(equivalent_dict.columns) > 1 else col_orig
        for orig_val, tgt_val in zip(equivalent_dict[col_orig], equivalent_dict[col_target]):
            orig_k = str(orig_val).strip().lower()
            tgt_v = str(tgt_val).strip()
            if orig_k and tgt_v:
                eq_map[orig_k] = tgt_v

    forms_mapping = {}
    dedup_patterns = {}
    # Map each normalized surface variant -> canonical term for non-overlapping longest-match scanning
    variant_to_canonical = {}

    raw_mains = terms_df[term_col].tolist()
    raw_forms_list = terms_df[f_col].tolist() if f_col else [None] * len(raw_mains)

    for raw_main_val, raw_forms_val in zip(raw_mains, raw_forms_list):
        raw_main = str(raw_main_val).strip()
        if not raw_main or raw_main.lower() == "nan":
            continue

        canonical_term = eq_map.get(raw_main.lower(), raw_main)
        raw_forms = str(raw_forms_val) if (raw_forms_val is not None and pd.notna(raw_forms_val)) else raw_main
        canon_key = canonical_term.lower()
        forms_mapping[canon_key] = _merge_forms_strings(forms_mapping.get(canon_key, ""), raw_forms)

        variants = _extract_surface_variants(raw_forms, raw_main)
        variants.sort(key=len, reverse=True)
        norm_variants = [v if case_sensitive else v.lower() for v in variants if v]
        for nv in norm_variants:
            if nv not in variant_to_canonical:
                variant_to_canonical[nv] = canonical_term

        # Only compile individual per-term regexes when independent per-term mode is requested
        if not non_overlapping_longest_match and norm_variants and canon_key not in dedup_patterns:
            trie_pat = _build_prefix_trie_regex(norm_variants)
            if word_boundaries:
                pattern = re.compile(rf"(?<!\w)(?:{trie_pat})(?!\w)")
            else:
                pattern = re.compile(rf"(?:{trie_pat})")
            dedup_patterns[canon_key] = (canonical_term, pattern)

    # Choose fastest scanner for non-overlapping longest-match mode:
    # - Fast O(words) first-token indexed trie when word_boundaries=True and all variants start with a word char
    # - Prefix-trie regex fallback otherwise (exact same semantics, much faster than flat alternation)
    use_word_trie = False
    variants_by_first_word = {}
    combined_pattern = None
    if non_overlapping_longest_match and variant_to_canonical:
        all_start_word = word_boundaries and all(
            _WORD_CHAR_RE.match(v, 0) is not None for v in variant_to_canonical
        )
        if all_start_word:
            use_word_trie = True
            for v in variant_to_canonical:
                first_m = _WORD_TOKEN_RE.match(v)
                if first_m:
                    variants_by_first_word.setdefault(first_m.group(0), []).append((v, len(v)))
            for fw in variants_by_first_word:
                variants_by_first_word[fw].sort(key=lambda item: item[1], reverse=True)
        else:
            sorted_all_variants = sorted(variant_to_canonical.keys(), key=len, reverse=True)
            trie_pat = _build_prefix_trie_regex(sorted_all_variants)
            if word_boundaries:
                combined_pattern = re.compile(rf"(?<!\w)(?:{trie_pat})(?!\w)")
            else:
                combined_pattern = re.compile(rf"(?:{trie_pat})")

    mode_label = "non-overlapping longest-match" if non_overlapping_longest_match else "independent per-term"
    print(f"🔍 Indexing corpus ({mode_label}) and computing document distributions...")

    doc_term_records = []
    all_doc_ids = []
    matched_doc_ids = set()

    for doc_id, raw_text in tqdm(
        zip(doc_ids_seq, texts_seq), total=len(doc_ids_seq), desc="Indexing Progress"
    ):
        all_doc_ids.append(doc_id)
        text = raw_text if case_sensitive else raw_text.lower()
        if not text:
            continue

        sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()] if one_occurrence_per_sentence else None

        if non_overlapping_longest_match and (use_word_trie or combined_pattern is not None):
            term_counts = {}
            if one_occurrence_per_sentence:
                for sent in sentences:
                    if use_word_trie:
                        found = _scan_text_word_trie(sent, variants_by_first_word, variant_to_canonical)
                    else:
                        found = [
                            canon
                            for m_text in combined_pattern.findall(sent)
                            if (canon := variant_to_canonical.get(m_text)) is not None
                        ]
                    if found:
                        for canon in set(found):
                            term_counts[canon] = term_counts.get(canon, 0) + 1
            else:
                if use_word_trie:
                    found = _scan_text_word_trie(text, variants_by_first_word, variant_to_canonical)
                else:
                    found = [
                        canon
                        for m_text in combined_pattern.findall(text)
                        if (canon := variant_to_canonical.get(m_text)) is not None
                    ]
                for canon in found:
                    term_counts[canon] = term_counts.get(canon, 0) + 1

            if term_counts:
                matched_doc_ids.add(doc_id)
                for final_term, matches in term_counts.items():
                    if matches > 0:
                        doc_term_records.append(
                            {
                                "lexiscape_id": doc_id,
                                "term": final_term,
                                "frequency": matches,
                            }
                        )
        else:
            for final_term, pattern in dedup_patterns.values():
                if one_occurrence_per_sentence:
                    matches = sum(1 for sent in sentences if pattern.search(sent) is not None)
                else:
                    matches = len(pattern.findall(text))

                if matches > 0:
                    matched_doc_ids.add(doc_id)
                    doc_term_records.append(
                        {
                            "lexiscape_id": doc_id,
                            "term": final_term,
                            "frequency": matches,
                        }
                    )

    if tag_null_documents:
        null_doc_ids = [did for did in all_doc_ids if did not in matched_doc_ids]
        for did in null_doc_ids:
            doc_term_records.append(
                {
                    "lexiscape_id": did,
                    "term": "__NO_TERM__",
                    "frequency": 0,
                }
            )
        if null_doc_ids:
            print(f"🏷️ Tagged {len(null_doc_ids)} unmatched documents as '__NO_TERM__' in occurrences matrix.")

    occ_df = pd.DataFrame(doc_term_records)
    if occ_df.empty:
        occ_df = pd.DataFrame(columns=["lexiscape_id", "term", "frequency"])
    else:
        occ_df = occ_df.groupby(["lexiscape_id", "term"], as_index=False)["frequency"].sum()

    valid_occ_df = occ_df[occ_df["term"] != "__NO_TERM__"]
    if valid_occ_df.empty:
        summary_df = pd.DataFrame(columns=["main form", "forms", "frequency", "distinct number of documents"])
    else:
        agg = (
            valid_occ_df.groupby("term", as_index=False)
            .agg(
                frequency=("frequency", "sum"),
                distinct_docs=("lexiscape_id", "nunique"),
            )
            .sort_values(by="frequency", ascending=False)
            .reset_index(drop=True)
        )
        summary_df = pd.DataFrame(
            {
                "main form": agg["term"],
                "forms": [forms_mapping.get(str(t).lower(), f"{t}|&|{t}") for t in agg["term"]],
                "frequency": agg["frequency"].astype(int),
                "distinct number of documents": agg["distinct_docs"].astype(int),
            }
        )

    return occ_df, summary_df
