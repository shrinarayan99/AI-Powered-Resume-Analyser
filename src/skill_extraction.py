"""
Skill Extraction and Normalization Module.
Identifies skills in resume text using the canonical taxonomy, alias mappings,
and token-boundary regex matching with source-span and snippet tracking.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from src.utils import build_alias_to_canonical_map, load_skills_taxonomy


# Single-letter and short ambiguous tokens require context-aware regex
AMBIGUOUS_SKILLS = {
    "c": r"(?:\bC\b(?:\s+(?:programming|language|\+\+|/C\+\+|developer))|(?<=[,\s])C(?=[,\s]))",
    "r": r"(?:\bR\b(?:\s+(?:programming|language|scripting|studio))|(?<=[,\s])R(?=[,\s]))",
    "go": r"(?:\b(?:Go|Golang)\b(?:\s+(?:programming|language|developer))|\bGolang\b)",
}


def compile_skill_patterns(taxonomy: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pre-compile regex patterns for each canonical skill and its aliases."""
    compiled = []
    alias_map = build_alias_to_canonical_map(taxonomy)

    for item in taxonomy:
        canonical = item["canonical"]
        category = item.get("category", "general")
        all_terms = [canonical] + item.get("aliases", [])
        
        patterns = []
        for term in all_terms:
            t_lower = term.lower()
            if t_lower in AMBIGUOUS_SKILLS:
                pat = re.compile(AMBIGUOUS_SKILLS[t_lower], re.IGNORECASE)
            else:
                # Escape special regex chars like ++ or # or .
                escaped = re.escape(term)
                # Word boundary check
                pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
            patterns.append((term, pat))

        compiled.append({
            "canonical": canonical,
            "category": category,
            "patterns": patterns,
        })
    return compiled


def extract_skills_from_text(
    text: str,
    compiled_taxonomy: Optional[List[Dict[str, Any]]] = None,
    taxonomy: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Extract canonical skills from text with exact source-span offsets and context snippets.
    Returns:
      (canonical_skills_list, skills_with_metadata)
    where each metadata dict has:
      {"skill": canonical, "category": cat, "matched_term": term, "start": int, "end": int, "snippet": str}
    """
    if not text:
        return [], []

    if compiled_taxonomy is None:
        if taxonomy is None:
            taxonomy = load_skills_taxonomy()
        compiled_taxonomy = compile_skill_patterns(taxonomy)

    found_skills_map: Dict[str, Dict[str, Any]] = {}
    skills_with_spans: List[Dict[str, Any]] = []

    for entry in compiled_taxonomy:
        canonical = entry["canonical"]
        category = entry["category"]

        for term, pattern in entry["patterns"]:
            for match in pattern.finditer(text):
                start, end = match.span()
                matched_str = match.group(0).strip()
                if not matched_str:
                    continue

                # Context snippet: around 40 characters before and after
                snippet_start = max(0, start - 40)
                snippet_end = min(len(text), end + 40)
                snippet = text[snippet_start:snippet_end].replace("\n", " ").strip()
                if snippet_start > 0:
                    snippet = "..." + snippet
                if snippet_end < len(text):
                    snippet = snippet + "..."

                span_info = {
                    "skill": canonical,
                    "category": category,
                    "matched_term": matched_str,
                    "start": start,
                    "end": end,
                    "snippet": snippet,
                }
                skills_with_spans.append(span_info)

                if canonical not in found_skills_map:
                    found_skills_map[canonical] = span_info
                break  # If matched on this pattern, avoid duplicate hits for same term

    canonical_list = sorted(list(found_skills_map.keys()))
    return canonical_list, skills_with_spans
