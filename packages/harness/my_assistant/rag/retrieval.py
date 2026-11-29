"""Build lexical queries and compare the evidence in their candidate passages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from my_assistant.sandbox.workspace_search import _quote_fts_term, _split_terms

_QUESTION_BREAKS = re.compile(r"[？?！!；;\n]+")
_QUESTION_WORDS = frozenset(
    {
        "吗",
        "呢",
        "的",
        "请问",
        "什么",
        "怎么",
        "如何",
        "多少",
        "是否",
        "哪些",
        "需要",
        "请",
        "一下",
        "什么时候",
        "问题",
        "咨询",
    }
)
_QUALIFIERS = frozenset(
    {
        "期限",
        "时限",
        "截止",
        "日期",
        "时间",
        "流程",
        "步骤",
        "条件",
        "要求",
        "规则",
        "政策",
        "规定",
        "内部",
    }
)
_ALIASES = {
    "差旅": ("差旅", "出差"),
    "出差": ("差旅", "出差"),
    "期限": ("期限", "时限", "截止"),
    "时限": ("期限", "时限", "截止"),
    "截止": ("期限", "时限", "截止"),
}
_NEARBY_CHARS = 80

# Compare strength, coverage and proximity before the fused BM25 rank.
Relevance = tuple[int, float, float, int]


@dataclass(frozen=True)
class SearchTerms:
    text: str
    groups: tuple[tuple[str, ...], ...]
    anchors: tuple[tuple[str, ...], ...]
    grams: tuple[str, ...]

    @classmethod
    def from_text(cls, text: str) -> SearchTerms:
        words, raw_grams = _split_terms(text)
        content_words = [word for word in words if word not in _QUESTION_WORDS]
        words = (content_words or words)[:20]
        groups = tuple(dict.fromkeys(_ALIASES.get(word, (word,)) for word in words))
        anchors = tuple(group for group in groups if group[0] not in _QUALIFIERS)
        # Adjacent characters bridge differences in word segmentation, but
        # question particles and generic qualifiers cannot supply that evidence.
        grams = tuple(
            gram
            for gram in raw_grams[:30]
            if any(gram in word for group in (anchors or groups) for word in group)
        )
        return cls(text, groups, anchors or groups, grams)

    def expressions(self) -> tuple[str, ...]:
        words = tuple(dict.fromkeys(word for group in self.groups for word in group))
        terms = " OR ".join(map(_quote_fts_term, words))
        if not terms:
            return ()
        broad = f"{{words title_terms}} : ({terms})"
        if self.grams:
            broad += (
                " OR cjk_grams : ("
                + " OR ".join(map(_quote_fts_term, self.grams))
                + ")"
            )
        if len(self.anchors) < 2:
            return (broad,)
        strict = " AND ".join(
            "(" + " OR ".join(map(_quote_fts_term, group)) + ")"
            for group in self.anchors
        )
        return (f"words : ({strict})", broad)

    def relevance(self, text: str, indexed_words: str, path: str) -> Relevance | None:
        body = text.casefold()
        tokens = set(indexed_words.split())
        positions = {
            group: min(
                (
                    position
                    for word in group
                    if (not word.isascii() or word in tokens)
                    and (position := body.find(word)) >= 0
                ),
                default=-1,
            )
            for group in self.groups
        }
        covered = sum(position >= 0 for position in positions.values())
        anchors = [positions[group] for group in self.anchors if positions[group] >= 0]
        anchor_coverage = len(anchors) / len(self.anchors)
        if len(anchors) == len(self.anchors):
            nearby = len(anchors) > 1 and max(anchors) - min(anchors) <= _NEARBY_CHARS
            return (3, anchor_coverage, covered / len(self.groups), int(nearby))
        if anchors and covered >= 2:
            return (2, anchor_coverage, covered / len(self.groups), 0)
        gram_matches = sum(gram in body for gram in self.grams)
        if gram_matches >= 2 and gram_matches / len(self.grams) >= 0.6:
            return (1, anchor_coverage, gram_matches / len(self.grams), 0)
        if (
            not covered
            and self.text.casefold().strip() == PurePosixPath(path).stem.casefold()
        ):
            return (1, 0.0, 0.0, 0)
        return None


def query_variants(question: str, variants: tuple[str, ...]) -> list[SearchTerms]:
    queries = tuple(
        dict.fromkeys(
            part.strip()
            for query in (question, *variants)
            for part in _QUESTION_BREAKS.split(query[:500])
            if part.strip()
        )
    )
    return [SearchTerms.from_text(query) for query in queries[:5]]
