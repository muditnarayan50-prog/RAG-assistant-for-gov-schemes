"""
Answer generation pipeline: retrieve -> threshold check -> prompt -> generate -> format citations.
"""
from dataclasses import dataclass
import json
import re
from typing import List, Dict, Any, Optional
from pathlib import Path

import yaml

from retrieve import retrieve
from discovery import DiscoveredScheme, get_discovery_config
from discover import discover_schemes
from llm import LLMProvider, get_default_provider, create_provider
from resolve import SchemeResolver, QuestionType, ResolvedQuestion


@dataclass
class AnswerResult:
    """Result of answer generation."""
    answer: str
    citations: List[Dict[str, Any]]
    best_score: float
    retrieved_chunks: int
    provider: str
    language: str
    abstained: bool = False
    abstain_reason: Optional[str] = None
    resolved_question: Optional[ResolvedQuestion] = None
    answer_mode: str = "direct"
    discovered_schemes: Optional[List[DiscoveredScheme]] = None
    discovery_metadata: Optional[Dict[str, Any]] = None


def _not_found_text(language: str) -> str:
    """Return the localized abstention text."""
    return "नहीं मिला" if language == "Hindi" else "not found"


def resolve_question_scope(
    resolver: SchemeResolver,
    question: str,
) -> tuple[ResolvedQuestion, Optional[set[str]]]:
    """Resolve a question and derive its retrieval scope in one place."""
    resolved = resolver.resolve(question)
    slug_filter = None
    if resolved.question_type == QuestionType.NAMED_SCHEME:
        slug_filter = {resolved.slug} if resolved.slug else None
    elif resolved.question_type == QuestionType.COMPARISON:
        slug_filter = resolved.candidate_slugs or None
    elif resolved.question_type == QuestionType.BROAD_GROUP and resolved.matched_tags:
        candidate_slugs = resolver.slugs_for_tags(resolved.matched_tags)
        if candidate_slugs:
            slug_filter = candidate_slugs
    return resolved, slug_filter


class AnswerGenerator:
    """Main pipeline for generating answers with citations."""
    
    def __init__(
        self,
        config_path: str = "config.yaml",
        provider_name: Optional[str] = None,
    ):
        self.config_path = config_path
        
        if provider_name:
            self.llm = create_provider(provider_name, config_path)
            self.provider_name = provider_name
        else:
            self.llm = get_default_provider(config_path)
            with open(config_path, "r") as f:
                import yaml
                config = yaml.safe_load(f)
            self.provider_name = config.get("default_provider", "local")
        
        # Load threshold from config
        import yaml
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.score_threshold = config["retrieval"]["score_threshold"]
        self.config = config
        self.answer_config = config.get("answer", {})
        self.discovery_config = get_discovery_config(config_path)
        self.discovery_enabled = self.discovery_config["enabled"]
        self._indexed_chunks: Optional[List[Dict[str, Any]]] = None

        # Scheme Resolver for routing and preventing cross-scheme contamination
        alias_path = config.get("resolver", {}).get("alias_path", "data/scheme_aliases.json")
        tags_path = config.get("resolver", {}).get("tags_path", "data/scheme_tags.json")
        self.resolver = SchemeResolver(alias_path=alias_path, tags_path=tags_path)
    
    def generate(
        self,
        question: str,
        language: str = "English",
        detail: str = "brief",
    ) -> AnswerResult:
        """
        Generate an answer for a question.
        
        Args:
            question: User question
            language: "English" or "Hindi"
        
        Returns:
            AnswerResult with answer, citations, and metadata
        """
        if detail not in ("brief", "detailed"):
            raise ValueError("detail must be 'brief' or 'detailed'")
        mode = self.answer_config.get(detail, {})

        # 1. Resolve question BEFORE retrieval to determine scheme/tag boundary
        resolved, slug_filter = resolve_question_scope(self.resolver, question)
        if (
            self.discovery_enabled
            and resolved.question_type == QuestionType.BROAD_GROUP
        ):
            return self._generate_discovery_answer(
                question, language, detail, mode, resolved, slug_filter
            )

        # 2. Retrieve relevant chunks with slug filter and diversification for broad-group queries
        chunks, best_score = retrieve(
            question,
            config_path=self.config_path,
            slug_filter=slug_filter,
            rerank=resolved.question_type == QuestionType.NAMED_SCHEME,
            diversify=resolved.question_type == QuestionType.BROAD_GROUP,
            section_aware=resolved.question_type == QuestionType.BROAD_GROUP,
        )
        
        # Check if we have sufficient retrieval confidence
        if best_score < self.score_threshold or not chunks:
            return AnswerResult(
                answer=_not_found_text(language),
                citations=[],
                best_score=best_score,
                retrieved_chunks=len(chunks),
                provider=self.provider_name,
                language=language,
                abstained=True,
                abstain_reason="low_score",
                resolved_question=resolved,
            )

        # 3. Section expansion in detailed mode
        if detail == "detailed" and mode.get("expand_scheme_sections", False):
            force_slugs = list(slug_filter) if slug_filter else None
            chunks = self._expand_scheme_chunks(chunks, mode, force_slugs=force_slugs)
            if slug_filter:
                chunks = [chunk for chunk in chunks if chunk.get("slug") in slug_filter]

        max_context_chars = mode.get(
            "max_context_chars",
            self.config["retrieval"].get("max_context_chars", 4000),
        )
        context, context_chunks = self._format_context(chunks, max_context_chars)
        response_instructions = self._response_instructions(detail, mode.get("max_words", 100))
        
        # 4. Generate answer with LLM
        answer = self.llm.generate_with_citations(
            question,
            context,
            language,
            response_instructions=response_instructions,
            num_predict=mode.get("num_predict"),
        )
        
        # Check if LLM also says "not found"
        abstained = answer.strip().lower() in ["not found", "नहीं मिला"]
        abstain_reason = "model_not_found" if abstained else None
        cited_numbers_raw = [int(number) for number in re.findall(r"\[(\d+)\]", answer)]
        invalid_citations = [
            number for number in cited_numbers_raw
            if number < 1 or number > len(context_chunks)
        ]
        cited_numbers = set(cited_numbers_raw) - set(invalid_citations)
        citations = [] if abstained else [
            {
                "index": i + 1,
                "chunk_id": chunk.get("id", f"{chunk.get('slug', 'unknown')}::{i}"),
                "citation_key": chunk.get("id", f"{chunk.get('slug', 'unknown')}::{i}"),
                "slug": chunk.get("slug"),
                "scheme": chunk["scheme"],
                "section": chunk["section"],
                "level": chunk.get("level"),
                "state": chunk.get("state"),
                "url": chunk["url"],
                "retrieved": chunk["retrieved"],
                "score": chunk["score"],
                "text": chunk.get("text", ""),
            }
            for i, chunk in enumerate(context_chunks)
            if i + 1 in cited_numbers
        ]

        # Reject out-of-scope citations rather than silently removing citations
        # while leaving the potentially unsupported answer visible.
        out_of_scope_citations = False
        if resolved.question_type == QuestionType.NAMED_SCHEME and resolved.slug:
            out_of_scope_citations = any(c.get("slug") != resolved.slug for c in citations)
        elif resolved.question_type == QuestionType.COMPARISON and resolved.candidate_slugs:
            out_of_scope_citations = any(
                c.get("slug") not in resolved.candidate_slugs for c in citations
            )

        if not abstained and (invalid_citations or out_of_scope_citations):
            abstained = True
            abstain_reason = (
                "cross_scheme_contamination" if out_of_scope_citations else "invalid_citation"
            )
            answer = _not_found_text(language)
            citations = []
        elif not abstained and not citations:
            abstained = True
            abstain_reason = "missing_citation"
            answer = _not_found_text(language)

        return AnswerResult(
            answer=answer,
            citations=citations,
            best_score=best_score,
            retrieved_chunks=len(chunks),
            provider=self.provider_name,
            language=language,
            abstained=abstained,
            abstain_reason=abstain_reason,
            resolved_question=resolved,
        )
    
    def _get_discovery_artifacts(self):
        """Reuse the retrieval module's cached dense artifacts lazily."""
        from retrieve import _get_cached_index_chunks, _get_model

        index, chunks, build_info = _get_cached_index_chunks(
            self.config, self.config_path
        )
        model = _get_model(
            self.config, self.config_path, build_info.get("max_seq_length")
        )
        return index, chunks, model

    def _generate_discovery_answer(
        self,
        question: str,
        language: str,
        detail: str,
        mode: Dict[str, Any],
        resolved: ResolvedQuestion,
        allowed_slugs: Optional[set[str]],
    ) -> AnswerResult:
        """Generate a scheme list whose citations cannot cross scheme boundaries."""
        index, chunks, model = self._get_discovery_artifacts()
        seed_slugs = set(allowed_slugs) if allowed_slugs else None
        discovery = discover_schemes(
            question,
            allowed_slugs=None,
            seed_slugs=seed_slugs,
            index=index,
            chunks=chunks,
            model=model,
            config=self.config,
            scope_source="reviewed_tags+global" if seed_slugs else "global",
        )
        schemes = discovery.schemes[:self.discovery_config["max_schemes"]]
        passages_per_scheme = self.discovery_config["passages_per_scheme"]
        ordered_chunks = [
            dict(passage)
            for scheme in schemes
            for passage in scheme.passages[:passages_per_scheme]
        ]
        best_score = max((scheme.score for scheme in schemes), default=0.0)
        discovery_answer_config = self.answer_config.get("discovery", {})
        use_llm = discovery_answer_config.get("use_llm", False)

        if use_llm:
            context, context_chunks = self._pack_discovery_context(
                schemes,
                passages_per_scheme,
                self.discovery_config["max_context_chars"],
            )
        else:
            # Deterministic lists do not need an LLM context budget. Keep one
            # citation-bearing passage per scheme so every discovered scheme is
            # represented, then include additional passages for traceability.
            context_chunks = ordered_chunks

        citations_by_slug = {}
        for index, chunk in enumerate(context_chunks, start=1):
            citations_by_slug.setdefault(chunk.get("slug"), []).append(index)
        citations_by_slug = {
            scheme.slug: citations_by_slug[scheme.slug]
            for scheme in schemes
            if scheme.slug in citations_by_slug
        }
        if not citations_by_slug:
            return AnswerResult(
                answer=_not_found_text(language),
                citations=[],
                best_score=best_score,
                retrieved_chunks=len(ordered_chunks),
                provider=self.provider_name,
                language=language,
                abstained=True,
                abstain_reason="low_score",
                resolved_question=resolved,
                answer_mode="list",
                discovered_schemes=[],
                discovery_metadata={
                    "eligible_scheme_count": discovery.eligible_scheme_count,
                    "scope_source": discovery.scope_source,
                    "truncated": discovery.truncated,
                },
            )

        if use_llm:
            response_instructions = self._discovery_response_instructions(
                detail,
                int(discovery_answer_config.get("max_words", 250)),
            )
            try:
                answer = self.llm.generate_with_citations(
                    question,
                    context,
                    language,
                    response_instructions=response_instructions,
                    num_predict=int(discovery_answer_config.get("num_predict", 500)),
                )
                cited_numbers = self._validate_discovery_answer(
                    answer,
                    schemes,
                    citations_by_slug,
                    len(context_chunks),
                )
            except Exception:
                cited_numbers = set()
        else:
            cited_numbers = set()

        if cited_numbers:
            citations = self._citations_for_numbers(context_chunks, cited_numbers)
        else:
            answer, cited_numbers = self._deterministic_discovery_list(
                schemes, citations_by_slug
            )
            citations = self._citations_for_numbers(context_chunks, cited_numbers)

        return AnswerResult(
            answer=answer,
            citations=citations,
            best_score=best_score,
            retrieved_chunks=len(ordered_chunks),
            provider=self.provider_name,
            language=language,
            abstained=False,
            abstain_reason=None,
            resolved_question=resolved,
            answer_mode="list",
            discovered_schemes=schemes,
            discovery_metadata={
                "eligible_scheme_count": discovery.eligible_scheme_count,
                "scope_source": discovery.scope_source,
                "truncated": discovery.truncated,
            },
        )

    def _pack_discovery_context(
        self,
        schemes: List[DiscoveredScheme],
        passages_per_scheme: int,
        max_context_chars: int,
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Give every scheme one passage before adding extra passages."""
        first_passages = []
        extra_passages = []
        for scheme in schemes:
            passages = scheme.passages[:passages_per_scheme]
            if not passages:
                continue
            first_passages.append(dict(passages[0]))
            extra_passages.extend(dict(passage) for passage in passages[1:])
        return self._format_discovery_context(
            first_passages + extra_passages,
            max_context_chars,
        )

    def _format_discovery_context(
        self, chunks: List[Dict[str, Any]], max_chars: int
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Format a bounded context, renumbering retained passages sequentially."""
        chunks = self._add_chunk_locations(chunks)
        context_parts = []
        included_chunks = []
        separator = "\n\n---\n\n"
        total_chars = 0
        for chunk in chunks:
            index = len(included_chunks) + 1
            location = chunk.get("level") or chunk.get("state") or "Unknown"
            chunk_text = (
                f"[{index}] {chunk['scheme']} ({location}), {chunk['section']}: "
                f"URL: {chunk['url']} | Retrieved: {chunk['retrieved']}\n"
                f"{chunk['text']}"
            )
            added_chars = len(chunk_text) + (len(separator) if included_chunks else 0)
            if total_chars + added_chars > max_chars:
                continue
            context_parts.append(chunk_text)
            included_chunks.append(chunk)
            total_chars += added_chars
        return separator.join(context_parts), included_chunks

    @staticmethod
    def _discovery_citations_by_slug(
        schemes: List[DiscoveredScheme],
        context_chunks: List[Dict[str, Any]],
    ) -> Dict[str, List[int]]:
        """Map each scheme to the citation numbers that survived context budgeting."""
        citations_by_slug: Dict[str, List[int]] = {}
        for index, chunk in enumerate(context_chunks, start=1):
            citations_by_slug.setdefault(chunk.get("slug"), []).append(index)
        return {
            scheme.slug: citations_by_slug[scheme.slug]
            for scheme in schemes
            if scheme.slug in citations_by_slug
        }

    @staticmethod
    def _bullet_names_scheme(bullet: str, slug: str, scheme_name: str) -> bool:
        """Match an official scheme name without assuming a language."""
        def normalize(value: str) -> str:
            return " ".join(re.sub(r"[^\w]+", " ", value.lower()).split())

        normalized_bullet = normalize(bullet)
        normalized_name = normalize(scheme_name)
        normalized_slug = normalize(slug.replace("-", " "))
        return (
            bool(normalized_name) and normalized_name in normalized_bullet
        ) or (bool(normalized_slug) and normalized_slug in normalized_bullet)

    @staticmethod
    def _validate_discovery_answer(
        answer: str,
        schemes: List[DiscoveredScheme],
        citations_by_slug: Dict[str, List[int]],
        context_size: int,
    ) -> set[int]:
        """Return valid citations or an empty set for an unusable list answer."""
        lines = answer.splitlines()
        bullets = [
            line.strip()
            for line in lines
            if re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", line)
        ]
        if not bullets:
            return set()
        # Every citation must belong to a bullet, and every non-empty line must
        # be a bullet. This prevents an uncited claim or a cross-scheme citation
        # in a paragraph from bypassing the per-scheme checks below.
        if any(
            line.strip() and not re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", line)
            for line in lines
        ):
            return set()

        cited_schemes = set()
        all_cited_numbers = set()
        for bullet in bullets:
            cited_numbers = {int(number) for number in re.findall(r"\[(\d+)\]", bullet)}
            if (
                not cited_numbers
                or any(number < 1 or number > context_size for number in cited_numbers)
            ):
                return set()
            matching_slugs = {
                slug
                for slug, valid_numbers in citations_by_slug.items()
                if cited_numbers <= set(valid_numbers)
            }
            if len(matching_slugs) != 1:
                return set()
            cited_slug = matching_slugs.pop()
            scheme_name = next(
                scheme.scheme for scheme in schemes if scheme.slug == cited_slug
            )
            if not AnswerGenerator._bullet_names_scheme(
                bullet, cited_slug, scheme_name
            ):
                return set()
            cited_schemes.add(cited_slug)
            all_cited_numbers.update(cited_numbers)
        if cited_schemes != set(citations_by_slug):
            return set()
        return all_cited_numbers

    @staticmethod
    def _deterministic_discovery_list(
        schemes: List[DiscoveredScheme],
        citations_by_slug: Dict[str, List[int]],
    ) -> tuple[str, set[int]]:
        """List scheme names only, avoiding facts unsupported by the passages."""
        bullets = []
        cited_numbers = set()
        for scheme in schemes:
            numbers = citations_by_slug.get(scheme.slug, [])
            if not numbers:
                continue
            citations = " ".join(f"[{number}]" for number in numbers)
            location = scheme.state or scheme.level
            label = f"{scheme.scheme} ({location})" if location else scheme.scheme
            section = scheme.sections[0] if scheme.sections else "Details"
            bullets.append(f"- {label} — {section} {citations}")
            cited_numbers.update(numbers)
        return "\n".join(bullets), cited_numbers

    @staticmethod
    def _citations_for_numbers(
        context_chunks: List[Dict[str, Any]], cited_numbers: set[int]
    ) -> List[Dict[str, Any]]:
        """Build source metadata in displayed citation-number order."""
        return [
            {
                "index": i + 1,
                "chunk_id": chunk.get("id", f"{chunk.get('slug', 'unknown')}::{i}"),
                "citation_key": chunk.get("id", f"{chunk.get('slug', 'unknown')}::{i}"),
                "slug": chunk.get("slug"),
                "scheme": chunk["scheme"],
                "section": chunk["section"],
                "level": chunk.get("level"),
                "state": chunk.get("state"),
                "url": chunk["url"],
                "retrieved": chunk["retrieved"],
                "score": chunk["score"],
                "text": chunk.get("text", ""),
            }
            for i, chunk in enumerate(context_chunks)
            if i + 1 in cited_numbers
        ]

    @staticmethod
    def _discovery_response_instructions(detail: str, max_words: int) -> str:
        """Request a short, language-aware list with per-scheme citations."""
        instructions = (
            f"Return a short list using no more than {max_words} words, with one bullet per scheme. "
            "Include every scheme from the context; do not stop after only a few schemes. "
            "Name each scheme exactly as it appears in its passage. Cite every scheme's bullet, "
            "using only passage numbers belonging to that scheme; never cite another scheme's passage. "
            "Use only supported facts, use no outside knowledge, and answer in the question's language."
        )
        if detail == "detailed":
            return instructions + " Include a concise supported detail in each bullet when available."
        return instructions + " Keep each bullet to the scheme name and a brief supported description."

    def _format_context(
        self, chunks: List[Dict[str, Any]], max_chars: int = 4000
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Format chunks and return only passages included in the prompt."""
        chunks = self._add_chunk_locations(chunks)
        context_parts = []
        included_chunks = []
        total_chars = 0
        
        for i, chunk in enumerate(chunks):
            location = chunk.get("level") or chunk.get("state") or "Unknown"
            citation = (
                f"[{i+1}] {chunk['scheme']} ({location}), {chunk['section']}: "
                f"URL: {chunk['url']} | Retrieved: {chunk['retrieved']}"
            )
            chunk_text = f"{citation}\n{chunk['text']}"
            
            if total_chars + len(chunk_text) > max_chars:
                # Skip an oversized passage rather than hiding all later
                # evidence that might fit in the remaining context budget.
                continue
            
            context_parts.append(chunk_text)
            included_chunks.append(chunk)
            total_chars += len(chunk_text)
        
        return "\n\n---\n\n".join(context_parts), included_chunks

    def _load_index_chunks(self) -> List[Dict[str, Any]]:
        """Load and cache full chunk metadata from the index file."""
        if self._indexed_chunks is None:
            chunks_path = Path(self.config["index"]["chunks_path"])
            with chunks_path.open("r", encoding="utf-8") as stream:
                self._indexed_chunks = json.load(stream)
        return self._indexed_chunks

    def _add_chunk_locations(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Fill level and state metadata omitted from retrieval results."""
        locations = {}
        for indexed in self._load_index_chunks():
            slug = indexed.get("slug")
            if slug and slug not in locations:
                locations[slug] = (indexed.get("level"), indexed.get("state"))
        enriched = []
        for chunk in chunks:
            item = dict(chunk)
            level, state = locations.get(item.get("slug"), (None, None))
            item.setdefault("level", level)
            item.setdefault("state", state)
            enriched.append(item)
        return enriched

    def _expand_scheme_chunks(
        self,
        chunks: List[Dict[str, Any]],
        mode: Dict[str, Any],
        force_slugs: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Append ordered sections for the highest-ranked schemes."""
        top_count = mode.get("expand_top_schemes", 2)
        if force_slugs:
            slugs = sorted(force_slugs)[:top_count]
        else:
            slugs = list(dict.fromkeys(chunk.get("slug") for chunk in chunks if chunk.get("slug")))[:top_count]
        if not slugs:
            return chunks

        indexed_chunks = self._load_index_chunks()

        section_order = (
            ("overview", ("overview", "brief description", "scheme details")),
            ("benefits", ("benefit",)),
            ("eligibility", ("eligibility",)),
            ("documents required", ("document",)),
            ("how to apply", ("how to apply", "application", "process")),
        )
        existing = {
            (chunk.get("slug"), chunk.get("section"), chunk.get("text"))
            for chunk in chunks
        }
        expanded = list(chunks)
        for slug in slugs:
            scheme_chunks = [chunk for chunk in indexed_chunks if chunk.get("slug") == slug]
            for _, keywords in section_order:
                for chunk in scheme_chunks:
                    section = str(chunk.get("section", "")).lower()
                    key = (chunk.get("slug"), chunk.get("section"), chunk.get("text"))
                    if key not in existing and any(word in section for word in keywords):
                        item = dict(chunk)
                        item.setdefault("score", 0.0)
                        expanded.append(item)
                        existing.add(key)
        return expanded

    @staticmethod
    def _response_instructions(detail: str, max_words: int) -> str:
        """Build mode-specific answer instructions while preserving project rules."""
        shared = (
            f"Use no more than {max_words} words. Use only the provided passages, cite passage numbers, "
            "answer in the question's language, say not found when the passages do not contain the answer, "
            "and do not decide eligibility for the user. If the passages do not state a detail, do not mention it. "
            "Never use outside knowledge. Each passage names its scheme. Answer only about the scheme the question asks about. "
            "Do not use a passage about a different scheme, even if it mentions the asked scheme. "
            "Do not add statements about what a scheme does not provide. "
            "If the question is ambiguous between schemes, name each scheme next to its facts."
        )
        if detail == "detailed":
            return (
                f"{shared} Begin with a one-sentence direct answer, then use short bullet points covering every "
                "relevant amount, condition, exception, document, and step found in the passages."
            )
        return shared
    
    def format_answer(self, result: AnswerResult) -> str:
        """Format an answer with only cited sources and the correct abstention reason."""
        output = result.answer

        if result.citations and not result.abstained:
            output += "\n\n**Sources:**"
            for cite in result.citations:
                location = cite.get("level") or cite.get("state")
                location_text = f" | {location}" if location else ""
                output += (
                    f"\n[{cite['index']}] {cite['scheme']} — {cite['section']}"
                    f"{location_text} | {cite['url']} | retrieved {cite['retrieved']}"
                )
        elif not result.abstained:
            output += "\n\nNo source passage was cited; verify on the official portal."

        if result.abstain_reason == "low_score":
            output += (
                f"\n\nThe best match score was {result.best_score:.3f}, "
                "below the confidence threshold."
            )
        elif result.abstain_reason == "model_not_found":
            output += (
                "\n\nThe assistant could not find this in the collected scheme documents "
                f"(best match score {result.best_score:.3f}). Please check the official portal."
            )
        elif result.abstain_reason == "invalid_citation":
            output += "\n\nThe answer cited a passage that was not provided. Please check the official portal."
        elif result.abstain_reason == "cross_scheme_contamination":
            output += (
                "\n\nThe assistant found passages from other schemes but could not verify them "
                "for the requested scheme. Please check the official portal."
            )
        elif result.abstain_reason == "missing_citation":
            output += (
                "\n\nThe answer did not cite a provided passage. "
                "Please check the official portal."
            )

        return output


def main():
    """Test the answer generator."""
    generator = AnswerGenerator()
    
    test_questions = [
        "What are the benefits of PM-KISAN scheme?",
        "How to apply for Ayushman Bharat?",
        "What is the eligibility for Sukanya Samriddhi Yojana?",
    ]
    
    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print(f"{'='*60}")
        
        result = generator.generate(question)
        formatted = generator.format_answer(result)
        print(formatted)
        print(f"\n[Provider: {result.provider}, Score: {result.best_score:.3f}, Chunks: {result.retrieved_chunks}, Abstained: {result.abstained}]")


if __name__ == "__main__":
    main()
