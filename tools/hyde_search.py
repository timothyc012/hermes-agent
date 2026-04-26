"""
HyDE (Hypothetical Document Embeddings) Query Expansion for Web Search
=======================================================================

AutoRAG-Research 논문에서 영감받은 쿼리 확장 레이어.

원리:
  1. 사용자 쿼리를 받는다
  2. LLM에게 "이 질문에 대한 이상적인 답변의 핵심 내용을 1문단으로 써라"고 요청
  3. 생성된 가상 문서(hypothetical document)의 핵심 키워드를 추출
  4. 원본 쿼리 + 키워드로 확장된 쿼리를 구성
  5. 확장된 쿼리로 실제 검색 실행

효과:
  - "독일 기업 법인세율" → "독일 Körperschaftsteuer 15% KStG §23 Gewerbesteuer Solidaritätszuschlag" 형태로 확장
  - 검색 엔진이 더 정확한 전문 문서를 찾아냄
  - 특히 전문 기술/법률/의학 쿼리에서 효과가 큼

설계 원칙:
  - 실패해도 원본 쿼리로 폴백 (투명한 degradation)
  - 보안: LLM 응답을 쿼리 확장에만 사용, 실행하지 않음
  - 캐시: 동일 쿼리 반복 시 LLM 호출 없이 재사용
  - 타임아웃: 2초 초과 시 원본 쿼리 사용
"""

import asyncio
import hashlib
import json
import logging
import re
import time
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)

# HyDE 확장 활성화 여부 (환경변수로 on/off 가능)
HYDE_ENABLED_DEFAULT = True

# 캐시: 쿼리 해시 → 확장 쿼리
_hyde_cache: dict[str, tuple[str, float]] = {}
_CACHE_TTL = 3600  # 1시간


def _cache_get(query: str) -> Optional[str]:
    key = hashlib.md5(query.lower().strip().encode()).hexdigest()
    entry = _hyde_cache.get(key)
    if entry and (time.time() - entry[1]) < _CACHE_TTL:
        return entry[0]
    return None


def _cache_set(query: str, expanded: str) -> None:
    key = hashlib.md5(query.lower().strip().encode()).hexdigest()
    _hyde_cache[key] = (expanded, time.time())


def _extract_keywords(hypothetical_doc: str, max_keywords: int = 8) -> list[str]:
    """가상 문서에서 핵심 키워드 추출.

    보안: 정규식으로 단어만 추출하므로 프롬프트 인젝션 위험 없음.
    LLM 출력을 실행하지 않고 검색 키워드로만 사용.
    """
    # 특수문자 제거, 알파벳/한글/숫자/하이픈만 허용
    cleaned = re.sub(r"[^\w\s\-]", " ", hypothetical_doc, flags=re.UNICODE)

    # 단어 분리
    words = cleaned.split()

    # 불용어 제거 (영어 + 한국어 주요 불용어)
    stopwords = {
        # 영어
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "shall", "can", "need",
        "to", "of", "in", "on", "at", "for", "with", "by", "from",
        "and", "or", "but", "if", "as", "that", "this", "it", "its",
        "not", "no", "so", "also", "which", "who", "what", "how",
        # 한국어
        "이", "가", "은", "는", "을", "를", "의", "에", "에서", "로", "으로",
        "와", "과", "이다", "있다", "없다", "하다", "되다", "것", "수", "때",
        "및", "또", "또한", "등", "하여", "위해", "통해", "위한", "있는",
    }

    # 길이 2 이상, 불용어 아닌 단어만
    keywords = [
        w for w in words
        if len(w) >= 2 and w.lower() not in stopwords
    ]

    # 빈도 기반 상위 N개
    from collections import Counter
    freq = Counter(keywords)
    top = [word for word, _ in freq.most_common(max_keywords)]
    return top


async def _generate_hypothetical_document(query: str, timeout: float = 2.0) -> Optional[str]:
    """LLM으로 가상 답변 문서 생성.

    타임아웃 2초: 느리면 원본 쿼리 폴백.
    보안: 생성된 내용은 키워드 추출에만 사용, 절대 실행하지 않음.
    """
    try:
        from agent.auxiliary_client import async_call_llm, extract_content_or_reasoning
    except ImportError:
        logger.debug("HyDE: auxiliary_client not available, skipping")
        return None

    prompt = (
        "You are a search query optimizer. "
        "Write ONE dense paragraph (50-80 words) that would be the IDEAL answer to this query. "
        "Use specific technical terms, numbers, proper nouns, and domain vocabulary. "
        "Do NOT explain — just write the hypothetical answer document.\n\n"
        f"Query: {query}\n\n"
        "Hypothetical answer document:"
    )

    try:
        response = await asyncio.wait_for(
            async_call_llm(
                task="web_extract",  # 기존 auxiliary 태스크 재사용
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150,
                temperature=0.3,
            ),
            timeout=timeout,
        )
        content = extract_content_or_reasoning(response)
        return content.strip() if content else None
    except asyncio.TimeoutError:
        logger.debug("HyDE: LLM timeout after %.1fs, using original query", timeout)
        return None
    except Exception as e:
        logger.debug("HyDE: LLM error (%s), using original query", e)
        return None


def expand_query_with_hyde(query: str, enabled: bool = True) -> str:
    """HyDE로 쿼리를 확장. 실패 시 원본 쿼리 반환 (폴백 보장).

    동기 래퍼 — web_search_tool은 동기 함수이므로 내부적으로 event loop 처리.

    Args:
        query: 원본 검색 쿼리
        enabled: False면 원본 쿼리 그대로 반환

    Returns:
        확장된 쿼리 (또는 원본)
    """
    if not enabled:
        return query

    # 짧은 쿼리 (3단어 이하)는 HyDE 효과 미미 — 스킵
    if len(query.split()) <= 3 and len(query) < 20:
        return query

    # 캐시 히트
    cached = _cache_get(query)
    if cached:
        logger.debug("HyDE: cache hit for query")
        return cached

    # 비동기 생성 실행
    try:
        # 이미 실행 중인 event loop가 있으면 새 스레드에서 실행
        try:
            loop = asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    asyncio.run,
                    _generate_hypothetical_document(query)
                )
                hypo_doc = future.result(timeout=3.0)
        except RuntimeError:
            # event loop 없음 — 직접 실행
            hypo_doc = asyncio.run(_generate_hypothetical_document(query))
    except Exception as e:
        logger.debug("HyDE: async execution error (%s)", e)
        return query

    if not hypo_doc:
        return query

    # 키워드 추출 (보안: 정규식만 사용, 실행 없음)
    keywords = _extract_keywords(hypo_doc, max_keywords=6)
    if not keywords:
        return query

    # 원본 쿼리에 없는 새 키워드만 추가
    original_words = set(query.lower().split())
    new_keywords = [k for k in keywords if k.lower() not in original_words]

    if not new_keywords:
        return query

    # 확장 쿼리 구성 (원본 + 최대 4개 추가 키워드)
    expanded = query + " " + " ".join(new_keywords[:4])

    logger.info(
        "HyDE: '%s' → '%s' (+%d keywords)",
        query[:50],
        expanded[:80],
        len(new_keywords[:4]),
    )

    _cache_set(query, expanded)
    return expanded


def is_hyde_enabled() -> bool:
    """환경변수 HERMES_HYDE_SEARCH로 HyDE on/off 제어."""
    import os
    val = os.getenv("HERMES_HYDE_SEARCH", "").lower().strip()
    if val in ("0", "false", "off", "no", "disabled"):
        return False
    return HYDE_ENABLED_DEFAULT
